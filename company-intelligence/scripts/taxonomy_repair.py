"""
Company Intelligence Platform — Taxonomy Repair Tool.

Analyses search_logs for zero-result queries, groups similar ones,
finds taxonomy gaps, and suggests new sub-industry entries.

Run: python scripts/taxonomy_repair.py
     python scripts/taxonomy_repair.py --days 30
     python scripts/taxonomy_repair.py --add-missing    (interactive mode)
     python scripts/taxonomy_repair.py --auto-embed     (auto-add + rebuild)
"""

import sys
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2
import psycopg2.extras
import structlog
import logging
import click
import numpy as np
from rapidfuzz import fuzz
from rich.console import Console
from rich.table import Table
from rich.prompt import Confirm, Prompt
from rich import box

from config.settings import settings
from extraction.embedding_classifier import EmbeddingIndustryClassifier

console = Console()
log = structlog.get_logger()

SIMILARITY_THRESHOLD  = 70    # rapidfuzz score to group queries (0-100)
TAXONOMY_GAP_THRESHOLD = 0.35  # cosine sim below this = taxonomy gap


# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
def configure_logging() -> None:
    logging.basicConfig(format="%(message)s", stream=sys.stdout,
                        level=getattr(logging, settings.log_level.upper(), logging.INFO))
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.dev.ConsoleRenderer() if not settings.is_production
            else structlog.processors.JSONRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


# ──────────────────────────────────────────────
# DB helpers
# ──────────────────────────────────────────────
def load_zero_result_queries(
    conn: psycopg2.extensions.connection,
    days: int,
) -> list[tuple[str, int]]:
    """
    Load (query, frequency) pairs where result_count = 0.

    Returns list sorted by frequency descending.
    """
    since = datetime.now(timezone.utc) - timedelta(days=days)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT query, COUNT(*) AS freq
                FROM search_logs
                WHERE result_count = 0
                  AND created_at >= %s
                GROUP BY query
                ORDER BY freq DESC
                LIMIT 500
                """,
                (since,),
            )
            return [(row[0], row[1]) for row in cur.fetchall()]
    except Exception as e:
        log.error("load_zero_queries_failed", error=str(e))
        return []


def load_all_queries_summary(
    conn: psycopg2.extensions.connection,
    days: int,
) -> dict:
    """Load overall search statistics."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*)                              AS total_searches,
                    COUNT(*) FILTER (WHERE result_count = 0) AS zero_results,
                    AVG(result_count)::int               AS avg_results,
                    AVG(response_time_ms)::int           AS avg_response_ms,
                    COUNT(DISTINCT query)                 AS unique_queries
                FROM search_logs
                WHERE created_at >= %s
                """,
                (since,),
            )
            row = cur.fetchone()
            return dict(row) if row else {}
    except Exception as e:
        log.error("load_summary_failed", error=str(e))
        return {}


def add_taxonomy_entry(
    conn: psycopg2.extensions.connection,
    macro_industry: str,
    sub_industry: str,
    description: str,
    embedding: list[float],
) -> bool:
    """Insert a new taxonomy_library entry."""
    sql = """
        INSERT INTO taxonomy_library (
            macro_industry, sub_industry, description, embedding_vector
        ) VALUES (%s, %s, %s, %s)
        ON CONFLICT (sub_industry) DO UPDATE SET
            macro_industry   = EXCLUDED.macro_industry,
            description      = EXCLUDED.description,
            embedding_vector = EXCLUDED.embedding_vector
    """
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (macro_industry, sub_industry, description, embedding))
        conn.commit()
        return True
    except Exception as e:
        log.error("add_taxonomy_failed", sub_industry=sub_industry, error=str(e))
        conn.rollback()
        return False


# ──────────────────────────────────────────────
# Query grouping
# ──────────────────────────────────────────────
def group_similar_queries(
    queries: list[tuple[str, int]],
    threshold: int = SIMILARITY_THRESHOLD,
) -> list[dict]:
    """
    Group semantically similar zero-result queries together.

    Uses rapidfuzz token_sort_ratio for grouping.
    Returns list of groups sorted by total frequency.
    """
    if not queries:
        return []

    used = [False] * len(queries)
    groups: list[dict] = []

    for i, (q_i, freq_i) in enumerate(queries):
        if used[i]:
            continue

        group = {
            "representative": q_i,
            "members":        [(q_i, freq_i)],
            "total_freq":     freq_i,
        }
        used[i] = True

        for j, (q_j, freq_j) in enumerate(queries):
            if used[j] or j == i:
                continue
            sim = fuzz.token_sort_ratio(q_i, q_j)
            if sim >= threshold:
                group["members"].append((q_j, freq_j))
                group["total_freq"] += freq_j
                used[j] = True

        groups.append(group)

    return sorted(groups, key=lambda g: -g["total_freq"])


# ──────────────────────────────────────────────
# Gap analysis
# ──────────────────────────────────────────────
def analyse_taxonomy_gap(
    query: str,
    classifier: EmbeddingIndustryClassifier,
) -> dict:
    """
    Find the closest taxonomy match for a zero-result query.

    Returns gap analysis with similarity score.
    """
    result = classifier.classify(query)
    return {
        "query":          query,
        "closest_macro":  result["macro_industry"],
        "closest_sub":    result["sub_industry"],
        "similarity":     result["similarity_score"],
        "is_gap":         result["similarity_score"] < TAXONOMY_GAP_THRESHOLD,
        "is_confident":   result["is_confident"],
    }


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option("--days", default=7, show_default=True,
              help="Analyse search_logs from last N days.")
@click.option("--add-missing", is_flag=True, default=False,
              help="Interactive mode: prompt to add new taxonomy entries.")
@click.option("--auto-embed", is_flag=True, default=False,
              help="Automatically add AI-generated taxonomy entries for gaps "
                   "and rebuild taxonomy vectors.")
@click.option("--top-n", default=20, show_default=True,
              help="Show top N zero-result query groups.")
def main(days: int, add_missing: bool, auto_embed: bool, top_n: int) -> None:
    """Analyse zero-result queries and repair taxonomy gaps."""
    configure_logging()

    console.print(f"\n[bold cyan]Taxonomy Repair Tool[/bold cyan]  "
                  f"[dim](last {days} days)[/dim]\n")

    # ── DB connection ──────────────────────────
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    # ── Search stats summary ───────────────────
    stats = load_all_queries_summary(conn, days)
    if stats:
        total    = stats.get("total_searches") or 0
        zero     = stats.get("zero_results") or 0
        zero_pct = round(zero / max(total, 1) * 100, 1)

        summary_table = Table(
            title=f"Search Activity (last {days} days)",
            header_style="bold cyan",
            box=box.SIMPLE,
        )
        summary_table.add_column("Metric", style="bold")
        summary_table.add_column("Value", justify="right")
        summary_table.add_row("Total searches",       f"{total:,}")
        summary_table.add_row("Unique queries",        f"{stats.get('unique_queries', 0):,}")
        summary_table.add_row("Zero-result searches",  f"{zero:,} ({zero_pct}%)")
        summary_table.add_row("Avg results returned",  str(stats.get("avg_results") or 0))
        summary_table.add_row("Avg response time",     f"{stats.get('avg_response_ms') or 0}ms")
        console.print(summary_table)
        console.print()

    # ── Load zero results ──────────────────────
    zero_queries = load_zero_result_queries(conn, days)
    if not zero_queries:
        console.print("[green]✓ No zero-result queries in the selected period.[/green]")
        conn.close()
        return

    console.print(f"[dim]Found {len(zero_queries)} distinct zero-result queries. "
                  f"Grouping similar ones...[/dim]")

    groups = group_similar_queries(zero_queries)
    console.print(f"[dim]{len(groups)} query groups identified.[/dim]\n")

    # ── Load models for gap analysis ──────────
    console.print("[dim]Loading embedding model for gap analysis...[/dim]")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        classifier = EmbeddingIndustryClassifier(model)
        taxonomy_count = classifier.load(conn)
        if taxonomy_count == 0:
            console.print("[yellow]⚠ taxonomy_library is empty — gap analysis skipped.[/yellow]")
            classifier = None
        else:
            console.print(f"[green]✓[/green] {taxonomy_count} taxonomy entries loaded\n")
    except Exception as e:
        console.print(f"[yellow]Model load failed ({e}). Gap analysis unavailable.[/yellow]")
        classifier = None
        model = None

    # ── Gap analysis table ─────────────────────
    gap_table = Table(
        title=f"Top {min(top_n, len(groups))} Zero-Result Query Groups",
        header_style="bold cyan",
        box=box.SIMPLE_HEAD,
        show_lines=True,
    )
    gap_table.add_column("#",              width=4)
    gap_table.add_column("Representative Query",  min_width=30)
    gap_table.add_column("Times Searched",         justify="right", width=14)
    gap_table.add_column("# Similar Queries",      justify="right", width=14)
    gap_table.add_column("Closest Taxonomy Match",  min_width=30)
    gap_table.add_column("Sim Score",              justify="right", width=9)
    gap_table.add_column("Gap?",                   width=7)

    gap_groups: list[dict] = []

    for i, group in enumerate(groups[:top_n], start=1):
        rep_query = group["representative"]
        freq      = group["total_freq"]
        members   = len(group["members"])

        if classifier:
            gap = analyse_taxonomy_gap(rep_query, classifier)
            closest = (
                f"{gap['closest_macro']} / {gap['closest_sub']}"
                if gap["closest_sub"]
                else "—"
            )
            sim_str    = f"{gap['similarity']:.3f}"
            is_gap     = gap["is_gap"]
            gap_str    = "[red]YES[/red]" if is_gap else "[green]no[/green]"
            group["gap"] = gap
        else:
            closest = "—"
            sim_str = "—"
            is_gap  = True
            gap_str = "[dim]?[/dim]"
            group["gap"] = None

        gap_table.add_row(
            str(i),
            rep_query[:50],
            str(freq),
            str(members),
            closest[:50],
            sim_str,
            gap_str,
        )

        if is_gap:
            gap_groups.append(group)

    console.print(gap_table)

    # ── Recommendations ────────────────────────
    if gap_groups:
        console.print(
            f"\n[yellow]⚠ {len(gap_groups)} potential taxonomy gaps identified.[/yellow]"
        )
        console.print(
            "[dim]These queries returned no results AND had low taxonomy similarity.[/dim]\n"
        )
    else:
        console.print(
            "\n[green]✓ No significant taxonomy gaps. "
            "Zero results may be due to data coverage, not missing taxonomy.[/green]\n"
        )

    # ── Interactive add mode ───────────────────
    new_entries: list[dict] = []

    if add_missing and gap_groups and classifier and model:
        console.print("\n[bold]Interactive Mode: Add New Taxonomy Entries[/bold]\n")

        for group in gap_groups[:10]:
            rep = group["representative"]
            console.print(f"\n  Zero-result query: [cyan]{rep}[/cyan]")
            console.print(f"  Closest match:     {group['gap']['closest_sub']} "
                          f"(sim={group['gap']['similarity']:.3f})\n")

            if not Confirm.ask("  Add a new taxonomy entry for this gap?", default=False):
                continue

            macro = Prompt.ask("  macro_industry", default="Technology")
            sub   = Prompt.ask("  sub_industry (3-6 specific words)")
            desc  = Prompt.ask("  description (2-3 sentences about what companies in this niche do)")

            if sub and desc:
                vec = model.encode(
                    [desc],
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )[0].tolist()

                ok = add_taxonomy_entry(conn, macro, sub, desc, vec)
                if ok:
                    console.print(f"  [green]✓ Added: {sub}[/green]")
                    new_entries.append({"macro_industry": macro, "sub_industry": sub,
                                        "description": desc})
                else:
                    console.print(f"  [red]Failed to add entry.[/red]")

    # ── Auto-embed mode ───────────────────────
    if auto_embed and gap_groups:
        console.print("\n[bold]Auto-embedding gap queries into taxonomy...[/bold]")
        console.print("[dim]Using query text directly as sub_industry description.[/dim]\n")

        if model is None:
            console.print("[red]Model not available. Cannot auto-embed.[/red]")
        else:
            for group in gap_groups[:15]:
                rep = group["representative"]
                # Infer macro from closest taxonomy match
                gap_data = group.get("gap") or {}
                macro    = gap_data.get("closest_macro") or "Other"
                sub      = rep[:300]   # use query text as sub-industry name
                desc     = (
                    f"Companies matching the search query '{rep}'. "
                    f"This entry was auto-generated from a zero-result search query "
                    f"and may need human review and refinement."
                )

                vec = model.encode(
                    [rep],
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )[0].tolist()

                ok = add_taxonomy_entry(conn, macro, sub, desc, vec)
                status = "[green]✓[/green]" if ok else "[red]✗[/red]"
                console.print(f"  {status} {rep[:60]}")
                new_entries.append({"macro_industry": macro, "sub_industry": sub})

    # ── Summary of changes ─────────────────────
    if new_entries:
        console.print(f"\n[green]{len(new_entries)} new taxonomy entries added.[/green]")
        console.print(
            "[dim]Run `python scripts/build_taxonomy.py --recompute` to regenerate "
            "all embedding vectors, then re-run classify_taxonomy.py to update "
            "companies_final classifications.[/dim]"
        )
    else:
        console.print(
            "\n[dim]No taxonomy changes made. "
            "Use --add-missing for interactive mode or --auto-embed for automatic addition.[/dim]"
        )

    # ── Suggested next steps ───────────────────
    console.print()
    steps = Table(
        title="Recommended Actions",
        header_style="bold",
        box=box.SIMPLE,
    )
    steps.add_column("Priority", width=10)
    steps.add_column("Action")
    steps.add_column("Command")

    if gap_groups:
        steps.add_row(
            "[red]High[/red]",
            "Add missing taxonomy entries",
            "python scripts/taxonomy_repair.py --add-missing",
        )
        steps.add_row(
            "[yellow]Medium[/yellow]",
            "Rebuild taxonomy vectors",
            "python scripts/build_taxonomy.py --recompute",
        )
        steps.add_row(
            "[yellow]Medium[/yellow]",
            "Re-classify with updated taxonomy",
            "python scripts/classify_taxonomy.py --reset",
        )
        steps.add_row(
            "[blue]Low[/blue]",
            "Re-index into Elasticsearch",
            "python scripts/index_elasticsearch.py --reindex",
        )

    console.print(steps)
    conn.close()


if __name__ == "__main__":
    main()
