"""
Company Intelligence Platform — Build Taxonomy Library.

Reads taxonomy_definitions.json, encodes each sub-industry description
into a 384-dim embedding vector using sentence-transformers,
and stores the result in the taxonomy_library table.

This is a ONE-TIME setup step. Run before extract_tier12.py and
classify_taxonomy.py so the embedding classifier has vectors to compare.

Run: python scripts/build_taxonomy.py
     python scripts/build_taxonomy.py --json-path path/to/custom.json
     python scripts/build_taxonomy.py --recompute    (re-encode all)
"""

import sys
import json
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2
import psycopg2.extras
import structlog
import logging
import click
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from config.settings import settings

console = Console()
log = structlog.get_logger()

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "taxonomy_definitions.json"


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
def upsert_taxonomy_entry(
    conn: psycopg2.extensions.connection,
    macro_industry: str,
    sub_industry: str,
    description: str,
    embedding: list[float],
) -> bool:
    """Insert or update one taxonomy_library row. Returns True on success."""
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
        log.error("upsert_taxonomy_failed", sub_industry=sub_industry, error=str(e))
        conn.rollback()
        return False


def count_existing(conn: psycopg2.extensions.connection) -> int:
    """Count rows in taxonomy_library with embedding vectors."""
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM taxonomy_library WHERE embedding_vector IS NOT NULL")
            return cur.fetchone()[0]
    except Exception:
        return 0


def load_existing_sub_industries(conn: psycopg2.extensions.connection) -> set[str]:
    """Return set of sub_industry values that already have embedding vectors."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT sub_industry FROM taxonomy_library WHERE embedding_vector IS NOT NULL"
            )
            return {row[0] for row in cur.fetchall()}
    except Exception:
        return set()


# ──────────────────────────────────────────────
# Similarity sanity check
# ──────────────────────────────────────────────
def run_similarity_test(
    conn: psycopg2.extensions.connection,
    model,
) -> None:
    """
    Print the top-3 taxonomy matches for 3 test queries.

    Validates that the embedding classifier will work correctly.
    """
    if model is None:
        return

    test_queries = [
        "cloud ERP software for manufacturing companies",
        "agricultural drone crop monitoring",
        "private equity fund for tech startups",
    ]

    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                "SELECT sub_industry, embedding_vector FROM taxonomy_library "
                "WHERE embedding_vector IS NOT NULL"
            )
            rows = cur.fetchall()

        if not rows:
            return

        sub_industries = [r["sub_industry"] for r in rows]
        matrix = np.array([r["embedding_vector"] for r in rows], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms

        console.print("\n[bold]Similarity test (top-3 per query):[/bold]")

        for query in test_queries:
            vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
            sims = (matrix @ vec.T).flatten()
            top3 = np.argsort(sims)[::-1][:3]
            console.print(f"\n  Query: [cyan]{query}[/cyan]")
            for idx in top3:
                console.print(
                    f"    {round(float(sims[idx]), 3):.3f}  →  {sub_industries[idx]}"
                )

    except Exception as e:
        log.warning("similarity_test_failed", error=str(e))


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option(
    "--json-path",
    type=click.Path(exists=True),
    default=str(DEFAULT_TAXONOMY_PATH),
    show_default=True,
    help="Path to taxonomy_definitions.json",
)
@click.option(
    "--recompute",
    is_flag=True,
    default=False,
    help="Re-encode ALL entries, even those already in the DB.",
)
@click.option(
    "--batch-size",
    default=32,
    show_default=True,
    help="Encoding batch size for sentence-transformers.",
)
def main(json_path: str, recompute: bool, batch_size: int) -> None:
    """Build taxonomy_library by encoding sub-industry descriptions into vectors."""
    configure_logging()

    console.print("\n[bold cyan]Taxonomy Library Builder[/bold cyan]")
    console.print(f"Source: {json_path}\n")

    # ── Load taxonomy JSON ─────────────────────
    taxonomy_path = Path(json_path)
    try:
        entries = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        console.print(f"[dim]{len(entries)} taxonomy entries loaded from JSON.[/dim]")
    except Exception as e:
        console.print(f"[red]Failed to load taxonomy JSON: {e}[/red]")
        sys.exit(1)

    # Validate entries
    valid_entries = []
    skipped = 0
    for entry in entries:
        if not all(k in entry for k in ("macro_industry", "sub_industry", "description")):
            skipped += 1
            continue
        if len(entry["description"].strip()) < 50:
            skipped += 1
            continue
        valid_entries.append(entry)

    if skipped:
        console.print(f"[yellow]⚠ {skipped} entries skipped (missing fields or short description).[/yellow]")
    console.print(f"[dim]{len(valid_entries)} valid entries to process.[/dim]\n")

    # ── DB connection ──────────────────────────
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    # Determine which sub-industries need encoding
    if recompute:
        to_process = valid_entries
        console.print("[yellow]--recompute flag: re-encoding ALL entries.[/yellow]\n")
    else:
        existing = load_existing_sub_industries(conn)
        to_process = [e for e in valid_entries if e["sub_industry"] not in existing]
        if existing:
            console.print(f"[dim]{len(existing)} entries already have vectors. "
                          f"Processing {len(to_process)} new/missing entries.[/dim]")

    if not to_process:
        count = count_existing(conn)
        console.print(
            f"[green]✓ taxonomy_library already has {count} entries with vectors. "
            f"Nothing to do.[/green]\n"
            f"[dim]Use --recompute to force re-encoding.[/dim]"
        )
        run_similarity_test(conn, None)
        conn.close()
        return

    # ── Load model ────────────────────────────
    console.print("[dim]Loading sentence-transformers model...[/dim]")
    t0 = time.monotonic()
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        console.print(f"  [green]✓[/green] all-MiniLM-L6-v2 loaded "
                      f"({round(time.monotonic() - t0, 1)}s)\n")
    except Exception as e:
        console.print(f"[red]Model load failed: {e}[/red]")
        sys.exit(1)

    # ── Encode descriptions in batches ────────
    descriptions = [e["description"] for e in to_process]

    console.print(f"[dim]Encoding {len(descriptions)} descriptions...[/dim]")
    t_encode = time.monotonic()

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Encoding...", total=len(descriptions))

            all_embeddings = []
            for i in range(0, len(descriptions), batch_size):
                chunk = descriptions[i: i + batch_size]
                vecs = model.encode(
                    chunk,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )
                all_embeddings.extend(vecs.tolist())
                progress.update(task, advance=len(chunk))

    except Exception as e:
        console.print(f"[red]Encoding failed: {e}[/red]")
        conn.close()
        sys.exit(1)

    encode_elapsed = round(time.monotonic() - t_encode, 1)
    console.print(f"[dim]Encoding done in {encode_elapsed}s.[/dim]\n")

    # ── Upsert to DB ──────────────────────────
    success = 0
    failed = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[green]{task.fields[ok]}✓[/green] [red]{task.fields[fail]}✗[/red]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            "Saving to database...",
            total=len(to_process),
            ok=0, fail=0,
        )

        for entry, embedding in zip(to_process, all_embeddings):
            ok = upsert_taxonomy_entry(
                conn,
                macro_industry=entry["macro_industry"],
                sub_industry=entry["sub_industry"],
                description=entry["description"],
                embedding=embedding,
            )
            if ok:
                success += 1
            else:
                failed += 1
            progress.update(task, advance=1, ok=success, fail=failed)

    conn.close()

    # ── Re-open for similarity test ────────────
    conn2 = psycopg2.connect(settings.postgres_dsn)
    total_count = count_existing(conn2)

    # ── Summary ───────────────────────────────
    console.print()
    table = Table(title="Taxonomy Build Summary", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Entries in JSON",              str(len(valid_entries)))
    table.add_row("Newly embedded and stored",   str(success))
    table.add_row("[red]Failed[/red]",            str(failed))
    table.add_row("Total in taxonomy_library",    str(total_count))
    table.add_row("Encoding time",               f"{encode_elapsed}s")
    console.print(table)

    # Similarity validation
    run_similarity_test(conn2, model)
    conn2.close()

    console.print()
    console.print(
        f"[bold green]✓ taxonomy_library ready with {total_count} entries.[/bold green]"
    )
    console.print(
        "[dim]Verify: SELECT macro_industry, COUNT(*) FROM taxonomy_library "
        "GROUP BY macro_industry ORDER BY count DESC;[/dim]"
    )


if __name__ == "__main__":
    main()
