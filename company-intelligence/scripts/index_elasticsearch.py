"""
Company Intelligence Platform — Elasticsearch Indexer.

Reads companies_final from PostgreSQL, creates the ES index mapping
with dense_vector support, and bulk-indexes all active companies.

Features:
  - Idempotent: skips already-indexed companies (indexed_in_es=TRUE)
  - Batch size 500 for efficient bulk API usage
  - Updates indexed_in_es + indexed_at in Postgres after each batch
  - Rich progress bar with throughput tracking
  - --reindex flag to force re-index all companies
  - --delete-index flag to wipe and recreate the index

Run: python scripts/index_elasticsearch.py
     python scripts/index_elasticsearch.py --reindex
     python scripts/index_elasticsearch.py --delete-index --reindex
"""

import sys
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2
import psycopg2.extras
import structlog
import logging
import click
from elasticsearch import Elasticsearch, helpers
from elasticsearch.exceptions import NotFoundError, BadRequestError
from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, MofNCompleteColumn,
)
from rich.table import Table

from config.settings import settings

console = Console()
log = structlog.get_logger()

BATCH_SIZE = 500

# ──────────────────────────────────────────────
# Elasticsearch Index Mapping
# ──────────────────────────────────────────────
INDEX_MAPPING = {
    "settings": {
        "number_of_shards":   1,
        "number_of_replicas": 0,
        "refresh_interval":   "5s",          # reduce for bulk indexing
    },
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "company_id":         {"type": "keyword"},
            "name": {
                "type": "text",
                "analyzer": "english",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 512}},
            },
            "description": {
                "type": "text",
                "analyzer": "english",
            },
            "macro_industry":     {"type": "keyword"},
            "sub_industry": {
                "type": "keyword",
                "fields": {"text": {"type": "text", "analyzer": "english"}},
            },
            "niche_keywords": {
                "type": "text",
                "analyzer": "english",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
            },
            "embedding_vector": {
                "type":       "dense_vector",
                "dims":       384,
                "index":      True,
                "similarity": "cosine",
            },
            "employee_range":    {"type": "keyword"},
            "founded_year":      {"type": "integer"},
            "hq_city":           {"type": "keyword"},
            "hq_country":        {"type": "keyword"},
            "website":           {"type": "keyword"},
            "is_b2b":            {"type": "boolean"},
            "is_active":         {"type": "boolean"},
            "data_quality_score": {"type": "integer"},
            "taxonomy_score":    {"type": "float"},
            "indexed_at":        {"type": "date"},
        },
    },
}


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
def load_batch(
    conn: psycopg2.extensions.connection,
    batch_size: int,
    reindex: bool,
) -> list[dict]:
    """Load the next batch of companies to index."""
    where = "" if reindex else "WHERE cf.indexed_in_es = FALSE AND cf.is_active = TRUE"
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT
                    cf.id::text          AS company_id,
                    cf.name,
                    cf.description,
                    cf.macro_industry,
                    cf.sub_industry,
                    cf.niche_keywords,
                    cf.embedding_vector,
                    cf.employee_range,
                    cf.founded_year,
                    cf.hq_city,
                    cf.hq_country,
                    cf.website,
                    cf.is_b2b,
                    cf.is_active,
                    cf.data_quality_score,
                    cf.taxonomy_score
                FROM companies_final cf
                {where}
                ORDER BY cf.data_quality_score DESC
                LIMIT %s
                """,
                (batch_size,),
            )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error("load_batch_failed", error=str(e))
        conn.rollback()
        return []


def mark_indexed(
    conn: psycopg2.extensions.connection,
    company_ids: list[str],
) -> None:
    """Mark companies as indexed in Elasticsearch."""
    if not company_ids:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE companies_final
                SET indexed_in_es = TRUE, indexed_at = NOW()
                WHERE id = ANY(%s::uuid[])
                """,
                (company_ids,),
            )
        conn.commit()
    except Exception as e:
        log.error("mark_indexed_failed", error=str(e))
        conn.rollback()


def count_to_index(
    conn: psycopg2.extensions.connection,
    reindex: bool,
) -> tuple[int, int]:
    """Return (pending_count, total_active_count)."""
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM companies_final WHERE is_active = TRUE")
            total = cur.fetchone()[0]

            if reindex:
                pending = total
            else:
                cur.execute(
                    "SELECT COUNT(*) FROM companies_final WHERE indexed_in_es = FALSE AND is_active = TRUE"
                )
                pending = cur.fetchone()[0]

        return pending, total
    except Exception:
        return 0, 0


# ──────────────────────────────────────────────
# ES helpers
# ──────────────────────────────────────────────
def setup_index(es: Elasticsearch, delete: bool) -> bool:
    """
    Create the ES index with the correct mapping.

    Returns True if ready, False on failure.
    """
    index = settings.es_index_name

    if delete:
        try:
            es.indices.delete(index=index, ignore_unavailable=True)
            console.print(f"  [yellow]⚠[/yellow] Deleted existing index: [bold]{index}[/bold]")
        except Exception as e:
            console.print(f"  [red]Delete failed: {e}[/red]")

    try:
        exists = es.indices.exists(index=index)
        if exists:
            console.print(f"  [dim]Index '{index}' already exists. Skipping creation.[/dim]")
            return True

        es.indices.create(index=index, body=INDEX_MAPPING)
        console.print(f"  [green]✓[/green] Created index [bold]{index}[/bold] with kNN mapping")
        return True

    except BadRequestError as e:
        if "resource_already_exists_exception" in str(e):
            console.print(f"  [dim]Index '{index}' already exists.[/dim]")
            return True
        console.print(f"  [red]Index creation failed: {e}[/red]")
        return False

    except Exception as e:
        console.print(f"  [red]ES setup error: {e}[/red]")
        return False


def build_action(row: dict) -> Optional[dict]:
    """Convert a Postgres row to an Elasticsearch bulk action."""
    company_id = row.get("company_id")
    if not company_id:
        return None

    # Parse niche_keywords (stored as JSONB → may already be list)
    niche_kws = row.get("niche_keywords") or []
    if isinstance(niche_kws, str):
        try:
            niche_kws = json.loads(niche_kws)
        except Exception:
            niche_kws = []

    # embedding_vector must be a list of floats, or omit if NULL
    embedding = row.get("embedding_vector")

    doc: dict = {
        "company_id":         company_id,
        "name":               row.get("name") or "",
        "description":        row.get("description") or "",
        "macro_industry":     row.get("macro_industry") or "Other",
        "sub_industry":       row.get("sub_industry") or "",
        "niche_keywords":     niche_kws,
        "employee_range":     row.get("employee_range"),
        "founded_year":       row.get("founded_year"),
        "hq_city":            row.get("hq_city"),
        "hq_country":         row.get("hq_country"),
        "website":            row.get("website"),
        "is_b2b":             row.get("is_b2b"),
        "is_active":          bool(row.get("is_active", True)),
        "data_quality_score": row.get("data_quality_score") or 0,
        "taxonomy_score":     row.get("taxonomy_score"),
        "indexed_at":         datetime.now(timezone.utc).isoformat(),
    }

    # Only include embedding if it exists (kNN requires it)
    if embedding and isinstance(embedding, list) and len(embedding) == 384:
        doc["embedding_vector"] = embedding

    return {
        "_index": settings.es_index_name,
        "_id":    company_id,
        "_source": doc,
    }


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option("--batch-size", default=BATCH_SIZE, show_default=True,
              help="Companies per ES bulk batch.")
@click.option("--reindex", is_flag=True, default=False,
              help="Re-index all active companies, not just un-indexed ones.")
@click.option("--delete-index", is_flag=True, default=False,
              help="Delete and recreate the ES index before indexing.")
def main(batch_size: int, reindex: bool, delete_index: bool) -> None:
    """Index companies_final into Elasticsearch for hybrid search."""
    configure_logging()

    console.print("\n[bold cyan]Elasticsearch Indexer[/bold cyan]")
    console.print(f"Index: [bold]{settings.es_index_name}[/bold]  |  "
                  f"ES: {settings.elasticsearch_url}\n")

    # ── ES connection ──────────────────────────
    try:
        es = Elasticsearch(
            settings.elasticsearch_url,
            request_timeout=30,
            retry_on_timeout=True,
            max_retries=3,
        )
        info = es.info()
        console.print(f"  [green]✓[/green] Elasticsearch {info['version']['number']} connected")
    except Exception as e:
        console.print(f"[red]Elasticsearch connection failed: {e}[/red]")
        sys.exit(1)

    # ── PG connection ──────────────────────────
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    # ── Setup index ────────────────────────────
    console.print("\n[dim]Setting up Elasticsearch index...[/dim]")
    if not setup_index(es, delete=delete_index):
        sys.exit(1)

    # Set refresh_interval=-1 during bulk indexing for speed
    try:
        es.indices.put_settings(
            index=settings.es_index_name,
            body={"index.refresh_interval": "-1"}
        )
    except Exception:
        pass

    # ── Count ─────────────────────────────────
    pending, total = count_to_index(conn, reindex)
    console.print(f"\n[dim]Active companies: {total:,}  |  To index: {pending:,}[/dim]\n")

    if pending == 0:
        console.print("[green]✓ All active companies already indexed.[/green]")
        console.print("[dim]Use --reindex to force re-index.[/dim]")
        conn.close()
        return

    # ── Bulk index loop ────────────────────────
    t_start = time.monotonic()
    total_indexed  = 0
    total_skipped  = 0
    total_errors   = 0
    batch_num      = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn(
            "[green]{task.fields[ok]}✓[/green]  "
            "[red]{task.fields[err]}✗[/red]  "
            "[yellow]{task.fields[skip]}⤼[/yellow]"
        ),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            "Indexing...", total=pending, ok=0, err=0, skip=0,
        )

        while True:
            batch = load_batch(conn, batch_size, reindex)
            if not batch:
                break

            batch_num += 1
            actions = []
            company_ids_in_batch: list[str] = []

            for row in batch:
                action = build_action(row)
                if action:
                    actions.append(action)
                    company_ids_in_batch.append(row["company_id"])
                else:
                    total_skipped += 1

            if not actions:
                continue

            # Bulk index
            try:
                success, errors = helpers.bulk(
                    es,
                    actions,
                    raise_on_error=False,
                    raise_on_exception=False,
                    chunk_size=batch_size,
                )
                total_indexed += success
                total_errors  += len(errors)

                if errors:
                    for err in errors[:3]:
                        log.warning("es_bulk_error", error=str(err)[:200])

                # Mark indexed in Postgres
                mark_indexed(conn, company_ids_in_batch)

            except Exception as e:
                log.error("bulk_index_failed", batch=batch_num, error=str(e))
                total_errors += len(actions)

            progress.update(task, advance=len(batch),
                            ok=total_indexed, err=total_errors, skip=total_skipped)

    # Restore refresh interval
    try:
        es.indices.put_settings(
            index=settings.es_index_name,
            body={"index.refresh_interval": "1s"},
        )
        es.indices.refresh(index=settings.es_index_name)
    except Exception:
        pass

    elapsed = round(time.monotonic() - t_start, 1)
    conn.close()

    # ── Summary ───────────────────────────────
    console.print()
    table = Table(title="Indexing Summary", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Batches run",                    str(batch_num))
    table.add_row("[green]Successfully indexed[/green]", f"{total_indexed:,}")
    table.add_row("[yellow]Skipped (no action)[/yellow]", str(total_skipped))
    table.add_row("[red]Errors[/red]",              str(total_errors))
    table.add_row("Total time",                     f"{elapsed}s")
    table.add_row(
        "Throughput",
        f"{round(total_indexed / max(elapsed, 1))} docs/s",
    )
    console.print(table)
    console.print()
    console.print(f"[bold green]✓ {total_indexed:,} companies searchable in Elasticsearch.[/bold green]")
    console.print(
        f"[dim]Verify: GET {settings.elasticsearch_url}/{settings.es_index_name}/_count[/dim]"
    )
    console.print(
        "[dim]Test:   python scripts/search_cli.py[/dim]"
    )


if __name__ == "__main__":
    main()
