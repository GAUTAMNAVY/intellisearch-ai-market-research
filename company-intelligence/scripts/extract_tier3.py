"""
Company Intelligence Platform — extract_tier3.py

Runs GPT-4o mini (Tier 3) extraction on companies that scored below
threshold in Tier 1+2 extraction (completeness_score < 60).

Processes: companies_extracted WHERE completeness_score < 60
Updates:   companies_extracted with richer fields + confidence_score
           raw_crawls.extraction_status → 'tier3_done' or 'low_quality'

Run: python scripts/extract_tier3.py
     python scripts/extract_tier3.py --batch-size 50 --dry-run
     python scripts/extract_tier3.py --min-word-count 100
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
from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, MofNCompleteColumn,
)
from rich.table import Table

from config.settings import settings
from extraction.tier3_extractor import Tier3LLMExtractor

console = Console()
log = structlog.get_logger()

CHECKPOINT_FILE = Path(__file__).resolve().parent.parent / ".tier3_checkpoint.json"

# Thresholds
TIER3_CONFIDENCE_THRESHOLD = 60    # below this → low_quality
MIN_WORD_COUNT_DEFAULT     = 50    # skip pages with too little text
DB_WRITE_BATCH             = 25    # commit every N records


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
def load_tier3_batch(
    conn: psycopg2.extensions.connection,
    batch_size: int,
    min_word_count: int,
) -> list[dict]:
    """
    Load companies_extracted rows needing Tier 3 enrichment,
    joined with their raw_crawl content.
    """
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    ce.id                 AS extracted_id,
                    ce.raw_crawl_id,
                    ce.crawl_queue_id,
                    ce.completeness_score AS t2_score,
                    rc.final_url,
                    rc.title,
                    rc.meta_description,
                    rc.body_text,
                    rc.word_count,
                    rc.emails,
                    rc.phone_numbers
                FROM companies_extracted ce
                JOIN raw_crawls rc ON rc.id = ce.raw_crawl_id
                WHERE ce.completeness_score < 60
                  AND rc.extraction_status NOT IN ('tier3_done', 'low_quality')
                  AND rc.word_count >= %s
                ORDER BY rc.word_count DESC
                LIMIT %s
                """,
                (min_word_count, batch_size),
            )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error("load_tier3_batch_failed", error=str(e))
        conn.rollback()
        return []


def update_companies_extracted(
    conn: psycopg2.extensions.connection,
    extracted_id: str,
    result: dict,
    confidence: int,
) -> bool:
    """
    Merge Tier 3 LLM results into the existing companies_extracted row.

    Only updates fields that are NULL or empty — preserves Tier 1+2 data.
    """
    sql = """
        UPDATE companies_extracted SET
            name               = COALESCE(NULLIF(name, ''), %(name)s),
            description        = COALESCE(NULLIF(description, ''), %(description)s),
            macro_industry     = COALESCE(NULLIF(macro_industry, ''), %(macro_industry)s),
            sub_industry       = COALESCE(NULLIF(sub_industry, ''), %(sub_industry)s),
            employee_range     = COALESCE(employee_range, %(employee_range)s),
            founded_year       = COALESCE(founded_year, %(founded_year)s),
            hq_city            = COALESCE(NULLIF(hq_city, ''), %(hq_city)s),
            hq_country         = COALESCE(NULLIF(hq_country, ''), %(hq_country)s),
            is_b2b             = COALESCE(is_b2b, %(is_b2b)s),
            products_services  = CASE
                WHEN products_services IS NULL OR products_services = '[]'::jsonb
                THEN %(products_services)s::jsonb
                ELSE products_services
            END,
            confidence_score   = %(confidence_score)s,
            extraction_tier    = 3,
            taxonomy_status    = 'pending',
            updated_at         = NOW()
        WHERE id = %(extracted_id)s
    """
    params = {
        "extracted_id":      extracted_id,
        "name":              result.get("name"),
        "description":       result.get("description"),
        "macro_industry":    result.get("macro_industry"),
        "sub_industry":      result.get("sub_industry"),
        "employee_range":    result.get("employee_range"),
        "founded_year":      result.get("founded_year"),
        "hq_city":           result.get("hq_city"),
        "hq_country":        result.get("hq_country"),
        "is_b2b":            result.get("is_b2b"),
        "products_services": json.dumps(result.get("products_services") or []),
        "confidence_score":  confidence,
    }

    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
        conn.commit()
        return True
    except Exception as e:
        log.error("update_extracted_failed", extracted_id=extracted_id, error=str(e))
        conn.rollback()
        return False


def mark_raw_crawl_tier3_status(
    conn: psycopg2.extensions.connection,
    raw_crawl_ids: list[str],
    status: str,
) -> None:
    """Bulk update raw_crawls extraction_status."""
    if not raw_crawl_ids:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE raw_crawls
                SET extraction_status = %s, extraction_tier = 3
                WHERE id = ANY(%s::uuid[])
                """,
                (status, raw_crawl_ids),
            )
        conn.commit()
    except Exception as e:
        log.error("mark_tier3_status_failed", error=str(e))
        conn.rollback()


def count_pending_tier3(conn: psycopg2.extensions.connection, min_word_count: int) -> int:
    """Count companies still needing Tier 3 processing."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) FROM companies_extracted ce
                JOIN raw_crawls rc ON rc.id = ce.raw_crawl_id
                WHERE ce.completeness_score < 60
                  AND rc.extraction_status NOT IN ('tier3_done', 'low_quality')
                  AND rc.word_count >= %s
                """,
                (min_word_count,),
            )
            return cur.fetchone()[0]
    except Exception:
        return 0


# ──────────────────────────────────────────────
# Checkpoint
# ──────────────────────────────────────────────
def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        try:
            return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "total_processed": 0,
        "tier3_done":      0,
        "low_quality":     0,
        "failed":          0,
        "total_cost_usd":  0.0,
    }


def save_checkpoint(data: dict) -> None:
    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    CHECKPOINT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option("--batch-size", default=100, show_default=True,
              help="Companies to process per loop (controls memory usage).")
@click.option("--min-word-count", default=MIN_WORD_COUNT_DEFAULT, show_default=True,
              help="Skip raw crawls with fewer than this many words.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Show count and exit without making API calls or DB changes.")
def main(batch_size: int, min_word_count: int, dry_run: bool) -> None:
    """
    Run Tier 3 LLM extraction (GPT-4o mini) on low-completeness companies.
    """
    configure_logging()

    console.print("\n[bold cyan]Extraction Pipeline — Tier 3 (GPT-4o mini)[/bold cyan]")
    console.print(
        f"Model: {settings.openai_model_tier3} | "
        f"Confidence threshold: {TIER3_CONFIDENCE_THRESHOLD} | "
        f"Min word count: {min_word_count}\n"
    )

    # ── DB connection ──────────────────────────
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    total_pending = count_pending_tier3(conn, min_word_count)
    console.print(f"[dim]Companies pending Tier 3: {total_pending:,}[/dim]\n")

    if dry_run:
        console.print(
            f"[yellow]--dry-run mode. {total_pending} companies would be processed.[/yellow]\n"
            f"Estimated cost: ~${round(total_pending * 0.0008, 2)} USD "
            f"(assuming ~4,000 chars/page)\n"
        )
        conn.close()
        return

    if total_pending == 0:
        console.print("[green]✓ No companies require Tier 3 processing.[/green]")
        conn.close()
        return

    # ── Checkpoint ────────────────────────────
    ckpt = load_checkpoint()
    total_processed = ckpt["total_processed"]
    grand_done      = ckpt["tier3_done"]
    grand_lq        = ckpt["low_quality"]
    grand_failed    = ckpt["failed"]
    grand_cost      = ckpt["total_cost_usd"]

    t_grand = time.monotonic()
    batch_num = 0

    extractor = Tier3LLMExtractor()

    # ── Main loop ──────────────────────────────
    while True:
        batch = load_tier3_batch(conn, batch_size, min_word_count)

        if not batch:
            if batch_num == 0:
                console.print("[yellow]No records found for Tier 3.[/yellow]")
            else:
                console.print("\n[bold green]Tier 3 extraction complete.[/bold green]")
            break

        batch_num += 1
        console.rule(f"[bold cyan]Batch {batch_num}[/bold cyan] — {len(batch)} companies")

        batch_done   = 0
        batch_lq     = 0
        batch_failed = 0

        done_ids: list[str]   = []
        lq_ids:   list[str]   = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn(
                "[green]{task.fields[done]}✓[/green] "
                "[yellow]{task.fields[lq]}≈[/yellow] "
                "[red]{task.fields[fail]}✗[/red]"
            ),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Batch {batch_num}...",
                total=len(batch),
                done=0, lq=0, fail=0,
            )

            for record in batch:
                extracted_id  = str(record["extracted_id"])
                raw_crawl_id  = str(record["raw_crawl_id"])

                result = extractor.extract(record)

                if result is None:
                    batch_failed += 1
                    lq_ids.append(raw_crawl_id)
                    progress.update(task, advance=1,
                                    done=batch_done, lq=batch_lq, fail=batch_failed)
                    continue

                confidence = result.get("confidence_score", 0)

                # Update companies_extracted regardless of confidence
                updated = update_companies_extracted(conn, extracted_id, result, confidence)

                if not updated:
                    batch_failed += 1
                    lq_ids.append(raw_crawl_id)
                elif confidence >= TIER3_CONFIDENCE_THRESHOLD:
                    batch_done += 1
                    done_ids.append(raw_crawl_id)
                else:
                    batch_lq += 1
                    lq_ids.append(raw_crawl_id)

                # Periodic flush
                if len(done_ids) >= DB_WRITE_BATCH:
                    mark_raw_crawl_tier3_status(conn, done_ids, "tier3_done")
                    done_ids.clear()

                if len(lq_ids) >= DB_WRITE_BATCH:
                    mark_raw_crawl_tier3_status(conn, lq_ids, "low_quality")
                    lq_ids.clear()

                progress.update(task, advance=1,
                                done=batch_done, lq=batch_lq, fail=batch_failed)

        # Flush remaining
        if done_ids:
            mark_raw_crawl_tier3_status(conn, done_ids, "tier3_done")
        if lq_ids:
            mark_raw_crawl_tier3_status(conn, lq_ids, "low_quality")

        stats = extractor.session_stats
        batch_cost = stats["estimated_cost_usd"]

        console.print(
            f"  Batch {batch_num}: [green]{batch_done}✓[/green]  "
            f"[yellow]{batch_lq} low-quality[/yellow]  "
            f"[red]{batch_failed} failed[/red]  "
            f"| Cost so far: ${batch_cost:.4f}"
        )

        total_processed += len(batch)
        grand_done      += batch_done
        grand_lq        += batch_lq
        grand_failed    += batch_failed
        grand_cost       = batch_cost   # session running total

        ckpt.update({
            "total_processed": total_processed,
            "tier3_done":      grand_done,
            "low_quality":     grand_lq,
            "failed":          grand_failed,
            "total_cost_usd":  grand_cost,
        })
        save_checkpoint(ckpt)

    # ── Grand summary ──────────────────────────
    grand_elapsed = round(time.monotonic() - t_grand, 1)
    final_stats   = extractor.session_stats
    conn.close()

    console.print()
    table = Table(title="Tier 3 Extraction Summary", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Companies processed",          str(total_processed))
    table.add_row("[green]Tier 3 done (high confidence)[/green]", str(grand_done))
    table.add_row("[yellow]Low quality (saved)[/yellow]",         str(grand_lq))
    table.add_row("[red]API failures[/red]",                      str(grand_failed))
    table.add_row("Total API calls",               str(final_stats["total_requests"]))
    table.add_row("Input tokens",                  f"{final_stats['total_input_tokens']:,}")
    table.add_row("Output tokens",                 f"{final_stats['total_output_tokens']:,}")
    table.add_row("[bold]Estimated cost (USD)[/bold]",
                  f"[bold green]${final_stats['estimated_cost_usd']:.4f}[/bold green]")
    table.add_row("Total time",                    f"{grand_elapsed}s")
    console.print(table)
    console.print()
    console.print("[bold green]✓ Tier 3 complete.[/bold green]")
    console.print(
        "[dim]Verify: SELECT extraction_tier, COUNT(*), AVG(confidence_score)::int "
        "FROM companies_extracted GROUP BY extraction_tier ORDER BY extraction_tier;[/dim]"
    )

    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()


if __name__ == "__main__":
    main()
