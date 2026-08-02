"""
Company Intelligence Platform — Tier 1 + 2 Extraction Orchestrator.

Processes all raw_crawls with extraction_status='pending':
  - Tier 1 (rules): handles ~40-50%, score >= 70 → saved as tier1_done
  - Tier 2 (NLP):   fills gaps, score >= 60 → saved as tier2_done
  - Score < 60:      saved with tier < 3, picked up by extract_tier3.py

Run: python scripts/extract_tier12.py
     python scripts/extract_tier12.py --batch-size 200
"""

import sys
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Add project root to path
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
from extraction.tier1_extractor import Tier1Extractor, ExtractedFields
from extraction.tier2_extractor import Tier2Extractor
from extraction.embedding_classifier import EmbeddingIndustryClassifier

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
CHECKPOINT_FILE = Path(__file__).resolve().parent.parent / ".extract_checkpoint.json"
TIER1_THRESHOLD  = 70
TIER2_THRESHOLD  = 60
DB_WRITE_BATCH   = 100
CORPUS_LIMIT     = 2000

CURRENT_YEAR = datetime.now(timezone.utc).year
MIN_FOUNDED_YEAR = 1800
# Allow up to one year in the future for newly-incorporated companies,
# but reject anything at or above the current year to block LLM hallucinations
# (e.g. returning the crawl year instead of a real founding date).
MAX_FOUNDED_YEAR = CURRENT_YEAR - 1

VALID_EMPLOYEE_RANGES = frozenset({
    "1-10", "10-50", "50-200", "200-500", "500-1000", "1000+",
})

console = Console()
log = structlog.get_logger()


# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
def configure_logging() -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )
    processors = [
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.PositionalArgumentsFormatter(),
    ]
    if settings.is_production:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


# ──────────────────────────────────────────────
# DB helpers
# ──────────────────────────────────────────────
def load_pending_batch(
    conn: psycopg2.extensions.connection,
    batch_size: int,
) -> list[dict]:
    """Load raw_crawls awaiting extraction."""
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    rc.id             AS raw_crawl_id,
                    rc.crawl_queue_id,
                    rc.final_url,
                    rc.title,
                    rc.meta_description,
                    rc.json_ld_blocks,
                    rc.open_graph_data,
                    rc.body_text,
                    rc.emails,
                    rc.phone_numbers,
                    rc.linkedin_url,
                    rc.word_count,
                    cq.sic_code,
                    cq.country_code
                FROM raw_crawls rc
                JOIN crawl_queue cq ON cq.id = rc.crawl_queue_id
                WHERE rc.extraction_status = 'pending'
                  AND rc.word_count > 0
                ORDER BY rc.crawled_at ASC
                LIMIT %s
                """,
                (batch_size,),
            )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error("load_pending_failed", error=str(e))
        conn.rollback()
        return []


def load_corpus(conn: psycopg2.extensions.connection, limit: int = CORPUS_LIMIT) -> list[str]:
    """Load body texts of already-crawled pages for TF-IDF IDF weighting."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT body_text FROM raw_crawls WHERE body_text IS NOT NULL LIMIT %s",
                (limit,),
            )
            rows = cur.fetchall()
        return [r[0] for r in rows if r[0]]
    except Exception as e:
        log.warning("load_corpus_failed", error=str(e))
        return []


def _sanitize_fields(fields: "ExtractedFields", raw_crawl_id: str) -> dict:
    """
    Validate and sanitize every field before the DB INSERT.

    Returns a plain dict of safe parameter values.  Any field that fails
    validation is replaced with None and logged at WARNING level so bad
    LLM output is visible without crashing the whole batch.
    """
    out: dict = {}

    # ── name ──────────────────────────────────────────────────────────────
    name = (fields.get("name") or "").strip()[:500] or None
    out["name"] = name

    # ── description ───────────────────────────────────────────────────────
    out["description"] = (fields.get("description") or "").strip() or None

    # ── industry ──────────────────────────────────────────────────────────
    out["macro_industry"] = (fields.get("macro_industry") or "").strip()[:200] or None
    out["sub_industry"]   = (fields.get("sub_industry")   or "").strip()[:300] or None

    # ── employee_range ────────────────────────────────────────────────────
    er = fields.get("employee_range")
    if er is not None and er not in VALID_EMPLOYEE_RANGES:
        log.warning(
            "field_sanitized",
            field="employee_range",
            raw_value=er,
            raw_crawl_id=raw_crawl_id,
        )
        er = None
    out["employee_range"] = er

    # ── founded_year ──────────────────────────────────────────────────────
    # LLMs commonly hallucinate the current year when no founding date is
    # present in the page.  Any year outside [1800, current_year-1] is
    # discarded so we never violate the DB CHECK constraint.
    fy = fields.get("founded_year")
    if fy is not None:
        try:
            fy = int(fy)
            if not (MIN_FOUNDED_YEAR <= fy <= MAX_FOUNDED_YEAR):
                log.warning(
                    "field_sanitized",
                    field="founded_year",
                    raw_value=fy,
                    reason=f"outside [{MIN_FOUNDED_YEAR}, {MAX_FOUNDED_YEAR}]",
                    raw_crawl_id=raw_crawl_id,
                )
                fy = None
        except (TypeError, ValueError):
            log.warning(
                "field_sanitized",
                field="founded_year",
                raw_value=fy,
                reason="not an integer",
                raw_crawl_id=raw_crawl_id,
            )
            fy = None
    out["founded_year"] = fy

    # ── location ──────────────────────────────────────────────────────────
    out["hq_city"]         = (fields.get("hq_city")         or "").strip()[:200] or None
    out["hq_country"]      = (fields.get("hq_country")      or "").strip()[:100] or None
    out["hq_country_code"] = (fields.get("hq_country_code") or "").strip()[:5]   or None

    # ── other ─────────────────────────────────────────────────────────────
    out["is_b2b"]   = fields.get("is_b2b")   # bool or None — always safe
    out["sic_code"] = (fields.get("sic_code") or "").strip()[:10] or None

    out["products_services"] = json.dumps(fields.get("products_services") or [])

    return out


def save_company_extracted(
    conn: psycopg2.extensions.connection,
    raw_crawl_id: str,
    crawl_queue_id: str,
    fields: "ExtractedFields",
    keywords: list[str],
    completeness_score: int,
    extraction_tier: int,
) -> Optional[str]:
    """Insert or update a companies_extracted record (idempotent via ON CONFLICT)."""
    sql = """
        INSERT INTO companies_extracted (
            raw_crawl_id, crawl_queue_id,
            name, description, macro_industry, sub_industry,
            employee_range, founded_year,
            hq_city, hq_country, hq_country_code,
            is_b2b, products_services, sic_code,
            completeness_score, confidence_score,
            extraction_tier, taxonomy_status
        ) VALUES (
            %(raw_crawl_id)s, %(crawl_queue_id)s,
            %(name)s, %(description)s, %(macro_industry)s, %(sub_industry)s,
            %(employee_range)s, %(founded_year)s,
            %(hq_city)s, %(hq_country)s, %(hq_country_code)s,
            %(is_b2b)s, %(products_services)s::jsonb, %(sic_code)s,
            %(completeness_score)s, %(confidence_score)s,
            %(extraction_tier)s, 'pending'
        )
        ON CONFLICT (raw_crawl_id) DO UPDATE SET
            name                = EXCLUDED.name,
            description         = EXCLUDED.description,
            macro_industry      = EXCLUDED.macro_industry,
            sub_industry        = EXCLUDED.sub_industry,
            employee_range      = EXCLUDED.employee_range,
            founded_year        = EXCLUDED.founded_year,
            hq_city             = EXCLUDED.hq_city,
            hq_country          = EXCLUDED.hq_country,
            hq_country_code     = EXCLUDED.hq_country_code,
            is_b2b              = EXCLUDED.is_b2b,
            products_services   = EXCLUDED.products_services,
            sic_code            = EXCLUDED.sic_code,
            completeness_score  = EXCLUDED.completeness_score,
            confidence_score    = EXCLUDED.confidence_score,
            extraction_tier     = EXCLUDED.extraction_tier,
            updated_at          = NOW()
        RETURNING id
    """

    safe = _sanitize_fields(fields, raw_crawl_id)

    # Confidence = completeness + tier bonus, clamped to [0, 100]
    confidence = max(0, min(100, completeness_score + (extraction_tier * 5)))

    params = {
        "raw_crawl_id":       raw_crawl_id,
        "crawl_queue_id":     crawl_queue_id,
        "completeness_score": max(0, min(100, completeness_score)),
        "confidence_score":   confidence,
        "extraction_tier":    extraction_tier,
        **safe,
    }

    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        conn.commit()
        return str(row[0]) if row else None
    except Exception as e:
        log.error("save_extracted_failed", raw_crawl_id=raw_crawl_id, error=str(e))
        conn.rollback()
        return None


def mark_raw_crawl_status(
    conn: psycopg2.extensions.connection,
    raw_crawl_ids: list[str],
    status: str,
    tier: Optional[int] = None,
) -> None:
    """Bulk-update extraction_status on raw_crawls."""
    try:
        with conn.cursor() as cur:
            if tier is not None:
                cur.execute(
                    """
                    UPDATE raw_crawls
                    SET extraction_status = %s, extraction_tier = %s
                    WHERE id = ANY(%s::uuid[])
                    """,
                    (status, tier, raw_crawl_ids),
                )
            else:
                cur.execute(
                    "UPDATE raw_crawls SET extraction_status = %s WHERE id = ANY(%s::uuid[])",
                    (status, raw_crawl_ids),
                )
        conn.commit()
    except Exception as e:
        log.error("mark_status_failed", error=str(e))
        conn.rollback()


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
        "tier1_saved": 0,
        "tier2_saved": 0,
        "passed_to_tier3": 0,
        "failed": 0,
    }


def save_checkpoint(data: dict) -> None:
    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    CHECKPOINT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option("--batch-size", default=500, show_default=True,
              help="Raw crawls to load per loop iteration.")
@click.option("--skip-tier2", is_flag=True, default=False,
              help="Only run Tier 1 (useful for quick first pass).")
def main(batch_size: int, skip_tier2: bool) -> None:
    """Run Tier 1 + Tier 2 extraction across all pending raw crawls."""
    configure_logging()

    console.print("\n[bold cyan]Extraction Pipeline — Tier 1 + Tier 2[/bold cyan]")
    console.print(
        f"Tier 1 threshold: {TIER1_THRESHOLD} | "
        f"Tier 2 threshold: {TIER2_THRESHOLD} | "
        f"Batch: {batch_size}\n"
    )

    # ── DB connection ──────────────────────────
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    # ── Load models ONCE ───────────────────────
    console.print("[dim]Loading NLP models (one-time)...[/dim]")
    t_model = time.monotonic()

    try:
        import spacy
        nlp = spacy.load("en_core_web_lg")
        console.print("  [green]✓[/green] spaCy en_core_web_lg loaded")
    except OSError:
        console.print(
            "[yellow]⚠ spaCy en_core_web_lg not found. "
            "Run: python -m spacy download en_core_web_lg[/yellow]\n"
            "[yellow]  Falling back to en_core_web_sm...[/yellow]"
        )
        try:
            nlp = spacy.load("en_core_web_sm")
            console.print("  [yellow]✓[/yellow] spaCy en_core_web_sm loaded (reduced accuracy)")
        except Exception:
            console.print("[red]No spaCy model available. Cannot run Tier 2.[/red]")
            skip_tier2 = True
            nlp = None

    try:
        from sentence_transformers import SentenceTransformer
        sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        console.print("  [green]✓[/green] all-MiniLM-L6-v2 loaded")
    except Exception as e:
        console.print(f"[red]sentence-transformers load failed: {e}[/red]")
        sys.exit(1)

    # Embedding classifier (taxonomy from DB)
    classifier = EmbeddingIndustryClassifier(sentence_model)
    taxonomy_count = classifier.load(conn)
    if taxonomy_count == 0:
        console.print(
            "[yellow]⚠ taxonomy_library is empty. "
            "Industry classification will be skipped.\n"
            "  Run: python scripts/build_taxonomy.py[/yellow]"
        )
    else:
        console.print(f"  [green]✓[/green] {taxonomy_count} taxonomy entries loaded")

    model_elapsed = round(time.monotonic() - t_model, 1)
    console.print(f"[dim]Models ready in {model_elapsed}s[/dim]\n")

    # Initialise extractors
    t1 = Tier1Extractor()
    t2_extractor: Optional[Tier2Extractor] = None
    if not skip_tier2 and nlp is not None:
        t2_extractor = Tier2Extractor(nlp, sentence_model, classifier)

    # Load TF-IDF corpus upfront
    console.print("[dim]Loading TF-IDF corpus...[/dim]")
    corpus = load_corpus(conn, CORPUS_LIMIT)
    console.print(f"[dim]{len(corpus)} documents in TF-IDF corpus.[/dim]\n")

    # ── Checkpoint ────────────────────────────
    ckpt = load_checkpoint()
    total_processed   = ckpt["total_processed"]
    grand_tier1_saved  = ckpt["tier1_saved"]
    grand_tier2_saved  = ckpt["tier2_saved"]
    grand_tier3_queue  = ckpt["passed_to_tier3"]
    grand_failed       = ckpt["failed"]
    t_grand = time.monotonic()
    batch_num = 0

    # ── Main loop ──────────────────────────────
    while True:
        batch = load_pending_batch(conn, batch_size)
        if not batch:
            if batch_num == 0:
                console.print("[yellow]No pending raw crawls to extract.[/yellow]")
            else:
                console.print("\n[bold green]All pending raw crawls extracted.[/bold green]")
            break

        batch_num += 1
        console.rule(f"[bold cyan]Batch {batch_num}[/bold cyan] — {len(batch)} records")

        batch_tier1 = 0
        batch_tier2 = 0
        batch_tier3 = 0
        batch_failed = 0

        # Accumulator for bulk DB writes
        tier1_done_ids: list[str] = []
        tier2_done_ids: list[str] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn(
                "[cyan]{task.fields[t1]}T1[/cyan] "
                "[blue]{task.fields[t2]}T2[/blue] "
                "[yellow]{task.fields[t3]}T3[/yellow]"
            ),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Extracting batch {batch_num}...",
                total=len(batch),
                t1=0, t2=0, t3=0,
            )

            for i, record in enumerate(batch):
                raw_crawl_id  = str(record["raw_crawl_id"])
                crawl_queue_id = str(record["crawl_queue_id"])
                saved_id: Optional[str] = None
                extraction_tier = 1

                try:
                    # ── Tier 1 ──────────────────
                    t1_fields, t1_score = t1.extract(record)

                    if t1_score >= TIER1_THRESHOLD:
                        saved_id = save_company_extracted(
                            conn, raw_crawl_id, crawl_queue_id,
                            t1_fields, [], t1_score, 1,
                        )
                        extraction_tier = 1
                        batch_tier1 += 1
                        tier1_done_ids.append(raw_crawl_id)

                    elif t2_extractor is not None:
                        # ── Tier 2 ──────────────
                        t2_fields, keywords = t2_extractor.extract(
                            record, t1_fields, corpus,
                        )

                        # Recompute completeness with merged Tier1+2 data
                        t2_score = t1.compute_completeness(t2_fields, record)

                        if t2_score >= TIER2_THRESHOLD:
                            saved_id = save_company_extracted(
                                conn, raw_crawl_id, crawl_queue_id,
                                t2_fields, keywords, t2_score, 2,
                            )
                            extraction_tier = 2
                            batch_tier2 += 1
                            tier2_done_ids.append(raw_crawl_id)
                        else:
                            # Low quality → save anyway, Tier 3 will enrich
                            saved_id = save_company_extracted(
                                conn, raw_crawl_id, crawl_queue_id,
                                t2_fields, keywords, t2_score, 2,
                            )
                            extraction_tier = 2
                            batch_tier3 += 1
                            tier2_done_ids.append(raw_crawl_id)

                    else:
                        # Skip_tier2 mode OR Tier 1 insufficient but no Tier 2
                        saved_id = save_company_extracted(
                            conn, raw_crawl_id, crawl_queue_id,
                            t1_fields, [], t1_score, 1,
                        )
                        extraction_tier = 1
                        batch_tier3 += 1
                        tier1_done_ids.append(raw_crawl_id)

                    if not saved_id:
                        batch_failed += 1

                except Exception as e:
                    log.warning("extraction_error", raw_crawl_id=raw_crawl_id, error=str(e))
                    batch_failed += 1

                # Periodic DB flush for status updates
                if len(tier1_done_ids) >= DB_WRITE_BATCH:
                    mark_raw_crawl_status(conn, tier1_done_ids, "tier1_done", 1)
                    tier1_done_ids.clear()
                if len(tier2_done_ids) >= DB_WRITE_BATCH:
                    mark_raw_crawl_status(conn, tier2_done_ids, "tier2_done", 2)
                    tier2_done_ids.clear()

                progress.update(task, advance=1, t1=batch_tier1, t2=batch_tier2, t3=batch_tier3)

            # Flush remaining status updates
            if tier1_done_ids:
                mark_raw_crawl_status(conn, tier1_done_ids, "tier1_done", 1)
            if tier2_done_ids:
                mark_raw_crawl_status(conn, tier2_done_ids, "tier2_done", 2)

        batch_total = len(batch)
        console.print(
            f"  Batch {batch_num}: "
            f"[cyan]T1={batch_tier1}[/cyan]  "
            f"[blue]T2={batch_tier2}[/blue]  "
            f"[yellow]→T3={batch_tier3}[/yellow]  "
            f"[red]fail={batch_failed}[/red]  "
            f"of {batch_total}"
        )

        total_processed  += batch_total
        grand_tier1_saved += batch_tier1
        grand_tier2_saved += batch_tier2
        grand_tier3_queue += batch_tier3
        grand_failed      += batch_failed

        ckpt.update({
            "total_processed": total_processed,
            "tier1_saved":     grand_tier1_saved,
            "tier2_saved":     grand_tier2_saved,
            "passed_to_tier3": grand_tier3_queue,
            "failed":          grand_failed,
        })
        save_checkpoint(ckpt)

    grand_elapsed = round(time.monotonic() - t_grand, 1)
    conn.close()

    # ── Grand summary ──────────────────────────
    console.print()
    table = Table(title="Extraction Summary (Tier 1 + 2)", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Total raw crawls processed",                str(total_processed))
    table.add_row("[cyan]Saved at Tier 1 (rules)[/cyan]",     str(grand_tier1_saved))
    table.add_row("[blue]Saved at Tier 2 (NLP)[/blue]",       str(grand_tier2_saved))
    table.add_row("[yellow]Queued for Tier 3 (LLM)[/yellow]", str(grand_tier3_queue))
    table.add_row("[red]Failed[/red]",                         str(grand_failed))
    table.add_row("Total time",                                f"{grand_elapsed}s")

    tier12_total = grand_tier1_saved + grand_tier2_saved
    pct = round(tier12_total / max(total_processed, 1) * 100, 1)
    table.add_row("Coverage (T1+T2)",                          f"{pct}%")

    console.print(table)
    console.print()
    console.print(
        "[bold green]✓ Extraction complete. "
        "companies_extracted table populated.[/bold green]"
    )
    console.print(
        "[dim]Verify: SELECT extraction_tier, COUNT(*) FROM companies_extracted "
        "GROUP BY extraction_tier;[/dim]"
    )
    console.print(
        "[dim]Quality: SELECT AVG(completeness_score), MIN(completeness_score), "
        "MAX(completeness_score) FROM companies_extracted;[/dim]"
    )

    if grand_tier3_queue > 0:
        console.print(
            f"\n[yellow]{grand_tier3_queue} companies scored below {TIER2_THRESHOLD}. "
            "Run extract_tier3.py to enrich them with GPT-4o mini.[/yellow]"
        )

    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()


if __name__ == "__main__":
    main()
