"""
Company Intelligence Platform — OpenCorporates CSV Importer.

Seeds crawl_queue from an OpenCorporates bulk data CSV file.
The CSV must be provided by the user.

Expected columns:
    company_number, name, status, sic_code, address, website

Run:
    python scripts/import_opencorporates.py --input /path/to/export.csv
    python scripts/import_opencorporates.py --input data.csv --country IN
"""

import sys
import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2
import psycopg2.extras
import structlog
import logging
import click
from rapidfuzz import fuzz, process
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from config.settings import settings
from extraction.sic_mapper import sic_to_industries

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
CHECKPOINT_FILE = Path(__file__).resolve().parent.parent / ".opencorp_checkpoint.json"
DEDUP_THRESHOLD = 90
BATCH_SIZE = 500

DOMAIN_BLOCKLIST = {
    "linkedin.com", "facebook.com", "twitter.com", "x.com",
    "instagram.com", "youtube.com", "wikipedia.org", "wikimedia.org",
    "github.com",
}

UTM_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign",
    "utm_term", "utm_content", "fbclid", "gclid", "ref",
}

# Map common country abbreviations / names to 2-letter codes
COUNTRY_CODE_MAP: dict[str, str] = {
    "india": "IN",
    "united states": "US",
    "usa": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "germany": "DE",
    "france": "FR",
    "canada": "CA",
    "australia": "AU",
    "singapore": "SG",
}

console = Console()
log = structlog.get_logger()


# ──────────────────────────────────────────────
# Logging setup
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
# URL utilities (same logic as Wikidata importer)
# ──────────────────────────────────────────────
def clean_url(raw_url: str) -> Optional[str]:
    """Normalise and clean a company URL. Returns None if invalid."""
    try:
        url = raw_url.strip()
        if not url:
            return None

        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        parsed = urlparse(url)
        if not parsed.netloc:
            return None

        domain = extract_domain(url)
        if domain in DOMAIN_BLOCKLIST:
            return None

        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in (".pdf", ".doc", ".docx", ".zip", ".xls")):
            return None

        original_qs = parse_qs(parsed.query, keep_blank_values=False)
        filtered_qs = {k: v for k, v in original_qs.items() if k.lower() not in UTM_PARAMS}
        new_query = urlencode(filtered_qs, doseq=True)

        clean = urlunparse(("https", parsed.netloc.lower(), "/", "", new_query, ""))
        return clean.rstrip("/")

    except Exception:
        return None


def extract_domain(url: str) -> str:
    """Extract bare domain without www. for deduplication."""
    try:
        netloc = urlparse(url).netloc.lower()
        netloc = re.sub(r"^www\.", "", netloc)
        return netloc.split(":")[0]
    except Exception:
        return ""


def is_duplicate(domain: str, existing_domains: set[str]) -> bool:
    """Fuzzy domain deduplication against existing set."""
    if not domain or not existing_domains:
        return False
    if domain in existing_domains:
        return True
    match = process.extractOne(domain, existing_domains, scorer=fuzz.ratio)
    return bool(match and match[1] >= DEDUP_THRESHOLD)


# ──────────────────────────────────────────────
# Address → country code extraction
# ──────────────────────────────────────────────
def extract_country_code(address: str, default_code: str = "IN") -> str:
    """
    Best-effort country code extraction from an address string.

    Looks for known country names/codes at the end of the address.
    Falls back to default_code.
    """
    if not address:
        return default_code

    addr_lower = address.lower()

    for name, code in COUNTRY_CODE_MAP.items():
        if name in addr_lower:
            return code

    # Check for 2-letter country code at end: ", IN" or " (IN)"
    match = re.search(r"[,\s(]([A-Z]{2})[)\s]*$", address.strip())
    if match:
        return match.group(1)

    return default_code


# ──────────────────────────────────────────────
# CSV column detector
# ──────────────────────────────────────────────
def detect_columns(headers: list[str]) -> dict[str, str]:
    """
    Map CSV headers to expected field names.

    Returns a mapping like:
      {"name": "Company Name", "website": "url", "status": "Status", ...}
    """
    mapping: dict[str, str] = {}
    headers_lower = [h.lower().strip() for h in headers]
    header_orig = {h.lower().strip(): h for h in headers}

    candidates: dict[str, list[str]] = {
        "name": ["name", "company_name", "company name", "companyname", "trading_name"],
        "website": ["website", "url", "website_url", "web", "homepage", "site"],
        "status": ["status", "company_status", "active"],
        "sic_code": ["sic_code", "sic", "industry_code", "sic code"],
        "address": ["address", "registered_address", "hq_address", "location"],
        "company_number": ["company_number", "id", "company_id", "registration_number"],
    }

    for field, aliases in candidates.items():
        for alias in aliases:
            if alias in headers_lower:
                mapping[field] = header_orig[alias]
                break

    return mapping


# ──────────────────────────────────────────────
# DB helpers
# ──────────────────────────────────────────────
def get_existing_domains(conn: psycopg2.extensions.connection) -> set[str]:
    """Load existing domains for deduplication."""
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT domain FROM crawl_queue WHERE domain IS NOT NULL")
            return {r[0] for r in cur.fetchall() if r[0]}
    except Exception as e:
        log.warning("get_domains_failed", error=str(e))
        conn.rollback()
        return set()


def insert_batch(
    conn: psycopg2.extensions.connection,
    batch: list[dict],
) -> tuple[int, int]:
    """Insert a batch of records. Returns (inserted, skipped)."""
    inserted = 0
    skipped = 0

    sql = """
        INSERT INTO crawl_queue
            (company_name, website_url, source, priority, sic_code, country_code)
        VALUES
            (%(company_name)s, %(website_url)s, %(source)s, %(priority)s,
             %(sic_code)s, %(country_code)s)
        ON CONFLICT (website_url) DO NOTHING
    """

    try:
        with conn.cursor() as cur:
            for record in batch:
                try:
                    cur.execute(sql, record)
                    if cur.rowcount > 0:
                        inserted += 1
                    else:
                        skipped += 1
                except Exception as e:
                    log.warning("insert_row_failed", error=str(e), url=record.get("website_url"))
                    conn.rollback()
                    skipped += 1
                    continue
        conn.commit()
    except Exception as e:
        log.error("batch_commit_failed", error=str(e))
        conn.rollback()

    return inserted, skipped


# ──────────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────────
def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        try:
            return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"rows_read": 0, "total_inserted": 0, "total_skipped": 0}


def save_checkpoint(data: dict) -> None:
    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    CHECKPOINT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option(
    "--input", "input_path",
    required=False,
    type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True),
    help="Path to OpenCorporates CSV export file.",
)
@click.option(
    "--country", "country_code",
    default=None,
    help="2-letter country code (e.g. IN, US). Overrides address parsing.",
)
@click.option(
    "--encoding", "file_encoding",
    default="utf-8-sig",
    help="CSV file encoding (default: utf-8-sig).",
)
@click.option(
    "--resume/--no-resume",
    default=True,
    help="Resume from last checkpoint (default: yes).",
)
def main(
    input_path: Optional[str],
    country_code: Optional[str],
    file_encoding: str,
    resume: bool,
) -> None:
    """Import companies from an OpenCorporates CSV into crawl_queue."""
    configure_logging()

    if not input_path:
        console.print("\n[yellow]Notice: OpenCorporates seeding requires a CSV export.[/yellow]")
        console.print("Please download a bulk data export from OpenCorporates and run this script with the `--input` flag:\n")
        console.print("  [bold cyan]python scripts/import_opencorporates.py --input /path/to/opencorporates_data.csv[/bold cyan]\n")
        console.print("[dim]If you do not have OpenCorporates data, you can skip this step. The pipeline will work fine with just Wikidata.[/dim]\n")
        sys.exit(0)

    csv_path = Path(input_path)
    default_country = (
        country_code.upper()
        if country_code
        else COUNTRY_CODE_MAP.get(settings.target_country.lower(), "IN")
    )

    console.print(f"\n[bold cyan]OpenCorporates CSV Importer[/bold cyan]")
    console.print(f"File:    [bold]{csv_path}[/bold]")
    console.print(f"Country: [bold]{default_country}[/bold]\n")

    # Load checkpoint
    checkpoint = load_checkpoint() if resume else {"rows_read": 0, "total_inserted": 0, "total_skipped": 0}
    start_row = checkpoint["rows_read"]
    total_inserted = checkpoint["total_inserted"]
    total_skipped = checkpoint["total_skipped"]
    total_filtered = 0   # bad status / no website / bad URL
    total_rows = 0

    if start_row > 0:
        console.print(f"[yellow]Resuming from row {start_row} "
                      f"(already inserted: {total_inserted})[/yellow]\n")

    # DB connection
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    # Load existing domains
    console.print("[dim]Loading existing domains for deduplication...[/dim]")
    existing_domains: set[str] = get_existing_domains(conn)
    console.print(f"[dim]{len(existing_domains)} existing domains loaded.[/dim]\n")

    # Count total rows for progress bar
    try:
        with open(csv_path, encoding=file_encoding, errors="replace") as f:
            total_rows = sum(1 for _ in f) - 1  # minus header
    except Exception:
        total_rows = 0

    batch: list[dict] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[bold]{task.fields[inserted]}[/bold] inserted"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            "Processing CSV...",
            total=max(total_rows, 1),
            inserted=total_inserted,
        )

        try:
            with open(csv_path, newline="", encoding=file_encoding, errors="replace") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                col_map = detect_columns(list(headers))

                if "website" not in col_map:
                    console.print("[red]ERROR: Cannot find a 'website' column in CSV.[/red]")
                    console.print(f"Available columns: {headers}")
                    sys.exit(1)

                log.info("csv_columns_detected", mapping=col_map)

                row_num = 0
                for row in reader:
                    row_num += 1
                    progress.update(task, advance=1, inserted=total_inserted)

                    # Skip rows up to checkpoint
                    if row_num <= start_row:
                        continue

                    # ── Filters ──
                    # Status filter
                    status_col = col_map.get("status")
                    if status_col:
                        status_val = row.get(status_col, "").lower().strip()
                        if status_val and status_val not in ("active", "live", "registered", ""):
                            total_filtered += 1
                            continue

                    # Website required
                    website_col = col_map["website"]
                    raw_url = row.get(website_col, "").strip()
                    if not raw_url:
                        total_filtered += 1
                        continue

                    # Clean URL
                    clean = clean_url(raw_url)
                    if not clean:
                        total_filtered += 1
                        continue

                    # Dedup
                    domain = extract_domain(clean)
                    if is_duplicate(domain, existing_domains):
                        total_skipped += 1
                        continue

                    # ── Build record ──
                    name_col = col_map.get("name")
                    sic_col = col_map.get("sic_code")
                    addr_col = col_map.get("address")

                    company_name = row.get(name_col, "").strip() if name_col else None
                    raw_sic = row.get(sic_col, "").strip() if sic_col else None
                    address = row.get(addr_col, "").strip() if addr_col else ""

                    # SIC mapping
                    sic_code: Optional[str] = None
                    if raw_sic:
                        sic_code = raw_sic[:10]
                        industries = sic_to_industries(raw_sic)
                        if industries:
                            log.debug("sic_mapped", sic=raw_sic, result=industries)

                    c_code = default_country if country_code else extract_country_code(address, default_country)

                    record = {
                        "company_name": company_name[:500] if company_name else None,
                        "website_url": clean,
                        "source": "opencorporates",
                        "priority": "normal",
                        "sic_code": sic_code,
                        "country_code": c_code,
                    }

                    batch.append(record)
                    existing_domains.add(domain)

                    # Flush batch
                    if len(batch) >= BATCH_SIZE:
                        ins, skip = insert_batch(conn, batch)
                        total_inserted += ins
                        total_skipped += skip
                        batch.clear()

                        checkpoint.update({
                            "rows_read": row_num,
                            "total_inserted": total_inserted,
                            "total_skipped": total_skipped,
                        })
                        save_checkpoint(checkpoint)

                        log.info(
                            "batch_flushed",
                            row=row_num,
                            inserted=total_inserted,
                        )

        except FileNotFoundError:
            console.print(f"[red]File not found: {csv_path}[/red]")
            conn.close()
            sys.exit(1)

    # Flush remaining
    if batch:
        ins, skip = insert_batch(conn, batch)
        total_inserted += ins
        total_skipped += skip

    conn.close()

    # Summary
    table = Table(title="OpenCorporates Import Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("CSV rows read", str(row_num))
    table.add_row("Inserted (new)", str(total_inserted))
    table.add_row("Skipped (duplicate)", str(total_skipped))
    table.add_row("Filtered (no URL / bad status)", str(total_filtered))

    console.print()
    console.print(table)
    console.print()

    if total_inserted > 0:
        console.print(f"[bold green]✓ Done. {total_inserted} companies added.[/bold green]")
        console.print("[dim]Verify: SELECT source, status, count(*) FROM crawl_queue GROUP BY source, status;[/dim]")
    else:
        console.print("[yellow]No new companies inserted.[/yellow]")

    # Clear checkpoint on success
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()


if __name__ == "__main__":
    main()
