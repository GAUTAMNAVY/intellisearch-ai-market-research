"""
Company Intelligence Platform — Companies House UK Importer.

Seeds crawl_queue with UK registered companies from the Companies House
free REST API. Filterable by SIC code; defaults to tech-related SICs.

Pipeline:
    1. Page through /advanced-search/companies (filtered by SIC + active status).
    2. For each result, infer website ({slug}.co.uk → {slug}.com → {slug}.uk)
       and validate via HEAD request.
    3. Insert into crawl_queue with source='companies_house'.

Auth:
    HTTP Basic — API key as username, empty password. Free, register at:
    https://developer.company-information.service.gov.uk/

Set in .env:
    COMPANIES_HOUSE_API_KEY=your_key_here

Run:
    python scripts/import_companies_house.py
    python scripts/import_companies_house.py --limit 500
    python scripts/import_companies_house.py --sic 62012   # custom SIC
    python scripts/import_companies_house.py --no-validate
"""

import sys
import asyncio
import base64
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import psycopg2
import structlog
import logging
from rapidfuzz import fuzz, process
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config.settings import settings

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
CH_BASE = "https://api.company-information.service.gov.uk"
ADVANCED_SEARCH = f"{CH_BASE}/advanced-search/companies"

CHECKPOINT_FILE = Path(__file__).resolve().parent.parent / ".companies_house_checkpoint.json"
DEDUP_THRESHOLD = 90
BATCH_SIZE = 100
PAGE_SIZE = 100               # max per CH page
MAX_START_INDEX = 9900        # CH caps pagination at ~10k results per query
REQUEST_DELAY = 0.6           # CH rate limit: 600 req / 5 min ≈ 2/sec; be safe
HEAD_TIMEOUT = 5.0

DOMAIN_BLOCKLIST = {
    "linkedin.com", "facebook.com", "twitter.com", "x.com",
    "instagram.com", "youtube.com", "wikipedia.org", "wikimedia.org",
    "github.com", "crunchbase.com", "bloomberg.com",
    "gov.uk", "companieshouse.gov.uk",
}

# UK SIC 2007 codes for tech/IT/software. Pass --sic ALL or your own code to override.
# Full list: https://www.gov.uk/government/publications/standard-industrial-classification-of-economic-activities-sic
DEFAULT_TECH_SICS = [
    "62011",   # Ready-made interactive leisure and entertainment software
    "62012",   # Business and domestic software development
    "62020",   # IT consultancy
    "62030",   # Computer facilities management
    "62090",   # Other IT service activities
    "63110",   # Data processing, hosting and related activities
    "63120",   # Web portals
    "58210",   # Publishing of computer games
    "58290",   # Other software publishing
    "26200",   # Computers and peripheral equipment manufacturing
]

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
# URL helpers
# ──────────────────────────────────────────────
def slugify(name: str) -> str:
    if not name:
        return ""
    s = name.lower()
    for suffix in (
        " limited", " ltd.", " ltd", " plc", " llp", " uk", " (uk)",
        " holdings", " group", " company", " co.", " inc.", " inc",
        ",", ".",
    ):
        s = s.replace(suffix, "")
    s = re.sub(r"[^a-z0-9]+", "", s).strip()
    return s


def candidate_urls(name: str) -> list[str]:
    """Return ordered list of plausible UK-company website URLs."""
    slug = slugify(name)
    if not slug or len(slug) < 3:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for host in (f"{slug}.co.uk", f"{slug}.com", f"{slug}.uk", f"{slug}.io"):
        if host not in seen and not any(host.endswith(b) for b in DOMAIN_BLOCKLIST):
            seen.add(host)
            out.append(f"https://www.{host}")
    return out


def extract_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        netloc = re.sub(r"^www\.", "", netloc)
        return netloc.split(":")[0]
    except Exception:
        return ""


def is_duplicate(domain: str, existing_domains: set[str]) -> bool:
    if not domain or not existing_domains:
        return False
    if domain in existing_domains:
        return True
    match = process.extractOne(domain, existing_domains, scorer=fuzz.ratio)
    return bool(match and match[1] >= DEDUP_THRESHOLD)


# ──────────────────────────────────────────────
# Auth
# ──────────────────────────────────────────────
def get_api_key() -> str:
    key = os.getenv("COMPANIES_HOUSE_API_KEY", "").strip()
    if not key:
        console.print(
            "\n[red]COMPANIES_HOUSE_API_KEY is not set in .env[/red]\n"
            "Get a free key at: "
            "https://developer.company-information.service.gov.uk/\n"
        )
        sys.exit(1)
    return key


def auth_header(api_key: str) -> dict[str, str]:
    """CH uses HTTP Basic with API key as username and empty password."""
    token = base64.b64encode(f"{api_key}:".encode()).decode()
    return {"Authorization": f"Basic {token}"}


# ──────────────────────────────────────────────
# HTTP fetcher
# ──────────────────────────────────────────────
class ChServerError(Exception):
    pass


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=5, max=60),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException, ChServerError)),
    reraise=True,
)
async def fetch_page(
    client: httpx.AsyncClient,
    sic: str,
    start_index: int,
) -> dict:
    """Page through Companies House advanced search, filtered by SIC + active."""
    params = {
        "sic_codes": sic,
        "company_status": "active",
        "size": PAGE_SIZE,
        "start_index": start_index,
    }
    resp = await client.get(ADVANCED_SEARCH, params=params, timeout=30.0)

    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", "10"))
        log.warning("ch_rate_limited", retry_after=retry_after)
        await asyncio.sleep(retry_after)
        raise ChServerError("rate limited")

    if resp.status_code in (502, 503, 504):
        raise ChServerError(f"HTTP {resp.status_code}")

    if resp.status_code == 401:
        console.print("[red]401 Unauthorized — check COMPANIES_HOUSE_API_KEY[/red]")
        sys.exit(1)

    resp.raise_for_status()
    return resp.json()


async def validate_url(client: httpx.AsyncClient, url: str) -> bool:
    try:
        r = await client.head(url, timeout=HEAD_TIMEOUT, follow_redirects=True)
        if r.status_code < 400:
            return True
        if r.status_code in (403, 405):
            r = await client.get(url, timeout=HEAD_TIMEOUT, follow_redirects=True)
            return r.status_code < 400
        return False
    except Exception:
        return False


# ──────────────────────────────────────────────
# Result parser
# ──────────────────────────────────────────────
def parse_item(item: dict) -> Optional[dict]:
    """Extract crawl-queue-ready fields from a CH advanced-search item."""
    name = (item.get("company_name") or "").strip()
    if not name:
        return None

    address = item.get("registered_office_address", {}) or {}
    hq_city = (address.get("locality") or "").strip() or None
    country = (address.get("country") or "United Kingdom").strip()

    sic_codes = item.get("sic_codes") or []
    sic = sic_codes[0] if sic_codes else None

    return {
        "name": name[:500],
        "company_number": (item.get("company_number") or "").strip() or None,
        "sic": sic[:10] if sic else None,
        "hq_city": hq_city[:200] if hq_city else None,
        "country_code": "GB",
        "country_raw": country,
    }


# ──────────────────────────────────────────────
# DB helpers (same pattern as other importers)
# ──────────────────────────────────────────────
def get_existing_domains(conn) -> set[str]:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT domain FROM crawl_queue WHERE domain IS NOT NULL")
            return {r[0] for r in cur.fetchall() if r[0]}
    except Exception as e:
        log.warning("get_domains_failed", error=str(e))
        conn.rollback()
        return set()


def get_live_columns(conn, table: str) -> set[str]:
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT attname FROM pg_attribute
                WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped
                """,
                (table,),
            )
            return {r[0] for r in cur.fetchall()}
    except Exception:
        conn.rollback()
        return set()


def build_insert_sql(cols: set[str]) -> str:
    has_hq = "hq_city" in cols
    if has_hq:
        return """
            INSERT INTO crawl_queue
                (company_name, website_url, source, priority,
                 sic_code, country_code, hq_city)
            VALUES
                (%(company_name)s, %(website_url)s, %(source)s, %(priority)s,
                 %(sic_code)s, %(country_code)s, %(hq_city)s)
            ON CONFLICT (website_url) DO UPDATE SET
                hq_city  = COALESCE(EXCLUDED.hq_city,  crawl_queue.hq_city),
                sic_code = COALESCE(EXCLUDED.sic_code, crawl_queue.sic_code)
        """
    return """
        INSERT INTO crawl_queue
            (company_name, website_url, source, priority, sic_code, country_code)
        VALUES
            (%(company_name)s, %(website_url)s, %(source)s, %(priority)s,
             %(sic_code)s, %(country_code)s)
        ON CONFLICT (website_url) DO NOTHING
    """


def insert_batch(conn, batch: list[dict], sql: str) -> tuple[int, int]:
    inserted = 0
    skipped = 0
    try:
        with conn.cursor() as cur:
            for rec in batch:
                try:
                    cur.execute(sql, rec)
                    if cur.rowcount > 0:
                        inserted += 1
                    else:
                        skipped += 1
                except Exception as e:
                    log.warning("insert_failed", url=rec.get("website_url"), error=str(e))
                    conn.rollback()
                    skipped += 1
        conn.commit()
    except Exception as e:
        log.error("batch_failed", error=str(e))
        conn.rollback()
    return inserted, skipped


# ──────────────────────────────────────────────
# Checkpoint
# ──────────────────────────────────────────────
def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        try:
            return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"sic_idx": 0, "start_index": 0, "total_inserted": 0,
            "total_skipped": 0, "total_no_url": 0}


def save_checkpoint(data: dict) -> None:
    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    CHECKPOINT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
async def run(
    limit: Optional[int],
    sic_arg: Optional[str],
    validate: bool,
    resume: bool,
) -> None:
    configure_logging()

    api_key = get_api_key()

    # Resolve SIC list
    if sic_arg and sic_arg.upper() != "ALL":
        sic_list = [s.strip() for s in sic_arg.split(",") if s.strip()]
        label = f"custom ({len(sic_list)})"
    else:
        sic_list = DEFAULT_TECH_SICS
        label = f"default tech SICs ({len(sic_list)})"

    console.print("\n[bold cyan]Companies House UK Importer[/bold cyan]")
    console.print(f"SIC filter: [bold]{label}[/bold]")
    console.print(f"URL validation: [bold]{'ON' if validate else 'OFF'}[/bold]\n")

    # Checkpoint
    checkpoint = load_checkpoint() if resume else {
        "sic_idx": 0, "start_index": 0, "total_inserted": 0,
        "total_skipped": 0, "total_no_url": 0
    }
    sic_idx = checkpoint["sic_idx"]
    start_index = checkpoint["start_index"]
    total_inserted = checkpoint["total_inserted"]
    total_skipped = checkpoint["total_skipped"]
    total_no_url = checkpoint["total_no_url"]

    if sic_idx > 0 or start_index > 0:
        console.print(f"[yellow]Resuming at SIC index {sic_idx}, page offset {start_index} "
                      f"(inserted: {total_inserted})[/yellow]\n")

    # DB
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    cols = get_live_columns(conn, "crawl_queue")
    insert_sql = build_insert_sql(cols)
    existing_domains = get_existing_domains(conn)
    console.print(f"[dim]{len(existing_domains)} existing domains loaded.[/dim]\n")

    headers = {**auth_header(api_key), "Accept": "application/json",
               "User-Agent": "CompanyIntelligenceBot/1.0"}
    batch: list[dict] = []

    async with httpx.AsyncClient(headers=headers) as client:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[bold]{task.fields[inserted]}[/bold] inserted"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "Fetching Companies House...",
                total=None,
                inserted=total_inserted,
            )

            should_stop = False

            for s_idx in range(sic_idx, len(sic_list)):
                if should_stop:
                    break

                current_sic = sic_list[s_idx]
                console.print(f"[bold]SIC {current_sic}[/bold] — paging...")

                offset = start_index if s_idx == sic_idx else 0

                while offset <= MAX_START_INDEX:
                    if limit and total_inserted >= limit:
                        log.info("limit_reached", limit=limit)
                        should_stop = True
                        break

                    try:
                        page = await fetch_page(client, current_sic, offset)
                    except Exception as e:
                        log.error("page_fetch_failed", sic=current_sic, offset=offset, error=str(e))
                        console.print(f"[red]Failed at SIC {current_sic} offset {offset}: {e}[/red]")
                        break

                    items = page.get("items") or []
                    if not items:
                        log.info("sic_exhausted", sic=current_sic, offset=offset)
                        break

                    for item in items:
                        parsed = parse_item(item)
                        if not parsed:
                            continue

                        # URL inference
                        url: Optional[str] = None
                        is_dup = False
                        for candidate in candidate_urls(parsed["name"]):
                            domain = extract_domain(candidate)
                            if is_duplicate(domain, existing_domains):
                                is_dup = True
                                break
                            if validate:
                                if await validate_url(client, candidate):
                                    url = candidate
                                    break
                            else:
                                url = candidate
                                break

                        if is_dup:
                            total_skipped += 1
                            continue
                        if not url:
                            total_no_url += 1
                            continue

                        domain = extract_domain(url)
                        batch.append({
                            "company_name": parsed["name"],
                            "website_url": url.rstrip("/"),
                            "source": "companies_house",
                            "priority": "normal",
                            "sic_code": parsed["sic"],
                            "country_code": "GB",
                            "hq_city": parsed["hq_city"],
                        })
                        existing_domains.add(domain)

                        if len(batch) >= BATCH_SIZE:
                            ins, skip = insert_batch(conn, batch, insert_sql)
                            total_inserted += ins
                            total_skipped += skip
                            batch.clear()
                            progress.update(task, inserted=total_inserted)

                    offset += PAGE_SIZE

                    checkpoint.update({
                        "sic_idx": s_idx,
                        "start_index": offset,
                        "total_inserted": total_inserted,
                        "total_skipped": total_skipped,
                        "total_no_url": total_no_url,
                    })
                    save_checkpoint(checkpoint)

                    progress.update(task, inserted=total_inserted)
                    await asyncio.sleep(REQUEST_DELAY)

                # Reset paging when moving to next SIC
                start_index = 0

        # Flush remaining
        if batch:
            ins, skip = insert_batch(conn, batch, insert_sql)
            total_inserted += ins
            total_skipped += skip

    conn.close()

    table = Table(title="Companies House Import Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Inserted (new)", str(total_inserted))
    table.add_row("Skipped (duplicate)", str(total_skipped))
    table.add_row("No URL inferred", str(total_no_url))

    console.print()
    console.print(table)
    console.print()

    if total_inserted > 0:
        console.print(f"[bold green]✓ {total_inserted} new UK companies added to crawl_queue.[/bold green]")
    else:
        console.print("[yellow]No new companies inserted. Try lowering the SIC filter or check the API key.[/yellow]")

    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Import UK companies from Companies House")
    parser.add_argument("--limit", type=int, default=None, help="Max companies to insert")
    parser.add_argument("--sic", type=str, default=None,
                        help="SIC code(s), comma-separated, or 'ALL'. Default: tech SICs.")
    parser.add_argument("--no-validate", action="store_true",
                        help="Skip HEAD URL validation (faster, more false positives).")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore checkpoint and start fresh.")
    args = parser.parse_args()

    asyncio.run(run(
        limit=args.limit,
        sic_arg=args.sic,
        validate=not args.no_validate,
        resume=not args.no_resume,
    ))
