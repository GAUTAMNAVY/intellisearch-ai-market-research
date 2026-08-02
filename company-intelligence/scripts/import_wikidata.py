"""
Company Intelligence Platform — Wikidata Company Importer.

Seeds crawl_queue with company URLs sourced from the Wikidata
SPARQL endpoint. Targets companies in the configured country/vertical
that have an official website listed on Wikidata.

Run:
    python scripts/import_wikidata.py
    python scripts/import_wikidata.py --limit 500
    python scripts/import_wikidata.py --country "United States" --limit 500
"""

import sys
import asyncio
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import psycopg2
import psycopg2.extras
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
SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
CHECKPOINT_DIR  = Path(__file__).resolve().parent.parent   # project root
DEDUP_THRESHOLD = 90           # rapidfuzz similarity threshold
PAGE_SIZE = 500                 # results per SPARQL page
MAX_PAGES = 30                  # safety cap: max 15,000 results
REQUEST_DELAY = 1.5             # seconds between SPARQL pages (be polite)


def get_checkpoint_path(country_slug: str) -> Path:
    """
    Return a per-country checkpoint file path.

    Separate checkpoint files prevent a resumed India run from corrupting
    a new US run (they would otherwise share the same offset).

    Example: .wikidata_checkpoint_us.json, .wikidata_checkpoint_in.json
    """
    safe_slug = re.sub(r"[^a-z0-9]", "_", country_slug.lower())
    return CHECKPOINT_DIR / f".wikidata_checkpoint_{safe_slug}.json"

DOMAIN_BLOCKLIST = {
    "linkedin.com", "facebook.com", "twitter.com", "x.com",
    "instagram.com", "youtube.com", "wikipedia.org", "wikimedia.org",
    "github.com", "crunchbase.com", "bloomberg.com",
}

UTM_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign",
    "utm_term", "utm_content", "fbclid", "gclid", "ref",
}

# Wikidata QIDs for countries
COUNTRY_QIDS: dict[str, str] = {
    "india": "Q668",
    "united states": "Q30",
    "usa": "Q30",
    "uk": "Q145",
    "united kingdom": "Q145",
    "germany": "Q183",
    "france": "Q142",
    "canada": "Q16",
    "australia": "Q408",
    "singapore": "Q334",
    "uae": "Q878",
    "united arab emirates": "Q878",
    "china": "Q148",
    "japan": "Q17",
    "brazil": "Q155",
}

# Expected ccTLD suffixes per country ISO code.
# URLs whose TLD doesn't match are KEPT but flagged in logs —
# they are NOT dropped, because many legitimate companies use .com globally.
# Use this to audit/filter the DB after import if needed.
COUNTRY_TLD_HINTS: dict[str, tuple[str, ...]] = {
    "IN": (".in", ".co.in", ".net.in", ".org.in", ".gov.in"),
    "US": (".com", ".us", ".org", ".net", ".gov", ".edu", ".io"),
    "GB": (".co.uk", ".org.uk", ".gov.uk", ".uk"),
    "DE": (".de",),
    "FR": (".fr",),
    "CA": (".ca",),
    "AU": (".au", ".com.au", ".net.au", ".org.au"),
    "SG": (".sg", ".com.sg"),
}

# Strategy: we do NOT filter by company type.
# Querying only specific QIDs limits yield to ~2000 companies per country.
# Instead we fetch ANY entity in the target country that has an official website
# and let the extraction pipeline classify them automatically.
# This yields 5x-10x more companies.

console = Console()
log = structlog.get_logger()


# ──────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────
def configure_logging() -> None:
    """Configure structlog for console or JSON output."""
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
# URL utilities
# ──────────────────────────────────────────────
def clean_url(raw_url: str) -> Optional[str]:
    """
    Normalise and clean a company URL.

    - Converts http → https
    - Removes UTM / tracking parameters
    - Removes trailing slashes
    - Returns None if URL is invalid or on blocklist
    """
    try:
        url = raw_url.strip()
        if not url:
            return None

        # Ensure scheme
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        parsed = urlparse(url)

        # Must have a valid netloc
        if not parsed.netloc:
            return None

        # Blocklist check
        domain = extract_domain(url)
        if domain in DOMAIN_BLOCKLIST:
            return None

        # File extension check
        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in (".pdf", ".doc", ".docx", ".zip", ".xls")):
            return None

        # Force https
        scheme = "https"

        # Remove UTM / tracking params
        original_qs = parse_qs(parsed.query, keep_blank_values=False)
        filtered_qs = {k: v for k, v in original_qs.items() if k.lower() not in UTM_PARAMS}
        new_query = urlencode(filtered_qs, doseq=True)

        # Strip path to homepage (keep only root)
        clean = urlunparse((scheme, parsed.netloc.lower(), "/", "", new_query, ""))

        # Remove trailing slash
        return clean.rstrip("/")

    except Exception:
        return None


def extract_domain(url: str) -> str:
    """Extract bare domain (without www.) for deduplication."""
    try:
        netloc = urlparse(url).netloc.lower()
        netloc = re.sub(r"^www\.", "", netloc)
        return netloc.split(":")[0]  # strip port
    except Exception:
        return ""


# ──────────────────────────────────────────────
# SPARQL query builder
# ──────────────────────────────────────────────
def build_sparql_query(country_qid: str, limit: int, offset: int) -> str:
    """
    Build a paginated SPARQL query for all entities in a given country
    that have an official website listed on Wikidata.

    No company-type QID filter — any entity with a website is included.
    The extraction pipeline will classify them automatically.

    Extra fields fetched:
      - P4264 → LinkedIn company page URL
      - P159  → headquarters location (city/region label)
    """
    return f"""
SELECT DISTINCT
  ?company ?companyLabel ?website
  ?linkedinUrl ?hqLabel
WHERE {{
  ?company wdt:P17 wd:{country_qid} ;
           wdt:P856 ?website .
  OPTIONAL {{ ?company wdt:P4264 ?linkedinUrl . }}
  OPTIONAL {{
    ?company wdt:P159 ?hq .
    ?hq rdfs:label ?hqLabel .
    FILTER(LANG(?hqLabel) = "en")
  }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
}}
LIMIT {limit}
OFFSET {offset}
""".strip()


class SparqlServerError(Exception):
    """Raised for retryable 5xx errors from the SPARQL endpoint."""


# ──────────────────────────────────────────────
# HTTP + retry
# ──────────────────────────────────────────────
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=3, min=20, max=120),
    retry=retry_if_exception_type((
        httpx.HTTPError, httpx.TimeoutException, SparqlServerError,
    )),
    reraise=True,
)
async def fetch_sparql_page(
    client: httpx.AsyncClient,
    query: str,
) -> list[dict]:
    """
    Fetch one page of SPARQL results from Wikidata.

    Returns a list of raw binding dicts.
    Retries up to 5 times on network errors, timeouts, and 5xx responses
    (including 504 Gateway Timeout from Wikidata).
    """
    headers = {
        "Accept": "application/sparql-results+json",
        "User-Agent": (
            "Mozilla/5.0 (compatible; CompanyIntelligenceBot/1.0; "
            "+https://github.com/your-org/company-intelligence)"
        ),
    }
    # Use POST instead of GET — avoids URL-length limits on large queries
    form_data = {"query": query, "format": "json"}

    try:
        response = await client.post(
            SPARQL_ENDPOINT,
            data=form_data,
            headers=headers,
            # Increased read timeout: Wikidata can be slow for large result pages
            timeout=httpx.Timeout(connect=20.0, read=180.0, write=20.0, pool=20.0),
        )
    except httpx.ConnectError as e:
        raise httpx.ConnectError(
            f"Cannot reach Wikidata SPARQL endpoint ({SPARQL_ENDPOINT}). "
            f"Check your network/firewall/VPN. Original: {e}"
        ) from e
    except httpx.TimeoutException as e:
        raise httpx.TimeoutException(
            f"Request timed out (Wikidata may be slow or query too large). "
            f"Original: {e}"
        ) from e

    if response.status_code == 429:
        retry_after = int(response.headers.get("Retry-After", "60"))
        log.warning("rate_limited", retry_after=retry_after)
        console.print(f"[yellow]Rate limited by Wikidata. Waiting {retry_after}s...[/yellow]")
        await asyncio.sleep(retry_after)
        raise httpx.HTTPStatusError(
            "429 Too Many Requests",
            request=response.request,
            response=response,
        )

    # Treat 503/504 as retryable server-side errors (Wikidata gateway timeouts)
    if response.status_code in (503, 504):
        body_preview = response.text[:300]
        log.error("sparql_http_error", status=response.status_code, body=body_preview)
        console.print(
            f"[yellow]HTTP {response.status_code} from Wikidata (will retry).[/yellow]\n"
            f"[dim]Response: {body_preview}[/dim]"
        )
        raise SparqlServerError(f"HTTP {response.status_code} from Wikidata")

    if response.status_code != 200:
        body_preview = response.text[:300]
        log.error("sparql_http_error", status=response.status_code, body=body_preview)
        console.print(
            f"[red]HTTP {response.status_code} from Wikidata.[/red]\n"
            f"[dim]Response: {body_preview}[/dim]"
        )
        response.raise_for_status()

    try:
        result = response.json()
    except Exception as e:
        raise ValueError(
            f"Could not parse JSON response. Status={response.status_code}. "
            f"Body preview: {response.text[:200]}"
        ) from e

    return result.get("results", {}).get("bindings", [])


# ──────────────────────────────────────────────
# Database helpers
# ──────────────────────────────────────────────
def get_live_columns(conn: psycopg2.extensions.connection, table: str) -> set[str]:
    """
    Return the set of column names that actually exist in `table` right now.
    Queries pg_attribute directly (more reliable than information_schema).
    """
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT attname
                FROM   pg_attribute
                WHERE  attrelid = %s::regclass
                  AND  attnum   > 0
                  AND  NOT attisdropped
                """,
                (table,),
            )
            return {r[0] for r in cur.fetchall()}
    except Exception as e:
        log.warning("get_live_columns_failed", table=table, error=str(e))
        conn.rollback()
        return set()


def ensure_crawl_queue_columns(conn: psycopg2.extensions.connection) -> set[str]:
    """
    Auto-migrate: add linkedin_url / hq_city to crawl_queue if missing.

    Uses ALTER TABLE … ADD COLUMN IF NOT EXISTS (idempotent).
    Returns the set of columns that exist AFTER migration.
    """
    optional_columns = [
        ("linkedin_url", "VARCHAR(500)"),
        ("hq_city",      "VARCHAR(200)"),
    ]
    existing = get_live_columns(conn, "crawl_queue")

    for col_name, col_type in optional_columns:
        if col_name not in existing:
            ddl = f"ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS {col_name} {col_type}"
            try:
                with conn.cursor() as cur:
                    cur.execute(ddl)
                conn.commit()
                log.info("column_added", column=col_name)
                console.print(f"[green]✓ Added missing column: {col_name}[/green]")
                existing.add(col_name)
            except Exception as e:
                log.warning("column_add_failed", column=col_name, error=str(e))
                conn.rollback()

    return existing


def get_existing_domains(conn: psycopg2.extensions.connection) -> set[str]:
    """Load all existing domains from crawl_queue for dedup."""
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT domain FROM crawl_queue WHERE domain IS NOT NULL")
            rows = cur.fetchall()
            return {r[0] for r in rows if r[0]}
    except Exception as e:
        log.warning("get_existing_domains_failed", error=str(e))
        conn.rollback()
        return set()


def is_duplicate(domain: str, existing_domains: set[str]) -> bool:
    """Check if domain is a near-duplicate of any existing domain."""
    if not domain or not existing_domains:
        return False
    if domain in existing_domains:
        return True
    # Fuzzy match
    match = process.extractOne(domain, existing_domains, scorer=fuzz.ratio)
    if match and match[1] >= DEDUP_THRESHOLD:
        return True
    return False


def build_insert_sql(existing_columns: set[str]) -> str:
    """
    Build the INSERT SQL based on which optional columns exist in the live table.
    Falls back gracefully if linkedin_url / hq_city are absent.
    """
    has_linkedin = "linkedin_url" in existing_columns
    has_hq_city  = "hq_city"      in existing_columns

    if has_linkedin and has_hq_city:
        return """
            INSERT INTO crawl_queue
                (company_name, website_url, source, priority, country_code,
                 linkedin_url, hq_city)
            VALUES
                (%(company_name)s, %(website_url)s, %(source)s, %(priority)s,
                 %(country_code)s, %(linkedin_url)s, %(hq_city)s)
            ON CONFLICT (website_url) DO UPDATE SET
                linkedin_url = COALESCE(EXCLUDED.linkedin_url, crawl_queue.linkedin_url),
                hq_city      = COALESCE(EXCLUDED.hq_city,      crawl_queue.hq_city)
        """
    elif has_linkedin:
        return """
            INSERT INTO crawl_queue
                (company_name, website_url, source, priority, country_code,
                 linkedin_url)
            VALUES
                (%(company_name)s, %(website_url)s, %(source)s, %(priority)s,
                 %(country_code)s, %(linkedin_url)s)
            ON CONFLICT (website_url) DO UPDATE SET
                linkedin_url = COALESCE(EXCLUDED.linkedin_url, crawl_queue.linkedin_url)
        """
    elif has_hq_city:
        return """
            INSERT INTO crawl_queue
                (company_name, website_url, source, priority, country_code,
                 hq_city)
            VALUES
                (%(company_name)s, %(website_url)s, %(source)s, %(priority)s,
                 %(country_code)s, %(hq_city)s)
            ON CONFLICT (website_url) DO UPDATE SET
                hq_city = COALESCE(EXCLUDED.hq_city, crawl_queue.hq_city)
        """
    else:
        return """
            INSERT INTO crawl_queue
                (company_name, website_url, source, priority, country_code)
            VALUES
                (%(company_name)s, %(website_url)s, %(source)s, %(priority)s,
                 %(country_code)s)
            ON CONFLICT (website_url) DO NOTHING
        """


def insert_companies_batch(
    conn: psycopg2.extensions.connection,
    companies: list[dict],
    insert_sql: str,
) -> tuple[int, int]:
    """
    Insert a batch of company records into crawl_queue.

    `insert_sql` is pre-built by build_insert_sql() to match the live schema.
    Returns (inserted_count, skipped_count).
    """
    inserted = 0
    skipped = 0

    try:
        with conn.cursor() as cur:
            for company in companies:
                try:
                    cur.execute(insert_sql, company)
                    if cur.rowcount > 0:
                        inserted += 1
                    else:
                        skipped += 1
                except Exception as e:
                    log.warning("insert_row_failed", url=company.get("website_url"), error=str(e))
                    conn.rollback()
                    skipped += 1
                    continue
        conn.commit()
    except Exception as e:
        log.error("batch_insert_failed", error=str(e))
        conn.rollback()

    return inserted, skipped


# ──────────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────────
def load_checkpoint(path: Path) -> dict:
    """Load progress checkpoint from disk (per-country path)."""
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_offset": 0, "total_inserted": 0, "total_skipped": 0}


def save_checkpoint(data: dict, path: Path) -> None:
    """Save progress checkpoint to disk (per-country path)."""
    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Result parser
# ──────────────────────────────────────────────
def parse_binding(binding: dict, country_code: str) -> Optional[dict]:
    """
    Parse a SPARQL result binding into a crawl_queue record dict.

    The DOMAIN_BLOCKLIST applies ONLY to the official website URL —
    we cannot meaningfully crawl LinkedIn/Facebook pages.
    LinkedIn profile URLs are stored separately in linkedin_url and
    are intentionally kept (not blocked).

    TLD mismatch: URLs whose TLD doesn't match the expected ccTLD for
    the target country are logged as warnings but still inserted.
    Wikidata P17 is HQ country, not market — many global companies use .com.

    Returns None if the official website URL is invalid or on the blocklist.
    """
    raw_url = binding.get("website", {}).get("value", "")
    company_name = binding.get("companyLabel", {}).get("value", "")

    # --- Official website: apply full blocklist + cleaning ---
    clean = clean_url(raw_url)
    if not clean:
        return None
    if "wikidata.org" in clean or "wikimedia.org" in clean:
        return None

    # --- TLD mismatch check (warn only, do NOT drop) ---
    expected_tlds = COUNTRY_TLD_HINTS.get(country_code.upper(), ())
    if expected_tlds:
        domain_lower = clean.lower()
        tld_ok = any(domain_lower.split("/")[2].endswith(t) for t in expected_tlds)
        if not tld_ok:
            log.debug(
                "tld_mismatch",
                url=clean,
                country=country_code,
                expected_tlds=expected_tlds,
            )

    # --- LinkedIn company page (P4264) — allowed as a separate field ---
    raw_linkedin = binding.get("linkedinUrl", {}).get("value", "").strip()
    linkedin_url: Optional[str] = None
    if raw_linkedin:
        # Normalise: ensure it starts with https://
        if not raw_linkedin.startswith(("http://", "https://")):
            raw_linkedin = "https://" + raw_linkedin
        # Only keep actual LinkedIn URLs
        if "linkedin.com" in raw_linkedin:
            linkedin_url = raw_linkedin[:500]

    # --- HQ city (P159 → label) ---
    hq_city: Optional[str] = binding.get("hqLabel", {}).get("value", "").strip() or None

    return {
        "company_name": company_name[:500] if company_name else None,
        "website_url": clean,
        "source": "wikidata",
        "priority": "high",
        "country_code": country_code.upper()[:5],
        "linkedin_url": linkedin_url,
        "hq_city": hq_city[:200] if hq_city else None,
    }


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
async def run(limit: Optional[int] = None, country_arg: Optional[str] = None) -> None:
    """Main import loop — fetches pages from Wikidata and inserts into DB."""
    configure_logging()

    # Resolve country QID from settings or arg
    target_country = country_arg if country_arg else settings.target_country
    country_lower = target_country.lower().strip()
    country_qid = COUNTRY_QIDS.get(country_lower)
    if not country_qid:
        console.print(
            f"[red]Country '{target_country}' not in COUNTRY_QIDS map.[/red]\n"
            f"Add it to scripts/import_wikidata.py → COUNTRY_QIDS."
        )
        sys.exit(1)

    ISO_MAP = {
        "united states": "US", "usa": "US", "uk": "GB", "united kingdom": "GB",
        "india": "IN", "germany": "DE", "france": "FR", "canada": "CA",
        "australia": "AU", "singapore": "SG"
    }
    country_code = ISO_MAP.get(country_lower, country_lower[:2].upper())

    # Per-country checkpoint file — prevents offset bleed between country runs
    checkpoint_file = get_checkpoint_path(country_lower)

    console.print(f"\n[bold cyan]Wikidata Importer[/bold cyan]")
    console.print(f"Country: [bold]{target_country}[/bold] (QID: {country_qid})\n")

    # Load checkpoint (per-country, so India and US runs never share offsets)
    checkpoint = load_checkpoint(checkpoint_file)
    start_offset = checkpoint["last_offset"]
    total_inserted = checkpoint["total_inserted"]
    total_skipped = checkpoint["total_skipped"]
    total_filtered = 0

    if start_offset > 0:
        console.print(f"[yellow]Resuming from offset {start_offset} "
                      f"(already inserted: {total_inserted})[/yellow]\n")

    # Connect to DB
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    # Auto-migrate: ensure linkedin_url / hq_city columns exist
    console.print("[dim]Checking crawl_queue schema...[/dim]")
    existing_columns = ensure_crawl_queue_columns(conn)
    insert_sql = build_insert_sql(existing_columns)
    has_linkedin = "linkedin_url" in existing_columns
    has_hq_city  = "hq_city"      in existing_columns
    console.print(
        f"[dim]Schema: linkedin_url={'YES' if has_linkedin else 'NO (skipped)'}, "
        f"hq_city={'YES' if has_hq_city else 'NO (skipped)'}[/dim]"
    )

    # Load existing domains for deduplication
    console.print("[dim]Loading existing domains for deduplication...[/dim]")
    existing_domains: set[str] = get_existing_domains(conn)
    console.print(f"[dim]{len(existing_domains)} existing domains loaded.[/dim]\n")

    async with httpx.AsyncClient() as client:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[bold]{task.fields[inserted]}[/bold] inserted"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "Fetching Wikidata...",
                total=MAX_PAGES,
                inserted=total_inserted,
            )

            offset = start_offset
            page_num = offset // PAGE_SIZE

            while page_num < MAX_PAGES:
                if limit and total_inserted >= limit:
                    log.info("limit_reached", limit=limit)
                    break

                query = build_sparql_query(country_qid, PAGE_SIZE, offset)

                try:
                    t0 = time.monotonic()
                    bindings = await fetch_sparql_page(client, query)
                    elapsed_ms = int((time.monotonic() - t0) * 1000)

                    log.info(
                        "sparql_page_fetched",
                        offset=offset,
                        count=len(bindings),
                        elapsed_ms=elapsed_ms,
                    )
                except Exception as e:
                    log.error("sparql_page_failed", offset=offset, error=str(e))
                    console.print(f"[red]SPARQL failed at offset {offset}: {e}[/red]")
                    break

                if not bindings:
                    log.info("sparql_exhausted", offset=offset)
                    break

                # Parse + filter
                batch: list[dict] = []
                for b in bindings:
                    record = parse_binding(b, country_code)
                    if not record:
                        total_filtered += 1
                        continue

                    domain = extract_domain(record["website_url"])
                    if is_duplicate(domain, existing_domains):
                        total_skipped += 1
                        continue

                    batch.append(record)
                    existing_domains.add(domain)  # prevent intra-batch duplicates

                # Insert batch
                if batch:
                    ins, skip = insert_companies_batch(conn, batch, insert_sql)
                    total_inserted += ins
                    total_skipped += skip
                    log.info("batch_inserted", page=page_num, inserted=ins, skipped=skip)

                offset += PAGE_SIZE
                page_num += 1

                # Save checkpoint
                checkpoint.update({
                    "last_offset": offset,
                    "total_inserted": total_inserted,
                    "total_skipped": total_skipped,
                })
                save_checkpoint(checkpoint, checkpoint_file)

                progress.update(task, advance=1, inserted=total_inserted)

                # Polite delay between requests
                await asyncio.sleep(REQUEST_DELAY)

    conn.close()

    # Summary table
    table = Table(title="Wikidata Import Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Pages fetched", str(page_num))
    table.add_row("Rows inserted (new)", str(total_inserted))
    table.add_row("Rows skipped (duplicate/conflict)", str(total_skipped))
    table.add_row("Rows filtered (bad URL/blocklist)", str(total_filtered))
    table.add_row("Total processed", str(total_inserted + total_skipped + total_filtered))

    console.print()
    console.print(table)
    console.print()

    if total_inserted > 0:
        console.print(f"[bold green]✓ Done. {total_inserted} new companies added to crawl_queue.[/bold green]")
        console.print(f"[dim]Verify: SELECT source, count(*) FROM crawl_queue GROUP BY source;[/dim]")
    else:
        console.print("[yellow]No new companies inserted. All may already exist or check SPARQL query.[/yellow]")

    # Reset checkpoint on clean completion
    if checkpoint_file.exists():
        checkpoint_file.unlink()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Import companies from Wikidata SPARQL")
    parser.add_argument("--limit", type=int, default=None, help="Max companies to insert")
    parser.add_argument("--country", type=str, default=None, help="Target country (e.g., 'United States', 'UK')")
    args = parser.parse_args()

    asyncio.run(run(limit=args.limit, country_arg=args.country))
