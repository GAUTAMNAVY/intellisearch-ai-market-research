
import sys
import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
import urllib.robotparser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import psycopg2
import psycopg2.extras
import structlog
import click
from playwright.async_api import async_playwright, Browser, Playwright
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception_type, before_sleep_log,
)
from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, MofNCompleteColumn,
)
from rich.table import Table

from config.settings import settings
from extraction.content_extractor import ContentExtractor, ExtractedContent

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
CHECKPOINT_FILE = Path(__file__).resolve().parent.parent / ".crawler_checkpoint.json"

HTTPX_TIMEOUT = httpx.Timeout(
    connect=8.0,    # DNS + TCP handshake; anything beyond 8s is a dead host
    read=12.0,      # first-byte timeout; slow servers that connect but stall
    write=8.0,
    pool=5.0,
)
URL_HARD_TIMEOUT   = 30.0   # wall-clock cap per URL (httpx + optional Playwright)
PLAYWRIGHT_TIMEOUT = 25_000  # ms — Playwright page.goto timeout

MIN_WORD_COUNT       = 200   # minimum words to consider a page successfully crawled
ROBOTS_TIMEOUT       = 5.0
WRITE_BATCH          = 50    # flush results to DB every N URLs
DOMAIN_FAILURE_CAP   = 5    # skip a domain after this many consecutive ConnectErrors
DOMAIN_MAX_SLOTS     = 2    # max simultaneous requests per domain
PLAYWRIGHT_SLOTS     = 3    # max simultaneous Playwright browser tabs
MIN_DOMAIN_DELAY     = 2.0  # minimum seconds between requests to the same domain

console = Console()
log = structlog.get_logger()
extractor = ContentExtractor()


# ──────────────────────────────────────────────
# Custom exceptions
# ──────────────────────────────────────────────
class RateLimitedError(Exception):
    """Raised on HTTP 429 so Tenacity can retry with backoff."""


class PlaywrightNotReadyError(RuntimeError):
    """Raised at startup if Playwright / Chromium is not installed."""


# ──────────────────────────────────────────────
# Module-level concurrency state
# ──────────────────────────────────────────────
_robots_cache:        dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
_domain_failure_count: dict[str, int]            = {}
_last_request_time:    dict[str, float]           = {}
_domain_locks:         dict[str, asyncio.Lock]    = {}
_domain_slots:         dict[str, asyncio.Semaphore] = {}
_robots_sem:           Optional[asyncio.Semaphore] = None   # set in _run()


def _get_domain_lock(domain: str) -> asyncio.Lock:
    if domain not in _domain_locks:
        _domain_locks[domain] = asyncio.Lock()
    return _domain_locks[domain]


def _get_domain_slot(domain: str) -> asyncio.Semaphore:
    if domain not in _domain_slots:
        _domain_slots[domain] = asyncio.Semaphore(DOMAIN_MAX_SLOTS)
    return _domain_slots[domain]


# ──────────────────────────────────────────────
# Startup check — fail loudly, not mid-run
# ──────────────────────────────────────────────
def verify_playwright() -> None:
    """
    Confirm that Playwright and the Chromium browser binary are present.
    Exits with a clear message if either is missing — better than a
    cryptic mid-run crash.
    """
    try:
        import playwright  # noqa: F401
    except ImportError:
        raise PlaywrightNotReadyError(
            "Playwright package not installed.\n"
            "Run: pip install playwright && playwright install chromium"
        )
    # Check the chromium executable is present by attempting a synchronous
    # registry lookup rather than launching a full browser process.
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as pw:
            exe = pw.chromium.executable_path
            if not Path(exe).exists():
                raise PlaywrightNotReadyError(
                    f"Chromium binary not found at: {exe}\n"
                    "Run: playwright install chromium"
                )
    except PlaywrightNotReadyError:
        raise
    except Exception as e:
        raise PlaywrightNotReadyError(
            f"Playwright check failed: {e}\n"
            "Run: playwright install chromium"
        )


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
# DB bootstrap
# ──────────────────────────────────────────────
def ensure_db_constraints(conn: psycopg2.extensions.connection) -> None:
    """
    Ensure the UNIQUE constraint on raw_crawls.crawl_queue_id exists.
    Without it, ON CONFLICT (crawl_queue_id) raises a runtime error and
    every save_raw_crawl call fails silently.
    """
    try:
        with conn.cursor() as cur:
            cur.execute("""
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'raw_crawls_crawl_queue_id_unique'
                    ) THEN
                        ALTER TABLE raw_crawls
                        ADD CONSTRAINT raw_crawls_crawl_queue_id_unique
                        UNIQUE (crawl_queue_id);
                    END IF;
                END
                $$;
            """)
        conn.commit()
        log.info("db_constraint_verified", constraint="raw_crawls_crawl_queue_id_unique")
    except Exception as e:
        log.error("ensure_db_constraints_failed", error=str(e))
        conn.rollback()
        raise


def reset_stale_rows(conn: psycopg2.extensions.connection) -> tuple[int, int]:
    """
    Recover rows left in bad states by a previous crash:
      - 'crawling'  → reset to 'pending'  (process died mid-batch)
      - retryable failures → reset to 'pending'
      - permanent 404/410 → mark 'failed_permanent', never retry
    """
    crawling_reset = requeued = 0
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE crawl_queue SET status = 'pending', error_message = NULL
                WHERE status = 'crawling'
            """)
            crawling_reset = cur.rowcount

            cur.execute("""
                UPDATE crawl_queue SET status = 'pending', retry_count = 0
                WHERE status IN ('failed', 'skipped', 'js_required')
                  AND (error_message IS NULL OR (
                        error_message NOT LIKE 'http_404%'
                    AND error_message NOT LIKE 'http_410%'
                    AND error_message NOT LIKE '%permanent%'
                    AND error_message != 'domain_consistently_unreachable'
                  ))
            """)
            requeued = cur.rowcount

            cur.execute("""
                UPDATE crawl_queue SET status = 'failed_permanent'
                WHERE status IN ('failed', 'skipped')
                  AND (error_message LIKE 'http_404%' OR error_message LIKE 'http_410%')
                  AND status != 'failed_permanent'
            """)
        conn.commit()
    except Exception as e:
        log.warning("reset_stale_rows_failed", error=str(e))
        conn.rollback()
    return crawling_reset, requeued


# ──────────────────────────────────────────────
# Robots.txt
# ──────────────────────────────────────────────
async def is_allowed_by_robots(url: str, client: httpx.AsyncClient) -> bool:
    """Check robots.txt. Returns True (allow) on any fetch error — fail open."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

    if robots_url not in _robots_cache:
        # Gate fetches: without this all 100 concurrent coroutines simultaneously
        # blast robots.txt files and exhaust the httpx connection pool.
        async with _robots_sem:  # type: ignore[union-attr]
            if robots_url not in _robots_cache:
                try:
                    response = await client.get(robots_url, timeout=ROBOTS_TIMEOUT)
                    if response.status_code == 200:
                        rp = urllib.robotparser.RobotFileParser()
                        rp.set_url(robots_url)
                        rp.parse(response.text.splitlines())
                        _robots_cache[robots_url] = rp
                    else:
                        _robots_cache[robots_url] = None
                except Exception:
                    _robots_cache[robots_url] = None

    rp = _robots_cache[robots_url]
    return True if rp is None else rp.can_fetch("*", url)


async def enforce_domain_delay(domain: str, delay_seconds: float) -> None:
    """
    Wait the minimum per-domain delay before each request.
    Lock per domain so concurrent coroutines for the same domain queue up
    and each gets a proper gap rather than all firing at once.
    """
    effective_delay = max(delay_seconds, MIN_DOMAIN_DELAY)
    async with _get_domain_lock(domain):
        now = time.monotonic()
        wait = effective_delay - (now - _last_request_time.get(domain, 0.0))
        if wait > 0:
            await asyncio.sleep(wait)
        _last_request_time[domain] = time.monotonic()


# ──────────────────────────────────────────────
# httpx fetch
# ──────────────────────────────────────────────
@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    retry=retry_if_exception_type((httpx.RemoteProtocolError, RateLimitedError)),
    # TimeoutException intentionally NOT retried — a server that timed out once
    # will do it again, wasting another full read-window in a concurrency slot.
    # ConnectError (DNS failure) is NOT retried — permanent per-request failure.
    before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
    reraise=True,
)
async def _fetch_one(client: httpx.AsyncClient, url: str) -> tuple[str, str, int]:
    """Single GET. Semaphores are held by the caller, not here, so Tenacity
    backoff sleeps don't block a concurrency slot."""
    response = await client.get(url, timeout=HTTPX_TIMEOUT, follow_redirects=True)

    if response.status_code == 429:
        try:
            retry_after = int(response.headers.get("Retry-After", "20"))
        except ValueError:
            retry_after = 20
        log.warning("rate_limited", url=url, retry_after=retry_after)
        await asyncio.sleep(min(retry_after, 60))
        raise RateLimitedError(f"rate_limited:{retry_after}s")

    response.raise_for_status()
    return response.text, str(response.url), response.status_code


async def fetch_with_httpx(
    client: httpx.AsyncClient,
    url: str,
    sem: asyncio.Semaphore,
    domain_slot: asyncio.Semaphore,
) -> tuple[str, str, int]:
    """Acquire global + per-domain semaphores, then fetch."""
    async with sem, domain_slot:
        return await _fetch_one(client, url)


# ──────────────────────────────────────────────
# Playwright fetch
# ──────────────────────────────────────────────
async def _fetch_page(browser: Browser, url: str) -> tuple[str, str]:
    """Open a tab, navigate, wait for DOM, return HTML + final URL."""
    page = await browser.new_page()
    try:
        await page.set_extra_http_headers({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        })
        await page.goto(url, wait_until="domcontentloaded", timeout=PLAYWRIGHT_TIMEOUT)
        await asyncio.sleep(1.0)   # allow deferred JS rendering to paint
        html = await page.content()
        final_url = page.url
    finally:
        await page.close()   # close tab only, not the shared browser
    return html, final_url


async def fetch_with_playwright(
    url: str,
    pw_sem: asyncio.Semaphore,
    browser: Browser,
) -> tuple[str, str]:
    """Render a page with the shared Playwright browser, gated by semaphore."""
    async with pw_sem:
        return await _fetch_page(browser, url)


# ──────────────────────────────────────────────
# DB helpers
# ──────────────────────────────────────────────
def load_pending_batch(
    conn: psycopg2.extensions.connection,
    batch_size: int,
    limit: Optional[int],
    already_processed: int,
) -> list[dict]:
    """Load the next batch of pending URLs, respecting the optional total limit."""
    actual_limit = batch_size
    if limit is not None:
        remaining = limit - already_processed
        if remaining <= 0:
            return []
        actual_limit = min(batch_size, remaining)

    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, website_url, company_name, sic_code, country_code
                FROM crawl_queue
                WHERE status = 'pending'
                ORDER BY
                    CASE priority WHEN 'high' THEN 1 WHEN 'normal' THEN 2 ELSE 3 END,
                    created_at ASC
                LIMIT %s
                """,
                (actual_limit,),
            )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error("load_pending_failed", error=str(e))
        conn.rollback()
        return []


def save_raw_crawl(
    conn: psycopg2.extensions.connection,
    crawl_queue_id: str,
    content: ExtractedContent,
    final_url: str,
    http_status: int,
    used_playwright: bool,
    error_message: Optional[str] = None,
) -> Optional[str]:
    """Upsert one raw crawl record. Returns the row id, or None on DB error."""
    sql = """
        INSERT INTO raw_crawls (
            crawl_queue_id, final_url, http_status,
            title, meta_description, json_ld_blocks, open_graph_data,
            body_text, emails, phone_numbers, linkedin_url,
            page_language, word_count, used_playwright,
            crawled_at, extraction_status, error_message
        ) VALUES (
            %(crawl_queue_id)s, %(final_url)s, %(http_status)s,
            %(title)s, %(meta_description)s, %(json_ld_blocks)s::jsonb,
            %(open_graph_data)s::jsonb,
            %(body_text)s, %(emails)s, %(phone_numbers)s, %(linkedin_url)s,
            %(page_language)s, %(word_count)s, %(used_playwright)s,
            NOW(), 'pending', %(error_message)s
        )
        ON CONFLICT (crawl_queue_id) DO UPDATE SET
            final_url         = EXCLUDED.final_url,
            http_status       = EXCLUDED.http_status,
            title             = EXCLUDED.title,
            meta_description  = EXCLUDED.meta_description,
            json_ld_blocks    = EXCLUDED.json_ld_blocks,
            open_graph_data   = EXCLUDED.open_graph_data,
            body_text         = EXCLUDED.body_text,
            emails            = EXCLUDED.emails,
            phone_numbers     = EXCLUDED.phone_numbers,
            linkedin_url      = EXCLUDED.linkedin_url,
            page_language     = EXCLUDED.page_language,
            word_count        = EXCLUDED.word_count,
            used_playwright   = EXCLUDED.used_playwright,
            crawled_at        = NOW(),
            extraction_status = 'pending',
            error_message     = EXCLUDED.error_message
        RETURNING id
    """
    params = {
        "crawl_queue_id": crawl_queue_id,
        "final_url":        final_url[:1000] if final_url else None,
        "http_status":      http_status,
        "title":            content["title"][:500] if content["title"] else None,
        "meta_description": content["meta_description"][:1000] if content["meta_description"] else None,
        "json_ld_blocks":   json.dumps(content["json_ld_blocks"]) if content["json_ld_blocks"] else "[]",
        "open_graph_data":  json.dumps(content["open_graph"]) if content["open_graph"] else "{}",
        "body_text":        content["body_text"],
        "emails":           content["emails"] or [],
        "phone_numbers":    content["phone_numbers"] or [],
        "linkedin_url":     content["linkedin_url"],
        "page_language":    content["page_language"] or None,
        "word_count":       content["word_count"],
        "used_playwright":  used_playwright,
        "error_message":    error_message,
    }
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        conn.commit()
        return str(row[0]) if row else None
    except Exception as e:
        log.error("save_raw_crawl_failed", crawl_queue_id=crawl_queue_id, error=str(e))
        conn.rollback()
        return None


def update_crawl_queue_status(
    conn: psycopg2.extensions.connection,
    crawl_queue_id: str,
    status: str,
    error_message: Optional[str] = None,
) -> None:
    """Update queue status. Never downgrades a row already marked 'crawled'."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE crawl_queue
                SET status          = %s,
                    last_crawled_at = NOW(),
                    error_message   = %s,
                    retry_count     = retry_count + CASE WHEN %s = 'failed' THEN 1 ELSE 0 END
                WHERE id = %s AND status != 'crawled'
                """,
                (status, error_message, status, crawl_queue_id),
            )
        conn.commit()
    except Exception as e:
        log.error("update_queue_status_failed", id=crawl_queue_id, error=str(e))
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
        "total_crawled": 0, "total_success": 0, "total_failed": 0,
        "total_playwright": 0, "total_js_required": 0,
    }


def save_checkpoint(data: dict) -> None:
    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    CHECKPOINT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Core fetch logic — single URL
# ──────────────────────────────────────────────
async def _do_fetch(
    result: dict,
    url: str,
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pw_sem: asyncio.Semaphore,
    browser: Browser,
) -> None:
    """
    Fetch one URL:
      1. httpx GET (fast, low resource)
      2. If word_count < MIN_WORD_COUNT → Playwright fallback (JS rendering)
      3. If httpx RemoteProtocolError → Playwright direct (HTTPS quirks)

    Semaphore acquisition happens INSIDE this function, after robots + delay,
    so the hard timeout in process_url() only ticks during actual network I/O.
    """
    domain = urlparse(url).netloc
    domain_slot = _get_domain_slot(domain)

    try:
        html, final_url, http_status = await fetch_with_httpx(client, url, sem, domain_slot)
        result["final_url"]   = final_url
        result["http_status"] = http_status
        _domain_failure_count[domain] = 0   # reset on success

        content = extractor.extract(html, final_url)
        result["content"]    = content
        result["word_count"] = content["word_count"]

        if content["word_count"] < MIN_WORD_COUNT:
            # Page loaded but too thin — JS-rendered SPA. Try Playwright.
            log.info("playwright_fallback", url=url, word_count=content["word_count"])
            try:
                html_pw, final_url_pw = await fetch_with_playwright(url, pw_sem, browser)
                content_pw = extractor.extract(html_pw, final_url_pw)

                # Only upgrade if Playwright produced more content
                if content_pw["word_count"] >= content["word_count"]:
                    content = content_pw
                    result["content"]       = content
                    result["word_count"]    = content["word_count"]
                    result["final_url"]     = final_url_pw
                    result["used_playwright"] = True

                result["status"] = (
                    "crawled" if content["word_count"] >= MIN_WORD_COUNT
                    else "js_required"
                )
                if result["status"] == "js_required":
                    result["error_message"] = f"low_word_count:{content['word_count']}"

            except Exception as e:
                log.warning("playwright_fallback_failed", url=url, error=str(e))
                # httpx got SOMETHING even if thin — still save it
                result["status"] = (
                    "crawled" if content["word_count"] >= MIN_WORD_COUNT
                    else "js_required"
                )
                if result["status"] == "js_required":
                    result["error_message"] = f"playwright_error:{type(e).__name__}"
        else:
            result["status"] = "crawled"

    except httpx.HTTPStatusError as e:
        result["http_status"] = e.response.status_code
        if e.response.status_code in (404, 410, 451):
            result["error_message"] = f"http_{e.response.status_code}_permanent"
            result["status"]        = "failed_permanent"
        else:
            result["error_message"] = f"http_{e.response.status_code}"
            result["status"]        = "failed"
        log.warning("http_error", url=url, status=e.response.status_code)

    except httpx.RemoteProtocolError:
        # Server speaks broken HTTP (e.g. sends HTML over plain TCP on port 443).
        # Playwright's browser stack is more forgiving — try it directly.
        log.info("protocol_error_playwright_direct", url=url)
        try:
            html_pw, final_url_pw = await fetch_with_playwright(url, pw_sem, browser)
            content_pw = extractor.extract(html_pw, final_url_pw)
            result["content"]         = content_pw
            result["word_count"]      = content_pw["word_count"]
            result["final_url"]       = final_url_pw
            result["used_playwright"] = True
            result["status"]          = (
                "crawled" if content_pw["word_count"] >= MIN_WORD_COUNT
                else "js_required"
            )
            if result["status"] == "js_required":
                result["error_message"] = f"low_word_count:{content_pw['word_count']}"
        except Exception as pe:
            result["error_message"] = f"protocol_error_playwright_failed:{type(pe).__name__}"
            result["status"]        = "failed"

    except httpx.TooManyRedirects:
        result["error_message"] = "too_many_redirects"
        result["status"]        = "failed"

    except httpx.ConnectError as e:
        result["error_message"] = f"connect_error:{type(e).__name__}"
        result["status"]        = "failed"
        _domain_failure_count[domain] = _domain_failure_count.get(domain, 0) + 1
        log.warning(
            "connect_error", url=url, domain=domain,
            consecutive_failures=_domain_failure_count[domain],
        )

    except httpx.TimeoutException:
        result["error_message"] = "timeout"
        result["status"]        = "failed"

    except RateLimitedError:
        result["error_message"] = "rate_limited_retries_exhausted"
        result["status"]        = "failed"

    except Exception as e:
        result["error_message"] = f"unexpected:{type(e).__name__}:{str(e)[:100]}"
        result["status"]        = "failed"
        log.warning("crawl_unexpected_error", url=url, error=str(e))


async def process_url(
    record: dict,
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pw_sem: asyncio.Semaphore,
    domain_delay: float,
    browser: Browser,
) -> dict:
    """
    Orchestrate crawling one URL end-to-end:
      robots check → domain rate-limit → fetch (httpx + Playwright) → return result.

    A single URL_HARD_TIMEOUT wraps the fetch only (after robots + delay).
    """
    url            = record["website_url"]
    crawl_queue_id = str(record["id"])
    domain         = urlparse(url).netloc

    result = {
        "crawl_queue_id":   crawl_queue_id,
        "url":              url,
        "status":           "failed",
        "content":          extractor._empty_result(),
        "final_url":        url,
        "http_status":      0,
        "used_playwright":  False,
        "error_message":    None,
        "word_count":       0,
        "duration_ms":      0,
    }

    t_start = time.monotonic()

    # Skip domains with repeated connection failures this run
    if _domain_failure_count.get(domain, 0) >= DOMAIN_FAILURE_CAP:
        result["error_message"] = "domain_consistently_unreachable"
        result["status"]        = "failed"
        log.info("domain_skipped_unreachable", url=url, domain=domain)
        return result

    # Robots.txt check (fail open on any error)
    try:
        if not await is_allowed_by_robots(url, client):
            result["status"]        = "skipped"
            result["error_message"] = "disallowed_by_robots_txt"
            result["duration_ms"]   = int((time.monotonic() - t_start) * 1000)
            log.info("robots_blocked", url=url)
            return result
    except Exception:
        pass

    # Per-domain rate limiting
    await enforce_domain_delay(domain, domain_delay)

    # Hard wall-clock cap on the fetch only (robots + delay are excluded)
    try:
        await asyncio.wait_for(
            _do_fetch(result, url, client, sem, pw_sem, browser),
            timeout=URL_HARD_TIMEOUT,
        )
    except asyncio.TimeoutError:
        log.warning("url_hard_timeout", url=url, timeout=URL_HARD_TIMEOUT)
        result["error_message"] = f"timeout_hard_{URL_HARD_TIMEOUT}s"
        result["status"]        = "failed"

    result["duration_ms"] = int((time.monotonic() - t_start) * 1000)
    log.info(
        "url_crawled",
        url=url,
        status=result["status"],
        http_status=result["http_status"],
        word_count=result["word_count"],
        used_playwright=result["used_playwright"],
        duration_ms=result["duration_ms"],
    )
    return result


# ──────────────────────────────────────────────
# DB flush
# ──────────────────────────────────────────────
def flush_results(conn: psycopg2.extensions.connection, results: list[dict]) -> None:
    """Write a batch of crawl results to the DB."""
    for r in results:
        raw_id = save_raw_crawl(
            conn,
            r["crawl_queue_id"],
            r["content"],
            r["final_url"],
            r["http_status"],
            r["used_playwright"],
            r["error_message"],
        )
        queue_status = r["status"] if raw_id else "failed"
        update_crawl_queue_status(conn, r["crawl_queue_id"], queue_status, r["error_message"])


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
@click.command()
@click.option("--batch-size", default=100, show_default=True,
              help="URLs loaded from DB per batch.")
@click.option("--limit", default=None, type=int,
              help="Total URL cap for this run (default: no limit).")
@click.option("--playwright-concurrency", default=PLAYWRIGHT_SLOTS, show_default=True,
              help="Max simultaneous Playwright browser tabs.")
def main(batch_size: int, limit: Optional[int], playwright_concurrency: int) -> None:
    """Crawl all validated URLs and persist raw page content to raw_crawls."""
    configure_logging()

    # Hard requirement — exit immediately with a clear message if missing
    try:
        verify_playwright()
    except PlaywrightNotReadyError as e:
        console.print(f"\n[bold red]✗ Playwright not ready:[/bold red] {e}\n")
        sys.exit(1)

    asyncio.run(_run(batch_size, limit, playwright_concurrency))


async def _run(
    batch_size: int,
    limit: Optional[int],
    playwright_concurrency: int,
) -> None:
    domain_delay = settings.crawler_domain_delay
    concurrency  = settings.crawler_concurrency

    console.print("\n[bold cyan]ResearchWire Crawler[/bold cyan]")
    console.print(
        f"Concurrency: {concurrency} | "
        f"Domain delay: {max(domain_delay, MIN_DOMAIN_DELAY)}s | "
        f"Playwright tabs: {playwright_concurrency} | "
        f"Min words: {MIN_WORD_COUNT}\n"
    )

    # DB
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    try:
        ensure_db_constraints(conn)
    except Exception:
        console.print("[red]Failed to verify DB constraints. Check raw_crawls table exists.[/red]")
        sys.exit(1)

    crawling_reset, requeued = reset_stale_rows(conn)
    if crawling_reset:
        console.print(f"[yellow]↺ Reset {crawling_reset} orphaned 'crawling' rows → 'pending'[/yellow]")
    if requeued:
        console.print(f"[yellow]↺ Re-queued {requeued} retryable failed/skipped rows[/yellow]")

    # Semaphores
    sem      = asyncio.Semaphore(concurrency)
    pw_sem   = asyncio.Semaphore(playwright_concurrency)
    global _robots_sem
    _robots_sem = asyncio.Semaphore(max(2, concurrency // 2))

    checkpoint       = load_checkpoint()
    total_crawled    = checkpoint["total_crawled"]
    total_success    = checkpoint["total_success"]
    total_failed     = checkpoint["total_failed"]
    total_playwright = checkpoint["total_playwright"]
    total_js_req     = checkpoint["total_js_required"]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept":          "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
    }

    t_grand_start = time.monotonic()
    batch_num     = 0
    word_counts: list[int] = []

    async with httpx.AsyncClient(
        headers=headers,
        follow_redirects=True,
        timeout=HTTPX_TIMEOUT,
        limits=httpx.Limits(
            max_connections=concurrency + 5,
            max_keepalive_connections=concurrency,
        ),
    ) as client:

        # One shared Playwright instance for the entire run — not per batch.
        # Launching a browser is ~3s; reusing across batches is much faster.
        async with async_playwright() as pw:
            browser: Browser = await pw.chromium.launch(headless=True)
            console.print("[green]✓ Playwright Chromium browser launched[/green]\n")

            try:
                while True:
                    batch = load_pending_batch(conn, batch_size, limit, total_crawled)

                    if not batch:
                        msg = (
                            "[yellow]No pending URLs to crawl.[/yellow]"
                            if batch_num == 0
                            else "\n[bold green]All pending URLs have been crawled.[/bold green]"
                        )
                        console.print(msg)
                        break

                    batch_num += 1
                    console.rule(f"[bold cyan]Batch {batch_num}[/bold cyan] — {len(batch)} URLs")

                    # Lock batch rows so parallel crawler instances don't double-process
                    try:
                        ids = [str(r["id"]) for r in batch]
                        with conn.cursor() as cur:
                            cur.execute(
                                "UPDATE crawl_queue SET status='crawling' WHERE id = ANY(%s)",
                                (ids,),
                            )
                        conn.commit()
                    except Exception as e:
                        log.warning("mark_crawling_failed", error=str(e))
                        conn.rollback()

                    pending_results: list[dict] = []
                    batch_success = batch_failed = batch_pw = batch_js_req = 0

                    with Progress(
                        SpinnerColumn(),
                        TextColumn("[progress.description]{task.description}"),
                        BarColumn(),
                        MofNCompleteColumn(),
                        TextColumn(
                            "[green]{task.fields[success]}✓[/green]  "
                            "[red]{task.fields[failed]}✗[/red]  "
                            "[dim]{task.fields[js]}js[/dim]  "
                            "[yellow]{task.fields[pw]}⚡[/yellow]"
                        ),
                        TimeElapsedColumn(),
                        console=console,
                    ) as progress:
                        task = progress.add_task(
                            f"Crawling batch {batch_num}...",
                            total=len(batch),
                            success=0, failed=0, js=0, pw=0,
                        )

                        # Process in bounded chunks — avoids flooding the event loop
                        # with hundreds of simultaneous coroutines blocking on semaphores.
                        CHUNK = concurrency * 2
                        for chunk_start in range(0, len(batch), CHUNK):
                            chunk = batch[chunk_start: chunk_start + CHUNK]
                            coros = [
                                process_url(rec, client, sem, pw_sem, domain_delay, browser)
                                for rec in chunk
                            ]

                            for coro in asyncio.as_completed(coros):
                                r = await coro
                                pending_results.append(r)

                                status = r["status"]
                                if status == "crawled":
                                    batch_success += 1
                                elif status == "js_required":
                                    batch_js_req += 1   # shown separately, not as ✗
                                else:
                                    batch_failed += 1

                                if r["used_playwright"]:
                                    batch_pw += 1
                                if r["word_count"] > 0:
                                    word_counts.append(r["word_count"])

                                if len(pending_results) >= WRITE_BATCH:
                                    flush_results(conn, pending_results)
                                    pending_results.clear()

                                progress.update(
                                    task, advance=1,
                                    success=batch_success, failed=batch_failed,
                                    js=batch_js_req, pw=batch_pw,
                                )

                        if pending_results:
                            flush_results(conn, pending_results)
                            pending_results.clear()

                    total_crawled    += len(batch)
                    total_success    += batch_success
                    total_failed     += batch_failed   # hard failures only
                    total_playwright += batch_pw
                    total_js_req     += batch_js_req

                    console.print(
                        f"  Batch {batch_num}: "
                        f"[green]{batch_success}✓[/green]  "
                        f"[red]{batch_failed}✗[/red]  "
                        f"[dim]{batch_js_req} js_required[/dim]  "
                        f"[yellow]{batch_pw}⚡ playwright[/yellow]"
                    )

                    checkpoint.update({
                        "total_crawled": total_crawled, "total_success": total_success,
                        "total_failed": total_failed,   "total_playwright": total_playwright,
                        "total_js_required": total_js_req,
                    })
                    save_checkpoint(checkpoint)

                    if limit and total_crawled >= limit:
                        console.print(f"[yellow]Limit of {limit} reached. Stopping.[/yellow]")
                        break

            finally:
                await browser.close()
                console.print("[dim]Playwright browser closed.[/dim]")

    conn.close()

    grand_elapsed = round(time.monotonic() - t_grand_start, 1)
    avg_words     = round(sum(word_counts) / max(len(word_counts), 1))

    table = Table(title="Crawler Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Batches run",                       str(batch_num))
    table.add_row("Total URLs processed",              str(total_crawled))
    table.add_row("[green]Successfully crawled[/green]", str(total_success))
    table.add_row("[dim]JS-required (thin content)[/dim]", str(total_js_req))
    table.add_row("[red]Hard failures[/red]",          str(total_failed))
    table.add_row("[yellow]Used Playwright[/yellow]",  str(total_playwright))
    table.add_row("Avg word count",                    str(avg_words))
    table.add_row("Total time",                        f"{grand_elapsed}s")
    table.add_row("Avg rate", f"{round(total_crawled / max(grand_elapsed, 1), 1)} URLs/s")
    console.print()
    console.print(table)
    console.print()
    console.print("[bold green]✓ Crawl complete. raw_crawls table populated.[/bold green]")
    console.print(
        "[dim]Verify:  SELECT http_status, COUNT(*) FROM raw_crawls "
        "GROUP BY http_status ORDER BY count DESC;[/dim]"
    )

    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()


if __name__ == "__main__":
    main()
