"""
Company Intelligence Platform — URL Validator.

Validates all pending crawl_queue records:
  1. URL format check (must be http/https)
  2. Domain blocklist check
  3. File extension check (skip PDFs, ZIPs, etc.)
  4. Async HEAD request — marks status='skipped' only on permanent failures.
     Transient failures (timeout, connect_error) leave status='pending' so
     they are retried on the next run instead of being permanently discarded.

Run: python scripts/validate_urls.py
     python scripts/validate_urls.py --batch-size 2000 --concurrency 20 --write-batch 500
"""

import sys
import asyncio
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
import re

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import psycopg2
import psycopg2.extras
import structlog
import logging
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn
from rich.table import Table

from config.settings import settings

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
HEAD_TIMEOUT        = 8.0   # seconds — 5s was too tight for slow corporate sites
DEFAULT_CONCURRENCY = 20    # asyncio.Semaphore size
DEFAULT_WRITE_BATCH = 500   # rows to commit per DB write

DOMAIN_BLOCKLIST = {
    "linkedin.com", "facebook.com", "twitter.com", "x.com",
    "instagram.com", "youtube.com", "wikipedia.org", "wikimedia.org",
    "github.com", "t.me", "wa.me", "wa.link",
}

BLOCKED_EXTENSIONS = {".pdf", ".doc", ".docx", ".zip", ".xls", ".xlsx", ".ppt", ".pptx"}

# HTTP status codes that indicate a real (crawlable) site.
# 403 / 405 / 406 = server exists but blocks HEAD — crawler will try GET separately.
VALID_STATUS_CODES = {200, 201, 301, 302, 303, 307, 308, 403, 405, 406}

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
# Static validation (no network)
# ──────────────────────────────────────────────
def static_validate(url: str) -> Optional[str]:
    """
    Run static checks on a URL without making any network request.

    Returns:
        None  → URL is valid, proceed to HEAD check.
        str   → Skip reason (permanent — this URL will never be retried).
    """
    if not url:
        return "empty_url"

    if not url.startswith(("http://", "https://")):
        return "invalid_scheme"

    try:
        parsed = urlparse(url)
    except Exception:
        return "parse_error"

    if not parsed.netloc:
        return "no_netloc"

    netloc_clean = re.sub(r"^www\.", "", parsed.netloc.lower()).split(":")[0]
    if netloc_clean in DOMAIN_BLOCKLIST:
        return f"blocked_domain:{netloc_clean}"

    path_lower = parsed.path.lower()
    for ext in BLOCKED_EXTENSIONS:
        if path_lower.endswith(ext):
            return f"blocked_extension:{ext}"

    return None


# ──────────────────────────────────────────────
# Async HEAD request
# ──────────────────────────────────────────────
async def check_url_head(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    record: dict,
) -> dict:
    """
    Validate one URL via HEAD request.

    Result dict keys:
        valid       bool         — True → keep pending, ready to crawl
        transient   bool         — True → network hiccup, leave pending, retry later
        skip_reason str | None   — set on permanent failures only
        http_status int | None
        final_url   str | None   — URL after redirects (stored back to DB)
    """
    url = record["website_url"]

    # ── Static checks first — these are permanent failures ──
    skip_reason = static_validate(url)
    if skip_reason:
        log.debug("static_skip", url=url, reason=skip_reason)
        return {
            **record,
            "valid": False, "transient": False,
            "skip_reason": skip_reason, "http_status": None, "final_url": None,
        }

    # ── Network check ──
    async with sem:
        try:
            response = await client.head(
                url,
                follow_redirects=True,
                timeout=HEAD_TIMEOUT,
            )
            status    = response.status_code
            valid     = status in VALID_STATUS_CODES
            final_url = str(response.url) if response.url else url

            log.debug("head_checked", url=url, status=status, valid=valid)

            if not valid:
                return {
                    **record,
                    "valid": False, "transient": False,
                    "skip_reason": f"http_{status}",
                    "http_status": status, "final_url": final_url,
                }
            return {
                **record,
                "valid": True, "transient": False,
                "skip_reason": None,
                "http_status": status, "final_url": final_url,
            }

        # ── Permanent structural failures ──
        except httpx.TooManyRedirects:
            return {**record, "valid": False, "transient": False,
                    "skip_reason": "too_many_redirects", "http_status": None, "final_url": None}
        except httpx.InvalidURL:
            return {**record, "valid": False, "transient": False,
                    "skip_reason": "invalid_url", "http_status": None, "final_url": None}

        # ── Transient failures — leave as pending, retry next run ──
        except httpx.ConnectError:
            log.debug("transient_connect_error", url=url)
            return {**record, "valid": False, "transient": True,
                    "skip_reason": "connect_error", "http_status": None, "final_url": None}
        except httpx.TimeoutException:
            log.debug("transient_timeout", url=url)
            return {**record, "valid": False, "transient": True,
                    "skip_reason": "timeout", "http_status": None, "final_url": None}
        except Exception as e:
            # Unknown error — treat as transient rather than permanently discarding the URL
            log.warning("head_check_failed", url=url, error=str(e))
            return {**record, "valid": False, "transient": True,
                    "skip_reason": f"error:{type(e).__name__}", "http_status": None, "final_url": None}


# ──────────────────────────────────────────────
# DB helpers
# ──────────────────────────────────────────────
def load_pending_urls(
    conn: psycopg2.extensions.connection,
    batch_size: int,
) -> list[dict]:
    """Load pending crawl_queue records (read-only — no transaction needed)."""
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, website_url
                FROM crawl_queue
                WHERE status = 'pending'
                ORDER BY priority DESC, created_at ASC
                LIMIT %s
                """,
                (batch_size,),
            )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error("load_pending_failed", error=str(e))
        return []


def apply_results(
    conn: psycopg2.extensions.connection,
    results: list[dict],
) -> tuple[int, int, int]:
    """
    Write validation results back to crawl_queue in a single transaction.

      valid     → update website_url if redirected, keep status='pending'
      transient → no DB write at all — row stays 'pending' for next run
      permanent → status='skipped' + error_message

    Returns (valid_count, skipped_count, transient_count).
    """
    if not results:
        return 0, 0, 0

    valid_count     = 0
    skipped_count   = 0
    transient_count = 0

    try:
        with conn.cursor() as cur:
            for r in results:
                if r["valid"]:
                    valid_count += 1
                    # Write back the canonical URL if a redirect changed it
                    final_url    = r.get("final_url")
                    original_url = r["website_url"]
                    if final_url and final_url != original_url:
                        cur.execute(
                            "UPDATE crawl_queue SET website_url = %s WHERE id = %s",
                            (final_url, r["id"]),
                        )

                elif r.get("transient"):
                    # Transient network failure — don't touch the row, it will be
                    # retried on the next validate_urls.py run.
                    transient_count += 1

                else:
                    # Permanent failure — remove from the pending queue
                    skipped_count += 1
                    cur.execute(
                        """
                        UPDATE crawl_queue
                        SET status        = 'skipped',
                            error_message = %s
                        WHERE id = %s
                        """,
                        (r.get("skip_reason", "unknown"), r["id"]),
                    )

        conn.commit()
    except Exception as e:
        log.error("apply_results_failed", error=str(e))
        conn.rollback()
        return 0, 0, 0

    return valid_count, skipped_count, transient_count


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
async def run(
    batch_size: int = 5000,
    concurrency: int = DEFAULT_CONCURRENCY,
    write_batch: int = DEFAULT_WRITE_BATCH,
) -> None:
    """
    Process ALL pending URLs in batches until none remain.

    Loop: load batch → validate (static + HEAD) → write results → repeat.
    Stops when crawl_queue has zero 'pending' rows left.
    """
    configure_logging()

    console.print("\n[bold cyan]URL Validator[/bold cyan]")
    console.print(
        f"Concurrency: {concurrency} | Timeout: {HEAD_TIMEOUT}s | "
        f"Batch size: {batch_size} | Write batch: {write_batch}\n"
    )

    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    grand_total_checked   = 0
    grand_total_valid     = 0
    grand_total_skipped   = 0
    grand_total_transient = 0
    grand_skip_reasons: dict[str, int] = {}
    batch_num     = 0
    t_grand_start = time.monotonic()

    sem = asyncio.Semaphore(concurrency)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; CompanyIntelligenceBot/1.0; "
            "+https://github.com/company-intelligence)"
        )
    }

    async with httpx.AsyncClient(
        headers=headers,
        follow_redirects=True,
        timeout=HEAD_TIMEOUT,
        limits=httpx.Limits(
            max_connections=concurrency + 10,
            max_keepalive_connections=concurrency,
        ),
    ) as client:

        while True:
            pending = load_pending_urls(conn, batch_size)

            if not pending:
                msg = (
                    "[yellow]No pending URLs found. Nothing to validate.[/yellow]"
                    if batch_num == 0
                    else "\n[bold green]All pending URLs have been processed.[/bold green]"
                )
                console.print(msg)
                break

            batch_num      += 1
            batch_valid     = 0
            batch_skipped   = 0
            batch_transient = 0
            t_batch_start   = time.monotonic()

            console.rule(f"[bold cyan]Batch {batch_num}[/bold cyan] — {len(pending)} URLs")

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn(
                    "[green]{task.fields[valid]}✓[/green]  "
                    "[red]{task.fields[skipped]}✗[/red]  "
                    "[yellow]{task.fields[transient]}⟳[/yellow]"
                ),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(
                    f"Batch {batch_num}...",
                    total=len(pending),
                    valid=0, skipped=0, transient=0,
                )

                sub_batch: list[dict] = []
                coros = [check_url_head(sem, client, rec) for rec in pending]

                for coro in asyncio.as_completed(coros):
                    result = await coro
                    sub_batch.append(result)

                    # Track skip reasons for the summary (permanent failures only)
                    if result.get("skip_reason") and not result.get("transient"):
                        key = result["skip_reason"].split(":")[0]
                        grand_skip_reasons[key] = grand_skip_reasons.get(key, 0) + 1

                    if len(sub_batch) >= write_batch:
                        v, s, t = apply_results(conn, sub_batch)
                        batch_valid     += v
                        batch_skipped   += s
                        batch_transient += t
                        sub_batch.clear()

                    progress.update(
                        task, advance=1,
                        valid=batch_valid, skipped=batch_skipped, transient=batch_transient,
                    )

                # Flush remainder
                if sub_batch:
                    v, s, t = apply_results(conn, sub_batch)
                    batch_valid     += v
                    batch_skipped   += s
                    batch_transient += t

            batch_elapsed = round(time.monotonic() - t_batch_start, 1)
            rate = round(len(pending) / max(batch_elapsed, 1), 1)
            console.print(
                f"  Batch {batch_num} done — "
                f"[green]{batch_valid} valid[/green] | "
                f"[red]{batch_skipped} skipped[/red] | "
                f"[yellow]{batch_transient} retryable[/yellow] | "
                f"{batch_elapsed}s @ {rate} URLs/s"
            )

            grand_total_checked   += len(pending)
            grand_total_valid     += batch_valid
            grand_total_skipped   += batch_skipped
            grand_total_transient += batch_transient

    grand_elapsed = round(time.monotonic() - t_grand_start, 1)

    # ── Grand summary ──
    console.print()
    summary = Table(title="Validation Grand Summary", show_header=True, header_style="bold cyan")
    summary.add_column("Metric", style="bold")
    summary.add_column("Value", justify="right")
    summary.add_row("Batches processed",                         str(batch_num))
    summary.add_row("Total URLs checked",                        str(grand_total_checked))
    summary.add_row("[green]Valid — ready to crawl[/green]",     str(grand_total_valid))
    summary.add_row("[red]Skipped (permanent failures)[/red]",   str(grand_total_skipped))
    summary.add_row("[yellow]Retryable (transient errors)[/yellow]", str(grand_total_transient))
    summary.add_row("Total time",                                f"{grand_elapsed}s")
    summary.add_row(
        "Avg rate",
        f"{round(grand_total_checked / max(grand_elapsed, 1), 1)} URLs/s",
    )
    console.print(summary)

    # ── Permanent skip reason breakdown ──
    if grand_skip_reasons:
        reason_table = Table(title="Skip Reasons (Permanent)", show_header=True, header_style="bold yellow")
        reason_table.add_column("Reason", style="bold")
        reason_table.add_column("Count", justify="right")
        for reason, count in sorted(grand_skip_reasons.items(), key=lambda x: -x[1]):
            reason_table.add_row(reason, str(count))
        console.print(reason_table)

    console.print(
        "[dim]Verify: SELECT status, count(*) FROM crawl_queue GROUP BY status ORDER BY count DESC;[/dim]\n"
    )

    # ── Live DB count ──
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT status, COUNT(*) FROM crawl_queue GROUP BY status ORDER BY count DESC"
            )
            rows = cur.fetchall()

        db_table = Table(
            title="📊 Database Status (Live Count)",
            show_header=True,
            header_style="bold magenta",
        )
        db_table.add_column("Status", style="bold")
        db_table.add_column("Count", justify="right")
        crawler_ready = 0
        for status, count in rows:
            db_table.add_row(status, str(count))
            if status == "pending":
                crawler_ready = count
        console.print(db_table)
        console.print()
        console.print(
            f"[bold green]✓ {crawler_ready} URLs are validated and ready for Phase 3 (Web Crawler).[/bold green]"
        )
    except Exception as e:
        log.warning("db_summary_failed", error=str(e))

    conn.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate ALL pending crawl_queue URLs — loops until none remain"
    )
    parser.add_argument(
        "--batch-size", type=int, default=5000,
        help="URLs loaded per loop iteration (default: 5000)"
    )
    parser.add_argument(
        "--concurrency", type=int, default=DEFAULT_CONCURRENCY,
        help="Concurrent HEAD requests (default: 20)"
    )
    parser.add_argument(
        "--write-batch", type=int, default=DEFAULT_WRITE_BATCH,
        help="Rows committed per DB transaction (default: 500)"
    )
    args = parser.parse_args()

    asyncio.run(run(
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        write_batch=args.write_batch,
    ))
