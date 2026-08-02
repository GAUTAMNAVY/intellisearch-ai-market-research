# processing/rss_fetcher.py
"""
RSS Fetcher — Async-concurrent feed ingestion.

Architecture upgrade: Sequential → Async-parallel
-------------------------------------------------
Old design (sequential):
    for url in urls:
        articles = fetch_feed(url)   # blocks 5-30s per feed
        save(articles)
    # 50 feeds × ~10s average = 500s total

New design (async-concurrent):
    async with aiohttp.ClientSession():
        results = await asyncio.gather(*[fetch_feed(url) for url in urls],
                                        limited by asyncio.Semaphore(10))
    # 50 feeds × ~10s, but 10 run at once → ~50s total  (10× speedup)

Backward compatibility
----------------------
The public synchronous `run()` method is preserved unchanged.
The Airflow DAG, CLI scripts, and any other callers continue to work
without modification.  `run()` simply wraps `asyncio.run(run_async())`.

Full-article fetching (trafilatura)
------------------------------------
`trafilatura` is a blocking library with no async API.  Its calls are
offloaded to a `ThreadPoolExecutor` so they run in parallel without
blocking the async event loop.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Dict, List, Optional
from urllib.parse import urljoin

import feedparser
import pandas as pd
import requests

from database import execute_query, load_config, log_audit_event

# Optional async HTTP client — falls back to synchronous requests if missing
try:
    import aiohttp
    _AIOHTTP_AVAILABLE = True
except ImportError:
    _AIOHTTP_AVAILABLE = False

# Optional full-article extractor
try:
    import trafilatura
    _TRAFILATURA_AVAILABLE = True
except ImportError:
    _TRAFILATURA_AVAILABLE = False

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers (sync, used by both sync and async paths)
# ══════════════════════════════════════════════════════════════════════════════

def _parse_published_date(entry) -> datetime:
    """Parse published date from various feedparser field names."""
    for field in ("published_parsed", "updated_parsed", "created_parsed"):
        value = getattr(entry, field, None)
        if value:
            try:
                return datetime(*value[:6])
            except Exception:
                pass
    return datetime.now()


def _fetch_full_article_sync(url: str, fallback: str, timeout: int = 10) -> str:
    """
    Blocking full-article fetch via trafilatura.
    Falls back to *fallback* (RSS description) when:
    - trafilatura is not installed
    - Network/timeout error
    - Extracted text shorter than RSS description (paywall / JS-rendered)

    timeout: per-URL HTTP timeout in seconds (default 10).
    Keeps threads from hanging on slow/unreachable sites.
    """
    if not url or not _TRAFILATURA_AVAILABLE:
        return fallback
    try:
        downloaded = trafilatura.fetch_url(url, timeout=timeout)
        if not downloaded:
            return fallback
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        if text and len(text) > max(len(fallback), 200):
            return text
        return fallback
    except Exception as exc:
        logger.debug("Full-article fetch failed for %s: %s", url, exc)
        return fallback


def _build_article(entry, feed_url: str, full_content: str) -> Dict:
    """Assemble a raw article dict from a feedparser entry + fetched content."""
    article_url = entry.get("link", "")
    if article_url and not article_url.startswith(("http://", "https://")):
        article_url = urljoin(feed_url, article_url)

    return {
        "feed_url": feed_url,
        "article_url": article_url,
        "title": entry.get("title", ""),
        "raw_content": full_content,
        "published_date": _parse_published_date(entry),
        "content_hash": hashlib.md5(
            f"{article_url}{entry.get('title', '')}".encode()
        ).hexdigest(),
        "authors": ", ".join(
            a.get("name", "") for a in entry.get("authors", [])
        ),
        "categories": ", ".join(
            t.get("term", "") for t in entry.get("tags", [])
        ),
        "fetched_at": datetime.now(),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  RSSFetcher
# ══════════════════════════════════════════════════════════════════════════════

class RSSFetcher:
    """
    Fetches articles from all configured RSS feeds.

    Two execution modes
    -------------------
    1. `run()`           — public synchronous interface (unchanged for callers).
    2. `run_async()`     — internal async implementation (10× faster).

    `run()` detects whether an event loop is already running (e.g. inside
    Airflow / Jupyter) and dispatches correctly in both cases.
    """

    def __init__(self):
        self.config = load_config()
        rss_cfg = self.config["rss_feeds"]
        concurrency_cfg = self.config.get("concurrency", {})

        self.user_agent = rss_cfg["user_agent"]
        self.timeout = rss_cfg["timeout_seconds"]
        self.max_retries = rss_cfg["max_retries"]

        # Concurrency knobs (settable via settings.yaml → concurrency block)
        self.feed_concurrency: int = int(
            concurrency_cfg.get("rss_fetch_workers", 10)
        )
        self.article_fetch_threads: int = int(
            concurrency_cfg.get("article_fetch_threads", 20)
        )
        # Max articles to process per feed in one run.  Protects against
        # archive-style RSS feeds (e.g. semiconductor-today returning 3000+
        # articles) that would monopolise the trafilatura thread pool.
        # The most recent N entries are kept; older ones are picked up on
        # subsequent runs as they slide into the recent window.
        self.max_articles_per_feed: int = int(
            concurrency_cfg.get("max_articles_per_feed", 100)
        )

    # ── Feed URL source ───────────────────────────────────────────────────────

    def read_rss_urls_from_excel(self) -> List[str]:
        """Read RSS URLs from the configured Excel file."""
        import os

        excel_path = self.config["rss_feeds"]["excel_path"]
        if not os.path.isabs(excel_path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(script_dir)
            excel_path = os.path.join(project_root, excel_path)

        try:
            df = pd.read_excel(excel_path)
            # Accept any column whose normalized name looks like an RSS URL
            # column ("RSS_URL", "RSS link", "rss-url", "url", ...). This
            # keeps the fetcher working when the spreadsheet header is edited.
            def _norm(name: str) -> str:
                return "".join(ch for ch in str(name).lower() if ch.isalnum())

            candidates = {_norm(c): c for c in df.columns}
            preferred = ("rssurl", "rsslink", "rssfeed", "feedurl", "url", "link", "rss")
            col = next((candidates[k] for k in preferred if k in candidates), None)
            if col is None:
                raise KeyError(
                    f"No RSS URL column found in {excel_path}. "
                    f"Columns present: {list(df.columns)}"
                )

            urls = (
                df[col]
                .dropna()
                .astype(str)
                .str.strip()
                .loc[lambda s: s.str.startswith(("http://", "https://"))]
                .tolist()
            )
            logger.info(
                "Loaded %d RSS URLs from %s (column=%r)", len(urls), excel_path, col
            )
            return urls
        except Exception as exc:
            logger.error("Error reading RSS URLs from %s: %s", excel_path, exc)
            return []

    # ── Synchronous single-feed fetch (fallback / retry path) ────────────────

    def fetch_feed(self, url: str, retry_count: int = 0) -> List[Dict]:
        """Fetch and parse one RSS feed synchronously (used as fallback)."""
        try:
            response = requests.get(
                url,
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout,
            )
            response.raise_for_status()
            feed = feedparser.parse(response.content)
            if feed.bozo:
                raise ValueError(f"Feed parse error: {feed.bozo_exception}")

            articles = []
            for entry in feed.entries:
                rss_desc = entry.get("description", entry.get("summary", ""))
                article_url = entry.get("link", "")
                if article_url and not article_url.startswith(("http://", "https://")):
                    article_url = urljoin(url, article_url)
                full_content = _fetch_full_article_sync(article_url, rss_desc)
                articles.append(_build_article(entry, url, full_content))

            logger.info("Fetched %d articles from %s", len(articles), url)
            return articles

        except Exception as exc:
            if retry_count < self.max_retries:
                wait = 2 ** retry_count
                logger.warning(
                    "Retry %d/%d for %s in %ds: %s",
                    retry_count + 1,
                    self.max_retries,
                    url,
                    wait,
                    exc,
                )
                time.sleep(wait)
                return self.fetch_feed(url, retry_count + 1)
            logger.error(
                "Failed to fetch %s after %d retries: %s",
                url,
                self.max_retries,
                exc,
            )
            self._log_failed_feed(url, str(exc))
            return []

    # ── Async concurrent fetch ────────────────────────────────────────────────

    async def _fetch_feed_async(
        self,
        session: "aiohttp.ClientSession",
        url: str,
        executor: ThreadPoolExecutor,
        semaphore: asyncio.Semaphore,
        retry_count: int = 0,
    ) -> List[Dict]:
        """
        Fetch one RSS feed asynchronously.

        - HTTP GET via `aiohttp` (non-blocking).
        - `feedparser.parse()` runs in a thread executor (it's CPU-bound).
        - Full-article fetching via `trafilatura` also runs in the thread
          executor so it doesn't block the event loop.
        - Up to `feed_concurrency` feeds run concurrently (semaphore guard).
        """
        async with semaphore:
            loop = asyncio.get_event_loop()
            try:
                headers = {"User-Agent": self.user_agent}
                timeout = aiohttp.ClientTimeout(total=self.timeout)

                async with session.get(url, headers=headers, timeout=timeout) as resp:
                    resp.raise_for_status()
                    raw_bytes = await resp.read()

                # feedparser is synchronous — offload to thread pool
                feed = await loop.run_in_executor(
                    executor, feedparser.parse, raw_bytes
                )

                if feed.bozo:
                    raise ValueError(
                        f"Feed parse error: {feed.bozo_exception}"
                    )

                # Build article dicts — full-article fetch per entry (thread pool)
                articles: List[Dict] = []
                fetch_tasks = []

                # Cap entries per feed (protects against archive feeds)
                entries = list(feed.entries)[: self.max_articles_per_feed]
                if len(feed.entries) > self.max_articles_per_feed:
                    logger.info(
                        "Feed %s returned %d entries; capping to %d most-recent",
                        url, len(feed.entries), self.max_articles_per_feed,
                    )

                for entry in entries:
                    rss_desc = entry.get(
                        "description", entry.get("summary", "")
                    )
                    article_url = entry.get("link", "")
                    if article_url and not article_url.startswith(
                        ("http://", "https://")
                    ):
                        article_url = urljoin(url, article_url)

                    # Schedule trafilatura fetch in thread pool
                    fetch_tasks.append(
                        (
                            entry,
                            article_url,
                            loop.run_in_executor(
                                executor,
                                _fetch_full_article_sync,
                                article_url,
                                rss_desc,
                            ),
                        )
                    )

                # Await all article fetches concurrently.
                # asyncio.wait_for enforces a hard per-article deadline so one
                # slow/unreachable URL cannot block the whole feed indefinitely.
                for entry, article_url, fut in fetch_tasks:
                    try:
                        full_content = await asyncio.wait_for(fut, timeout=15.0)
                    except (asyncio.TimeoutError, Exception) as exc:
                        logger.debug(
                            "Article fetch timed-out/failed %s: %s", article_url, exc
                        )
                        full_content = entry.get(
                            "description", entry.get("summary", "")
                        )
                    articles.append(_build_article(entry, url, full_content))

                logger.info(
                    "Async fetched %d articles from %s", len(articles), url
                )
                return articles

            except Exception as exc:
                # Classify the error — permanent failures should NOT be retried.
                # Retrying a DNS failure or 404 just burns a semaphore slot
                # for 30s+ while every other feed waits.
                err_str = str(exc).lower()
                permanent_patterns = (
                    "getaddrinfo failed",          # DNS resolution
                    "name or service not known",   # DNS (Linux)
                    "nodename nor servname",       # DNS (macOS)
                    "404",                          # Not found
                    "403",                          # Forbidden
                    "410",                          # Gone
                    "ssl",                          # SSL handshake errors
                    # ── Never-retryable: these won't change on retry ──
                    "not well-formed",              # Malformed XML feed
                    "invalid token",               # XML parse error
                    "feed parse error",             # feedparser bozo
                    "bozo",                        # feedparser flag
                    "522",                         # Cloudflare origin timeout
                    "521",                         # Cloudflare server down
                    "520",                         # Cloudflare unknown error
                    "500",                         # Internal server error
                    "502",                         # Bad gateway
                    "503",                         # Service unavailable
                    "504",                         # Gateway timeout
                )
                is_permanent = any(p in err_str for p in permanent_patterns)

                if is_permanent:
                    logger.warning(
                        "Permanent failure on %s (no retry): %s", url, exc
                    )
                    self._log_failed_feed(url, str(exc))
                    return []

                if retry_count < self.max_retries:
                    wait = 2 ** retry_count
                    logger.warning(
                        "Async retry %d/%d for %s in %ds: %s",
                        retry_count + 1,
                        self.max_retries,
                        url,
                        wait,
                        exc,
                    )
                    await asyncio.sleep(wait)
                    return await self._fetch_feed_async(
                        session, url, executor, semaphore, retry_count + 1
                    )

                logger.error(
                    "Async fetch failed for %s after %d retries: %s",
                    url,
                    self.max_retries,
                    exc,
                )
                self._log_failed_feed(url, str(exc))
                return []

    async def run_async(self) -> int:
        """
        Fetch all RSS feeds concurrently and save new articles to DB.

        Streaming save strategy (production-grade)
        ------------------------------------------
        Articles are saved to the DB AS EACH FEED COMPLETES (via
        `asyncio.as_completed`), not after every feed finishes.  This means:

          - DB row count visibly grows in real time
          - One stuck/slow feed cannot block all the saves
          - If the process is killed midway, everything already fetched is
            durably persisted

        Returns the total number of newly saved articles.
        """
        if not _AIOHTTP_AVAILABLE:
            logger.warning(
                "aiohttp not installed — falling back to sequential fetch. "
                "Run: pip install aiohttp"
            )
            return self._run_sequential()

        urls = self.read_rss_urls_from_excel()
        if not urls:
            return 0

        semaphore = asyncio.Semaphore(self.feed_concurrency)

        total_fetched = 0
        total_saved = 0
        total_skipped = 0
        feeds_done = 0
        n_feeds = len(urls)

        # Wrapper that returns (url, result) so we can identify which feed
        # finished — asyncio.as_completed yields wrapper coroutines, not the
        # original tasks, so a dict-lookup approach would always show "<unknown>".
        async def _fetch_with_url(u: str):
            try:
                arts = await self._fetch_feed_async(
                    session, u, executor, semaphore
                )
                return u, arts, None
            except Exception as exc:
                return u, [], exc

        # Thread pool for blocking calls (feedparser, trafilatura)
        with ThreadPoolExecutor(
            max_workers=self.article_fetch_threads,
            thread_name_prefix="rss_fetch",
        ) as executor:
            connector = aiohttp.TCPConnector(limit=self.feed_concurrency * 2)
            async with aiohttp.ClientSession(connector=connector) as session:
                tasks = [
                    asyncio.ensure_future(_fetch_with_url(u)) for u in urls
                ]

                # Stream results as feeds complete and save incrementally
                for fut in asyncio.as_completed(tasks):
                    feed_url, articles, exc = await fut
                    feeds_done += 1

                    if exc is not None:
                        logger.error(
                            "[%d/%d] Feed %s raised exception: %s",
                            feeds_done, n_feeds, feed_url, exc,
                        )
                        continue

                    if not articles:
                        logger.info(
                            "[%d/%d] %s — 0 articles (skipped/dead)",
                            feeds_done, n_feeds, feed_url,
                        )
                        continue

                    # Persist this feed's articles immediately
                    saved = self.save_articles(articles)
                    total_fetched += len(articles)
                    total_saved += saved
                    total_skipped += len(articles) - saved

                    logger.info(
                        "[%d/%d] %s — +%d new (running totals: %d saved, %d dupes)",
                        feeds_done, n_feeds, feed_url,
                        saved, total_saved, total_skipped,
                    )

        logger.info(
            "Async fetch complete: %d feeds processed, %d articles fetched, "
            "%d saved, %d duplicates",
            n_feeds, total_fetched, total_saved, total_skipped,
        )

        log_audit_event(
            stage="rss_fetch",
            event_type="fetch_complete",
            details={
                "total_urls": n_feeds,
                "articles_fetched": total_fetched,
                "articles_saved": total_saved,
                "articles_skipped": total_skipped,
                "mode": "async_concurrent_streaming",
                "feed_concurrency": self.feed_concurrency,
            },
            success=True,
        )
        return total_saved

    # ── Public synchronous entry point (backward-compatible) ─────────────────

    def run(self) -> int:
        """
        Main public method — fetch all RSS feeds and save new articles.

        Internally uses async-concurrent fetching (10× faster than sequential).
        Falls back to sequential if aiohttp is unavailable.

        Returns the number of newly saved articles.
        """
        logger.info(
            "Starting RSS fetch (mode=%s, concurrency=%d)",
            "async" if _AIOHTTP_AVAILABLE else "sequential",
            self.feed_concurrency if _AIOHTTP_AVAILABLE else 1,
        )

        try:
            # If already inside a running event loop (e.g. Jupyter / some
            # Airflow setups), we can't call asyncio.run() — use a new thread.
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Running inside an existing event loop — use thread trick
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, self.run_async())
                return future.result()
        else:
            return asyncio.run(self.run_async())

    def _run_sequential(self) -> int:
        """Sequential fallback (original behaviour)."""
        urls = self.read_rss_urls_from_excel()
        total_saved = 0
        for url in urls:
            try:
                articles = self.fetch_feed(url)
                if articles:
                    total_saved += self.save_articles(articles)
                time.sleep(1)
            except Exception as exc:
                logger.error("Error processing %s: %s", url, exc)

        log_audit_event(
            stage="rss_fetch",
            event_type="fetch_complete",
            details={"total_urls": len(urls), "articles_saved": total_saved,
                     "mode": "sequential"},
            success=True,
        )
        logger.info("RSS fetch complete (sequential). Articles saved: %d", total_saved)
        return total_saved

    # ── Article persistence ───────────────────────────────────────────────────

    def save_articles(self, articles: List[Dict]) -> int:
        """
        Persist articles to the database with URL-based deduplication.

        Deduplication strategy:
          - Primary key: article_url (UNIQUE NOT NULL in schema)
          - Secondary key: content_hash (UNIQUE, guards against hash collisions)
          - ON CONFLICT (article_url) DO NOTHING  →  safe atomic upsert on the
            natural key; avoids unhandled exceptions when a feed republishes an
            article with updated content (same URL, different hash).

        Articles without a URL are skipped — they cannot be deduplicated and
        would violate the NOT NULL constraint.
        """
        saved_count = 0
        skipped_count = 0
        error_count = 0

        for article in articles:
            # Skip articles with no URL — cannot satisfy NOT NULL + UNIQUE
            if not article.get("article_url"):
                logger.debug("Skipping article with no URL: %s", article.get("title", "")[:60])
                skipped_count += 1
                continue

            try:
                result = execute_query(
                    """
                    INSERT INTO raw_articles
                        (feed_url, article_url, title, raw_content,
                         published_date, content_hash, authors, categories, fetched_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (article_url) DO NOTHING
                    RETURNING id
                    """,
                    (
                        article["feed_url"],
                        article["article_url"],
                        article["title"],
                        article["raw_content"],
                        article["published_date"],
                        article["content_hash"],
                        article["authors"],
                        article["categories"],
                        article["fetched_at"],
                    ),
                    fetch=True,
                )
                if result:
                    saved_count += 1
                else:
                    skipped_count += 1
            except Exception as exc:
                error_count += 1
                logger.error(
                    "Error saving article %s: %s",
                    article.get("article_url", "unknown"),
                    exc,
                )

        logger.info(
            "Saved %d new | %d duplicates skipped | %d errors  (batch total: %d)",
            saved_count, skipped_count, error_count, len(articles),
        )
        return saved_count

    # ── Error logging ─────────────────────────────────────────────────────────

    def _log_failed_feed(self, url: str, error: str) -> None:
        """Persist a failed-feed record for later review."""
        try:
            execute_query(
                """
                INSERT INTO failed_feeds
                    (feed_url, error_message, failed_at, retry_count)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT DO NOTHING
                """,
                (url, error, datetime.now(), self.max_retries),
            )
        except Exception:
            # Table might not exist yet — create it then retry once
            try:
                execute_query(
                    """
                    CREATE TABLE IF NOT EXISTS failed_feeds (
                        id            SERIAL PRIMARY KEY,
                        feed_url      TEXT NOT NULL,
                        error_message TEXT,
                        failed_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        retry_count   INTEGER,
                        resolved      BOOLEAN DEFAULT FALSE
                    )
                    """
                )
                execute_query(
                    """
                    INSERT INTO failed_feeds
                        (feed_url, error_message, failed_at, retry_count)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (url, error, datetime.now(), self.max_retries),
                )
            except Exception as exc:
                logger.warning("Could not log failed feed %s: %s", url, exc)


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="rss_fetcher")
    fetcher = RSSFetcher()
    saved = fetcher.run()
    print(f"Done. Saved {saved} new articles.")
