"""
Company Intelligence Platform — Entity Resolution.

Deduplicates `companies_final` rows that represent the same real-world
company across different sources (Wikidata + SEC + Companies House +
OpenCorporates + Crawled).

Algorithm
─────────
1. BLOCKING — group candidate rows so we only compare records that have at
   least one of these in common (cheap, scales to millions):
       - exact domain match (regexp on website)
       - first 4 chars of name slug
2. PAIRWISE SCORING per block — for every pair compute:
       name_sim       (rapidfuzz token_set_ratio)         0..100
       domain_match   (exact root domain)                 0/100
       industry_match (same macro_industry)               0/50
       city_match     (same hq_city)                      0/20
       country_match  (same hq_country)                   0/15
       embedding_sim  (cosine of embedding_vector)        0..100  (optional)
   Final = weighted sum, capped at 100.
3. MERGE — for matched clusters:
       canonical    = row with highest data_quality_score
       all others   ← UPDATE duplicate_of = canonical.id, dedup_score = X
                    canonical absorbs unioned niche_keywords
4. The UI's company_service / ES indexer should filter `duplicate_of IS NULL`.

Run
───
    python scripts/entity_resolution.py --dry-run     # report only, no writes
    python scripts/entity_resolution.py               # apply
    python scripts/entity_resolution.py --threshold 88
    python scripts/entity_resolution.py --reset       # un-dedupe (clear all duplicate_of)

This script is idempotent — re-running it will pick up new rows and re-evaluate
existing clusters. It never deletes records; duplicates are flagged, not removed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2
import psycopg2.extras
import structlog
import logging
from rapidfuzz import fuzz
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from config.settings import settings

console = Console()
log = structlog.get_logger()

# ──────────────────────────────────────────────
# Scoring weights — tune carefully
# ──────────────────────────────────────────────
DEFAULT_THRESHOLD = 85   # 0..100 — pairs above this are considered duplicates

WEIGHTS = {
    "name":       0.45,   # name similarity is the strongest signal
    "domain":     0.20,   # same domain ≈ same company
    "embedding":  0.20,   # semantic description similarity
    "industry":   0.06,
    "city":       0.05,
    "country":    0.04,
}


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
# Helpers
# ──────────────────────────────────────────────
SUFFIX_RE = re.compile(
    r"\b("
    r"inc|incorporated|corp|corporation|llc|ltd|limited|plc|llp|"
    r"company|co|gmbh|sa|ag|bv|nv|spa|sl|srl|kgaa|holdings|group|"
    r"technologies|technology|tech|solutions|services|systems|"
    r"international|worldwide|global"
    r")\b\.?",
    re.IGNORECASE,
)
NON_ALNUM = re.compile(r"[^a-z0-9]+")


def name_slug(name: Optional[str]) -> str:
    if not name:
        return ""
    s = name.lower()
    s = SUFFIX_RE.sub(" ", s)
    s = NON_ALNUM.sub("", s).strip()
    return s


def domain_of(website: Optional[str]) -> str:
    if not website:
        return ""
    try:
        netloc = urlparse(website if "://" in website else "https://" + website).netloc.lower()
        netloc = re.sub(r"^www\.", "", netloc)
        return netloc.split(":")[0]
    except Exception:
        return ""


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity 0..1 for two equal-length vectors. Returns 0 on bad input."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


# ──────────────────────────────────────────────
# Pair scoring
# ──────────────────────────────────────────────
def score_pair(a: dict, b: dict) -> float:
    """Return weighted similarity score 0..100 for two company rows."""
    # Name similarity (token_set_ratio handles word reordering)
    name_a = a.get("name") or ""
    name_b = b.get("name") or ""
    name_sim = fuzz.token_set_ratio(name_a, name_b) / 100.0

    # Domain
    dom_a = a.get("_domain") or ""
    dom_b = b.get("_domain") or ""
    domain_match = 1.0 if dom_a and dom_a == dom_b else 0.0

    # Embedding
    emb_sim = cosine(a.get("embedding_vector") or [], b.get("embedding_vector") or [])

    # Categorical matches
    ind_match = 1.0 if a.get("macro_industry") and a["macro_industry"] == b.get("macro_industry") else 0.0
    city_match = 1.0 if a.get("hq_city") and a["hq_city"] == b.get("hq_city") else 0.0
    country_match = 1.0 if a.get("hq_country") and a["hq_country"] == b.get("hq_country") else 0.0

    score = (
        WEIGHTS["name"]      * name_sim
        + WEIGHTS["domain"]    * domain_match
        + WEIGHTS["embedding"] * emb_sim
        + WEIGHTS["industry"]  * ind_match
        + WEIGHTS["city"]      * city_match
        + WEIGHTS["country"]   * country_match
    )
    return round(score * 100, 1)


# ──────────────────────────────────────────────
# Union-Find for clustering
# ──────────────────────────────────────────────
class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}
        self.scores: dict[str, int] = {}   # id -> highest score that joined it

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str, score: int = 0) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank.get(rx, 0) < self.rank.get(ry, 0):
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank.get(rx, 0) == self.rank.get(ry, 0):
            self.rank[rx] = self.rank.get(rx, 0) + 1
        # Record the strength of this merge against the loser side
        if score > self.scores.get(y, 0):
            self.scores[y] = score
        if score > self.scores.get(x, 0):
            self.scores[x] = score


# ──────────────────────────────────────────────
# DB
# ──────────────────────────────────────────────
SELECT_SQL = """
    SELECT id, name, description, macro_industry, sub_industry,
           hq_city, hq_country, website, data_quality_score,
           embedding_vector, niche_keywords
    FROM   companies_final
    WHERE  is_active = TRUE
    ORDER  BY data_quality_score DESC NULLS LAST, created_at ASC
"""

UPDATE_DUP_SQL = """
    UPDATE companies_final
    SET    duplicate_of = %(canonical_id)s,
           dedup_score  = %(score)s,
           dedup_run_id = %(run_id)s,
           updated_at   = NOW()
    WHERE  id = %(id)s
"""

UPDATE_CANONICAL_KEYWORDS_SQL = """
    UPDATE companies_final
    SET    niche_keywords = %(keywords)s::jsonb,
           dedup_run_id   = %(run_id)s,
           updated_at     = NOW()
    WHERE  id = %(id)s
"""

RESET_SQL = """
    UPDATE companies_final
    SET    duplicate_of = NULL, dedup_score = NULL, dedup_run_id = NULL,
           updated_at = NOW()
    WHERE  duplicate_of IS NOT NULL
"""


def load_companies(conn) -> list[dict]:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(SELECT_SQL)
        rows = cur.fetchall()
    for r in rows:
        r["_domain"] = domain_of(r.get("website"))
        r["_slug"] = name_slug(r.get("name"))
    return rows


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def run(threshold: float, dry_run: bool, reset: bool) -> None:
    configure_logging()
    console.print("\n[bold cyan]Entity Resolution — companies_final[/bold cyan]\n")

    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]Postgres connection failed: {e}[/red]")
        sys.exit(1)

    if reset:
        if dry_run:
            console.print("[yellow]--reset --dry-run: would clear duplicate_of on all flagged rows.[/yellow]")
            conn.close()
            return
        with conn.cursor() as cur:
            cur.execute(RESET_SQL)
            cleared = cur.rowcount
        conn.commit()
        console.print(f"[green]Reset {cleared} duplicate flags.[/green]")
        conn.close()
        return

    rows = load_companies(conn)
    console.print(f"[dim]Loaded {len(rows)} active companies.[/dim]")

    # ── Blocking ──────────────────────────────────
    blocks: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        keys: set[str] = set()
        if r["_domain"]:
            keys.add(f"d:{r['_domain']}")
        if r["_slug"]:
            keys.add(f"n:{r['_slug'][:4]}")   # first 4 chars
            keys.add(f"n:{r['_slug'][-4:]}")   # last 4 chars (catches "...Technologies")
        for k in keys:
            blocks[k].append(r)

    # Block stats
    total_pairs = sum(len(v) * (len(v) - 1) // 2 for v in blocks.values() if len(v) > 1)
    console.print(f"[dim]Built {len(blocks):,} blocks → ~{total_pairs:,} candidate pairs.[/dim]\n")

    # ── Scoring + Union-Find ──────────────────────
    uf = UnionFind()
    seen_pairs: set[tuple[str, str]] = set()
    matched = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("matches: [bold]{task.fields[m]}[/bold]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Scoring pairs...", total=len(blocks), m=0)

        for key, group in blocks.items():
            progress.update(task, advance=1, m=matched)
            if len(group) < 2:
                continue
            # All pairs within block
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    pair_id = tuple(sorted((a["id"], b["id"])))
                    if pair_id in seen_pairs:
                        continue
                    seen_pairs.add(pair_id)

                    s = score_pair(a, b)
                    if s >= threshold:
                        uf.union(a["id"], b["id"], int(s))
                        matched += 1

    console.print(f"\n[bold]Found {matched:,} duplicate pairs above threshold {threshold}.[/bold]")

    # ── Build clusters and pick canonical ─────────
    clusters: dict[str, list[dict]] = defaultdict(list)
    rows_by_id = {r["id"]: r for r in rows}
    for r in rows:
        root = uf.find(r["id"]) if r["id"] in uf.parent else r["id"]
        clusters[root].append(r)

    multi_clusters = {root: members for root, members in clusters.items() if len(members) > 1}
    console.print(f"[bold]Formed {len(multi_clusters):,} clusters of size ≥ 2.[/bold]\n")

    # Print top 10 example clusters
    sample = sorted(multi_clusters.items(), key=lambda kv: -len(kv[1]))[:10]
    if sample:
        ex_table = Table(title="Top duplicate clusters", show_header=True, header_style="bold cyan")
        ex_table.add_column("Canonical", style="green")
        ex_table.add_column("Size", justify="right")
        ex_table.add_column("Members", style="dim")
        for _, members in sample:
            members_sorted = sorted(members, key=lambda r: -(r["data_quality_score"] or 0))
            canonical = members_sorted[0]
            dups = members_sorted[1:]
            ex_table.add_row(
                f"{canonical['name']} [{canonical['_domain'] or 'no-domain'}]",
                str(len(members)),
                "  +  ".join(f"{d['name']}" for d in dups[:3])
                + (f"  +{len(dups)-3} more" if len(dups) > 3 else ""),
            )
        console.print(ex_table)
        console.print()

    if dry_run:
        console.print("[yellow]--dry-run: no writes performed.[/yellow]")
        conn.close()
        return

    # ── Apply ─────────────────────────────────────
    run_id = str(uuid.uuid4())
    total_flagged = 0
    keywords_merged = 0

    with conn.cursor() as cur:
        for root, members in multi_clusters.items():
            members_sorted = sorted(
                members, key=lambda r: -(r["data_quality_score"] or 0)
            )
            canonical = members_sorted[0]
            duplicates = members_sorted[1:]

            # Union niche_keywords into the canonical
            kw_union: list[str] = []
            seen_kw: set[str] = set()
            for m in members_sorted:
                for kw in (m.get("niche_keywords") or []):
                    if isinstance(kw, str) and kw.lower() not in seen_kw:
                        seen_kw.add(kw.lower())
                        kw_union.append(kw)
            if kw_union and kw_union != (canonical.get("niche_keywords") or []):
                cur.execute(UPDATE_CANONICAL_KEYWORDS_SQL, {
                    "id": canonical["id"],
                    "keywords": json.dumps(kw_union),
                    "run_id": run_id,
                })
                keywords_merged += 1

            # Mark each duplicate
            for dup in duplicates:
                cur.execute(UPDATE_DUP_SQL, {
                    "canonical_id": canonical["id"],
                    "score": uf.scores.get(dup["id"], int(threshold)),
                    "run_id": run_id,
                    "id": dup["id"],
                })
                total_flagged += 1

    conn.commit()
    conn.close()

    # ── Summary ───────────────────────────────────
    table = Table(title="Entity Resolution Result", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Rows examined", f"{len(rows):,}")
    table.add_row("Blocks built", f"{len(blocks):,}")
    table.add_row("Candidate pairs", f"{total_pairs:,}")
    table.add_row("Pairs matched (≥ threshold)", f"{matched:,}")
    table.add_row("Clusters (size ≥ 2)", f"{len(multi_clusters):,}")
    table.add_row("Rows flagged duplicate", f"{total_flagged:,}")
    table.add_row("Canonical rows enriched with keywords", f"{keywords_merged:,}")
    table.add_row("Run id", run_id)

    console.print()
    console.print(table)
    console.print()
    console.print("[dim]The UI's company_service filters duplicate_of IS NULL by default.[/dim]")
    console.print("[dim]Re-run scripts/index_elasticsearch.py to refresh the ES index.[/dim]\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deduplicate companies_final via entity resolution")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Match threshold 0..100 (default {DEFAULT_THRESHOLD}).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Score and report but do not write to DB.")
    parser.add_argument("--reset", action="store_true",
                        help="Clear all duplicate_of flags and exit.")
    args = parser.parse_args()

    run(threshold=args.threshold, dry_run=args.dry_run, reset=args.reset)
