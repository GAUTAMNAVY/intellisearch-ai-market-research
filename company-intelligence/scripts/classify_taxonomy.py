"""
Company Intelligence Platform — classify_taxonomy.py

Final classification step that:
  1. Classifies each companies_extracted row into macro + sub industry
     using the embedding classifier (cosine similarity, no API cost)
  2. Extracts and quality-filters niche keywords via TF-IDF + semantic filter
  3. Computes a final data_quality_score
  4. Generates and stores the 384-dim embedding_vector for search
  5. Inserts into companies_final (the search-ready table)

Run after extract_tier3.py is complete.

Run: python scripts/classify_taxonomy.py
     python scripts/classify_taxonomy.py --batch-size 500
     python scripts/classify_taxonomy.py --reset    (reprocess all)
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
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, MofNCompleteColumn,
)
from rich.table import Table

from config.settings import settings
from extraction.embedding_classifier import EmbeddingIndustryClassifier
from extraction.keyword_filter import KeywordQualityFilter

console = Console()
log = structlog.get_logger()

CHECKPOINT_FILE = Path(__file__).resolve().parent.parent / ".classify_checkpoint.json"
CORPUS_LIMIT    = 5000      # body_texts to build TF-IDF IDF matrix
KEYWORD_TOPN    = 25        # raw TF-IDF candidates before quality filter
DB_WRITE_BATCH  = 100       # rows to flush per commit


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
# Data quality scoring
# ──────────────────────────────────────────────
def compute_data_quality_score(ce: dict, niche_keywords: list[str]) -> int:
    """
    Compute a final data_quality_score (0–100) for companies_final.

    Higher weight on description, sub_industry, and keyword specificity.
    """
    score = 0

    name = ce.get("name") or ""
    if len(name) > 2:
        score += 15

    desc = ce.get("description") or ""
    if len(desc) >= 100:
        score += 20
    elif len(desc) >= 30:
        score += 10

    if ce.get("sub_industry"):
        score += 20

    if ce.get("hq_country"):
        score += 10

    if ce.get("employee_range"):
        score += 10

    if ce.get("founded_year"):
        score += 10

    if len(niche_keywords) >= 5:
        score += 15
    elif len(niche_keywords) >= 2:
        score += 7

    return min(score, 100)


# ──────────────────────────────────────────────
# TF-IDF keyword extraction
# ──────────────────────────────────────────────
class TfidfKeywordExtractor:
    """
    Fits a TF-IDF vectorizer on a corpus and extracts keywords per document.

    Initialised once at startup with the full corpus for global IDF.
    """

    def __init__(self, corpus: list[str]) -> None:
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._corpus = corpus
        self._fitted = False
        self._feature_names: list[str] = []

        if len(corpus) >= 2:
            try:
                self._vectorizer = TfidfVectorizer(
                    ngram_range=(2, 4),
                    max_df=0.85,
                    min_df=1,
                    stop_words="english",
                    max_features=100_000,
                )
                self._vectorizer.fit(corpus)
                self._feature_names = list(self._vectorizer.get_feature_names_out())
                self._fitted = True
            except Exception as e:
                log.warning("tfidf_fit_failed", error=str(e))

    def extract(self, text: str, top_n: int = KEYWORD_TOPN) -> list[str]:
        """Return top-N TF-IDF ngrams for a single document."""
        if not self._fitted or not text or len(text.split()) < 10:
            return []
        try:
            vec = self._vectorizer.transform([text]).toarray().flatten()
            top_idxs = vec.argsort()[::-1][:top_n]
            return [self._feature_names[i] for i in top_idxs if vec[i] > 0]
        except Exception:
            return []


# ──────────────────────────────────────────────
# DB helpers
# ──────────────────────────────────────────────
def load_pending_batch(
    conn: psycopg2.extensions.connection,
    batch_size: int,
) -> list[dict]:
    """Load companies_extracted rows pending final classification."""
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    ce.id              AS extracted_id,
                    ce.crawl_queue_id,
                    ce.name,
                    ce.description,
                    ce.macro_industry,
                    ce.sub_industry,
                    ce.employee_range,
                    ce.founded_year,
                    ce.hq_city,
                    ce.hq_country,
                    ce.hq_country_code,
                    ce.is_b2b,
                    ce.products_services,
                    ce.confidence_score,
                    ce.completeness_score,
                    ce.extraction_tier,
                    rc.final_url       AS website,
                    rc.body_text,
                    rc.word_count
                FROM companies_extracted ce
                JOIN raw_crawls rc ON rc.id = ce.raw_crawl_id
                WHERE ce.taxonomy_status = 'pending'
                  AND ce.name IS NOT NULL
                  AND length(ce.name) > 2
                ORDER BY ce.completeness_score DESC
                LIMIT %s
                """,
                (batch_size,),
            )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error("load_classify_batch_failed", error=str(e))
        conn.rollback()
        return []


def load_corpus(conn: psycopg2.extensions.connection, limit: int) -> list[str]:
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT body_text FROM raw_crawls WHERE body_text IS NOT NULL LIMIT %s",
                (limit,),
            )
            return [r[0] for r in cur.fetchall() if r[0]]
    except Exception:
        return []


def save_company_final(
    conn: psycopg2.extensions.connection,
    extracted_id: str,
    data: dict,
) -> Optional[str]:
    """
    Insert or update one row in companies_final.

    ON CONFLICT (extracted_id) DO UPDATE ensures idempotency.
    Returns the id of the saved row or None on failure.
    """
    sql = """
        INSERT INTO companies_final (
            extracted_id,
            name, description, macro_industry, sub_industry,
            taxonomy_score, niche_keywords, embedding_vector,
            employee_range, founded_year, hq_city, hq_country,
            website, is_b2b, data_quality_score,
            is_active, indexed_in_es, created_at
        ) VALUES (
            %(extracted_id)s,
            %(name)s, %(description)s, %(macro_industry)s, %(sub_industry)s,
            %(taxonomy_score)s, %(niche_keywords)s::jsonb, %(embedding_vector)s,
            %(employee_range)s, %(founded_year)s, %(hq_city)s, %(hq_country)s,
            %(website)s, %(is_b2b)s, %(data_quality_score)s,
            %(is_active)s, FALSE, NOW()
        )
        ON CONFLICT (extracted_id) DO UPDATE SET
            name               = EXCLUDED.name,
            description        = EXCLUDED.description,
            macro_industry     = EXCLUDED.macro_industry,
            sub_industry       = EXCLUDED.sub_industry,
            taxonomy_score     = EXCLUDED.taxonomy_score,
            niche_keywords     = EXCLUDED.niche_keywords,
            embedding_vector   = EXCLUDED.embedding_vector,
            employee_range     = EXCLUDED.employee_range,
            founded_year       = EXCLUDED.founded_year,
            hq_city            = EXCLUDED.hq_city,
            hq_country         = EXCLUDED.hq_country,
            website            = EXCLUDED.website,
            is_b2b             = EXCLUDED.is_b2b,
            data_quality_score = EXCLUDED.data_quality_score,
            is_active          = EXCLUDED.is_active,
            updated_at         = NOW()
        RETURNING id
    """

    description = data.get("description") or ""
    niche_kws    = data.get("niche_keywords") or []
    quality      = data.get("data_quality_score", 0)

    params = {
        "extracted_id":      extracted_id,
        "name":              (data.get("name") or "")[:500] or None,
        "description":       description[:2000] if description else None,
        "macro_industry":    data.get("macro_industry"),
        "sub_industry":      data.get("sub_industry"),
        "taxonomy_score":    data.get("taxonomy_score"),
        "niche_keywords":    json.dumps(niche_kws),
        "embedding_vector":  data.get("embedding_vector"),
        "employee_range":    data.get("employee_range"),
        "founded_year":      data.get("founded_year"),
        "hq_city":           data.get("hq_city"),
        "hq_country":        data.get("hq_country"),
        "website":           (data.get("website") or "")[:1000] or None,
        "is_b2b":            data.get("is_b2b"),
        "data_quality_score": quality,
        "is_active":         quality >= 30,    # exclude very low quality from search
    }

    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        conn.commit()
        return str(row[0]) if row else None
    except Exception as e:
        log.error("save_final_failed", extracted_id=extracted_id, error=str(e))
        conn.rollback()
        return None


def mark_taxonomy_done(
    conn: psycopg2.extensions.connection,
    extracted_ids: list[str],
    status: str = "done",
) -> None:
    """Bulk-update taxonomy_status on companies_extracted."""
    if not extracted_ids:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE companies_extracted SET taxonomy_status = %s WHERE id = ANY(%s::uuid[])",
                (status, extracted_ids),
            )
        conn.commit()
    except Exception as e:
        log.error("mark_taxonomy_done_failed", error=str(e))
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
    return {"total_processed": 0, "saved": 0, "failed": 0}


def save_checkpoint(data: dict) -> None:
    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    CHECKPOINT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option("--batch-size", default=500, show_default=True,
              help="Rows to load from DB per iteration.")
@click.option("--reset", is_flag=True, default=False,
              help="Reset taxonomy_status='pending' for all and reprocess.")
def main(batch_size: int, reset: bool) -> None:
    """Classify companies, generate keyword tags, and build companies_final."""
    configure_logging()



    console.print("\n[bold cyan]Taxonomy Classification & companies_final Builder[/bold cyan]\n")

    # ── DB connection ──────────────────────────
    try:
        conn = psycopg2.connect(settings.postgres_dsn)
    except Exception as e:
        console.print(f"[red]PostgreSQL connection failed: {e}[/red]")
        sys.exit(1)

    if reset:
        console.print("[yellow]--reset: resetting all taxonomy_status to pending...[/yellow]")
        try:
            with conn.cursor() as cur:
                cur.execute("UPDATE companies_extracted SET taxonomy_status = 'pending'")
            conn.commit()
            console.print("[yellow]Done. Reprocessing all companies.[/yellow]\n")
        except Exception as e:
            console.print(f"[red]Reset failed: {e}[/red]")
            conn.rollback()

    # ── Load models ONCE ───────────────────────
    console.print("[dim]Loading models...[/dim]")
    t_model = time.monotonic()

    try:
        sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        console.print(f"  [green]✓[/green] all-MiniLM-L6-v2 "
                      f"({round(time.monotonic() - t_model, 1)}s)")
    except Exception as e:
        console.print(f"[red]Model load failed: {e}[/red]")
        sys.exit(1)

    classifier = EmbeddingIndustryClassifier(sentence_model)
    taxonomy_count = classifier.load(conn)
    if taxonomy_count == 0:
        console.print(
            "[yellow]⚠ taxonomy_library is empty. Run build_taxonomy.py first.[/yellow]\n"
            "[yellow]  Industry classification will be skipped.[/yellow]"
        )
    else:
        console.print(f"  [green]✓[/green] {taxonomy_count} taxonomy vectors loaded")

    kw_filter = KeywordQualityFilter()

    console.print("[dim]Loading TF-IDF corpus...[/dim]")
    corpus = load_corpus(conn, CORPUS_LIMIT)
    console.print(f"  [dim]{len(corpus)} documents in TF-IDF corpus.[/dim]")

    tfidf = TfidfKeywordExtractor(corpus)
    console.print(
        f"  [{'green' if tfidf._fitted else 'yellow'}]"
        f"{'✓' if tfidf._fitted else '⚠'} TF-IDF "
        f"{'fitted' if tfidf._fitted else 'not fitted (need ≥ 2 docs)'}[/]"
    )
    console.print()

    # ── Checkpoint ────────────────────────────
    ckpt = load_checkpoint()
    total_processed = ckpt["total_processed"]
    grand_saved     = ckpt["saved"]
    grand_failed    = ckpt["failed"]
    t_grand         = time.monotonic()
    batch_num       = 0

    # ── Main loop ──────────────────────────────
    while True:
        batch = load_pending_batch(conn, batch_size)

        if not batch:
            if batch_num == 0:
                console.print("[yellow]No companies pending classification.[/yellow]")
            else:
                console.print("\n[bold green]All companies classified.[/bold green]")
            break

        batch_num += 1
        console.rule(f"[bold cyan]Batch {batch_num}[/bold cyan] — {len(batch)} companies")

        batch_saved  = 0
        batch_failed = 0
        done_extracted_ids: list[str] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("[green]{task.fields[saved]}✓[/green] [red]{task.fields[fail]}✗[/red]"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Classifying batch {batch_num}...",
                total=len(batch),
                saved=0, fail=0,
            )

            for ce in batch:
                extracted_id = str(ce["extracted_id"])
                description  = ce.get("description") or ""
                body_text    = ce.get("body_text") or ""

                # ── Industry classification ──────────
                classification = classifier.classify(
                    description or body_text[:500]
                )

                # Use classifier result if Tier 1/2 didn't assign one
                final_macro = ce.get("macro_industry") or classification["macro_industry"]
                final_sub   = ce.get("sub_industry")   or classification["sub_industry"]
                taxonomy_score = classification["similarity_score"] if classification["is_confident"] else None

                # ── TF-IDF keyword extraction ────────
                raw_kws = tfidf.extract(description or body_text)

                # ── Keyword quality filter ───────────
                classify_text = description or body_text[:500]
                filtered_kws: list[str] = []
                if raw_kws:
                    try:
                        filtered_kws = kw_filter.filter(raw_kws, classify_text, sentence_model)
                    except Exception:
                        filtered_kws = raw_kws[:10]

                # Pull niche keywords from Tier 3 if available
                products_raw = ce.get("products_services")
                if isinstance(products_raw, str):
                    try:
                        products_raw = json.loads(products_raw)
                    except Exception:
                        products_raw = []
                existing_kws = list(products_raw or [])

                # Merge: existing products_services + TF-IDF filtered keywords
                niche_keywords = list(dict.fromkeys(
                    existing_kws + filtered_kws
                ))[:15]

                # ── Embedding vector (for search) ────
                embed_text = " ".join(filter(None, [
                    ce.get("name") or "",
                    description[:500],
                    final_sub or "",
                    " ".join(niche_keywords[:5]),
                ])).strip()

                embedding_vector: Optional[list[float]] = None
                if embed_text:
                    try:
                        vec = sentence_model.encode(
                            [embed_text],
                            convert_to_numpy=True,
                            normalize_embeddings=False,
                            show_progress_bar=False,
                        )
                        embedding_vector = vec[0].tolist()
                    except Exception:
                        pass

                # ── Data quality score ───────────────
                quality = compute_data_quality_score(ce, niche_keywords)

                # ── Build final record ───────────────
                record = {
                    "name":              ce.get("name"),
                    "description":       description,
                    "macro_industry":    final_macro,
                    "sub_industry":      final_sub,
                    "taxonomy_score":    taxonomy_score,
                    "niche_keywords":    niche_keywords,
                    "embedding_vector":  embedding_vector,
                    "employee_range":    ce.get("employee_range"),
                    "founded_year":      ce.get("founded_year"),
                    "hq_city":           ce.get("hq_city"),
                    "hq_country":        ce.get("hq_country"),
                    "website":           ce.get("website"),
                    "is_b2b":            ce.get("is_b2b"),
                    "data_quality_score": quality,
                }

                saved_id = save_company_final(conn, extracted_id, record)

                if saved_id:
                    batch_saved += 1
                    done_extracted_ids.append(extracted_id)
                else:
                    batch_failed += 1

                # Periodic taxonomy status flush
                if len(done_extracted_ids) >= DB_WRITE_BATCH:
                    mark_taxonomy_done(conn, done_extracted_ids)
                    done_extracted_ids.clear()

                progress.update(task, advance=1, saved=batch_saved, fail=batch_failed)

        # Flush remaining
        if done_extracted_ids:
            mark_taxonomy_done(conn, done_extracted_ids)

        console.print(
            f"  Batch {batch_num}: [green]{batch_saved} saved[/green]  "
            f"[red]{batch_failed} failed[/red]"
        )

        total_processed += len(batch)
        grand_saved     += batch_saved
        grand_failed    += batch_failed

        ckpt.update({
            "total_processed": total_processed,
            "saved":           grand_saved,
            "failed":          grand_failed,
        })
        save_checkpoint(ckpt)

    grand_elapsed = round(time.monotonic() - t_grand, 1)
    conn.close()

    # ── Summary ───────────────────────────────
    console.print()
    table = Table(title="Taxonomy Classification Summary", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Total companies processed",    str(total_processed))
    table.add_row("[green]Saved to companies_final[/green]", str(grand_saved))
    table.add_row("[red]Failed[/red]",            str(grand_failed))
    table.add_row("Total time",                   f"{grand_elapsed}s")
    table.add_row(
        "Throughput",
        f"{round(total_processed / max(grand_elapsed, 1), 1)} companies/s",
    )
    console.print(table)
    console.print()
    console.print("[bold green]✓ companies_final populated and ready to index.[/bold green]")
    console.print()
    console.print("[bold]Next step: index into Elasticsearch[/bold]")
    console.print("  Run: [cyan]python scripts/index_elasticsearch.py[/cyan]")
    console.print()
    console.print("[dim]Breakdown: SELECT macro_industry, COUNT(*), AVG(data_quality_score)::int "
                  "FROM companies_final GROUP BY macro_industry ORDER BY count DESC;[/dim]")

    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()


if __name__ == "__main__":
    main()
