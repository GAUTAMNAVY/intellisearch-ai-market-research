# processing/pipeline.py
import logging
from typing import List, Dict, Optional
import os
from dotenv import load_dotenv
load_dotenv(override=True)  # override=True ensures .env always wins over stale system env vars

from datetime import datetime, timedelta
from database import execute_query, log_audit_event, load_config
from content_cleaner import ContentCleaner
from technology_extractor import TechnologyExtractor, _usage_tracker
import time

logger = logging.getLogger(__name__)


class ProcessingPipeline:
    """
    Main article processing pipeline.

    On startup (__init__) this class runs two self-healing checks:

    1. Others taxonomy bucket
       If the 'Others / Others / Others' row is missing from the taxonomy
       table (e.g. fresh DB, or taxonomy table was truncated and reloaded),
       it is created automatically.  This ensures that novel technologies
       extracted by the LLM always have somewhere to land.

    2. Embedding model tracking (handled by SemanticVectorizer)
       The pipeline itself doesn't call SemanticVectorizer, but
       process_article → TechnologyExtractor → TaxonomyVectorCache shares
       the same configured model.  When semantic_vectorizer.py is run
       separately, it auto-detects model changes and clears stale vectors.
    """

    def __init__(self):
        self.config = load_config()
        self.cleaner = ContentCleaner()

        # Ensure platform is ready before processing starts
        self._bootstrap_taxonomy_others()

        self.extractor = TechnologyExtractor()
        self.batch_size = self.config['processing']['batch_size']

    # ── Bootstrap helpers ─────────────────────────────────────────────────────

    def _bootstrap_taxonomy_others(self) -> None:
        """
        Ensure the 'Others / Others / Others' taxonomy bucket exists.

        This is idempotent — safe to call every time the pipeline starts.
        The row is created at most once; subsequent calls are cheap SELECTs.

        Why here and not only in TechnologyExtractor?
        TechnologyExtractor creates the bucket lazily (on first unmapped tech).
        Doing it here at pipeline startup means the 'Others' category is
        immediately visible in the UI taxonomy tree even before any novel
        technologies are encountered.
        """
        ext_cfg = self.config.get('extraction', {})
        l1 = ext_cfg.get('others_taxonomy_level1', 'Others')
        l2 = ext_cfg.get('others_taxonomy_level2', 'Others')
        l3 = ext_cfg.get('others_taxonomy_level3', 'Others')

        try:
            rows = execute_query(
                "SELECT id FROM taxonomy "
                "WHERE LOWER(level1)=%s AND LOWER(level2)=%s AND LOWER(level3)=%s",
                (l1.lower(), l2.lower(), l3.lower()),
                fetch=True,
            )
            if rows:
                logger.debug(
                    f"'Others' taxonomy bucket already exists (id={rows[0]['id']})."
                )
                return

            result = execute_query(
                "INSERT INTO taxonomy (level1, level2, level3) "
                "VALUES (%s, %s, %s) RETURNING id",
                (l1, l2, l3),
                fetch=True,
            )
            if result:
                logger.info(
                    f"Created 'Others' taxonomy bucket "
                    f"({l1} → {l2} → {l3}, id={result[0]['id']}). "
                    "Unmapped technologies will be routed here."
                )
            else:
                logger.error("Failed to create 'Others' taxonomy bucket.")

        except Exception as e:
            # Non-fatal: TechnologyExtractor will retry lazily
            logger.warning(
                f"Could not bootstrap 'Others' taxonomy bucket: {e}. "
                "It will be created on first unmapped technology extraction."
            )

    # ── Article querying ──────────────────────────────────────────────────────

    def get_unprocessed_articles(self, limit: int = None) -> List[Dict]:
        """Get articles that haven't been processed yet."""
        if not limit:
            limit = self.config['extraction']['max_articles_per_run']

        return execute_query(
            """
            SELECT id, title, raw_content, published_date
            FROM raw_articles
            WHERE processing_status = 'pending'
            ORDER BY published_date DESC
            LIMIT %s
            """,
            (limit,),
            fetch=True,
        )

    # ── Single article processor ──────────────────────────────────────────────

    def process_article(self, article: Dict) -> bool:
        """
        Process a single article through the full pipeline:
          clean → save processed → extract technologies + entities → mark done.

        Returns True on success, False on error.
        """
        article_id = article['id']

        try:
            # Step 1: Clean content
            clean_text, summary = self.cleaner.clean_content(
                article['raw_content'],
                article['title'],
            )
            word_count = self.cleaner.calculate_word_count(clean_text)

            # Step 2: Save processed article (upsert)
            result = execute_query(
                """
                INSERT INTO processed_articles
                    (raw_article_id, clean_text, summary, word_count, language)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (raw_article_id) DO UPDATE SET
                    clean_text = EXCLUDED.clean_text,
                    summary    = EXCLUDED.summary,
                    word_count = EXCLUDED.word_count,
                    language   = EXCLUDED.language
                RETURNING id
                """,
                (article_id, clean_text, summary, word_count, 'en'),
                fetch=True,
            )
            processed_id = result[0]['id'] if result else None

            if not processed_id:
                logger.error(f"Failed to save processed article {article_id}")
                return False

            # Step 3: Unified extraction — 1 LLM call for technologies + entities
            tech_count, entity_count = self.extractor.extract_technologies_from_text(
                clean_text, processed_id
            )

            # Step 4: Mark article as processed
            execute_query(
                "UPDATE raw_articles SET processing_status = 'processed' WHERE id = %s",
                (article_id,),
            )

            logger.info(
                f"Article {article_id}: {tech_count} technologies, "
                f"{entity_count} entities extracted."
            )
            return True

        except Exception as e:
            logger.error(f"Error processing article {article_id}: {e}")
            execute_query(
                "UPDATE raw_articles "
                "SET processing_status = 'error', error_message = %s "
                "WHERE id = %s",
                (str(e), article_id),
            )
            return False

    # ── Main run loop ─────────────────────────────────────────────────────────

    def run(self) -> tuple:
        """
        Run the main processing pipeline until no more pending articles remain.

        Returns (total_success, total_fail).
        """
        logger.info("Starting processing pipeline")
        total_success = 0
        total_fail = 0

        while True:
            articles = self.get_unprocessed_articles()

            if not articles:
                logger.info("No more pending articles found.")
                break

            batch_count = len(articles)
            logger.info(f"Processing batch of {batch_count} articles...")
            batch_success = 0
            batch_fail = 0

            for i, article in enumerate(articles, 1):
                logger.info(
                    f"  [{i}/{batch_count}] Article ID {article['id']}"
                )

                t0 = time.time()
                if self.process_article(article):
                    batch_success += 1
                else:
                    batch_fail += 1

                # Dynamic rate limiting — only sleep when the API call was very
                # fast (< 1s), which means we may be bursting too quickly.
                # OpenAI gpt-4o-mini allows 200,000 TPM on paid accounts so we
                # don't need the fixed 5s + 15s cooldowns that were tuned for
                # Groq's free tier (6,000 TPM). A 1s floor is enough to be
                # polite without wasting minutes per run.
                elapsed = time.time() - t0
                if elapsed < 1.0:
                    time.sleep(1.0 - elapsed)

            total_success += batch_success
            total_fail += batch_fail
            logger.info(
                f"Batch done: {batch_success} ok, {batch_fail} failed."
            )

        log_audit_event(
            stage="processing",
            event_type="pipeline_complete",
            details={
                "total_processed": total_success + total_fail,
                "successful": total_success,
                "failed": total_fail,
                "batch_size": self.batch_size,
            },
            success=True,
        )

        logger.info(
            f"Pipeline complete: {total_success} successful, {total_fail} failed."
        )

        # Print full token usage + cost summary for this run
        _usage_tracker.summary()

        return total_success, total_fail


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="pipeline")
    pipeline = ProcessingPipeline()
    pipeline.run()