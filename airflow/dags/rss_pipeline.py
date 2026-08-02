# airflow/dags/rss_pipeline.py
"""
RSS Intelligence Platform — Airflow DAG
Runs a full pipeline every 6 hours:
  fetch_rss → process_articles → semantic_vectorize → tech_dedup → graph_sync → daily_summary

Each task passes a stats dict to the next via XCom.
Failures send a Slack/log alert (configure SLACK_WEBHOOK_URL env var for Slack).
"""
from datetime import datetime, timedelta
import sys
import os
import logging

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.dates import days_ago

# ── Path setup ────────────────────────────────────────────────
PROCESSING_DIR = os.environ.get("PROCESSING_DIR", "/opt/airflow/processing")
sys.path.insert(0, PROCESSING_DIR)

logger = logging.getLogger(__name__)

# ── Default args ──────────────────────────────────────────────
default_args = {
    "owner": "rss_platform",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
}

# ── DAG definition ────────────────────────────────────────────
# Schedule: every 3 hours (was 6h). Tighter cadence gives users fresher
# data without burning the 6× API budget; the per-task execution_timeout
# still caps any single run at 2 hours.
dag = DAG(
    "rss_intelligence_pipeline",
    default_args=default_args,
    description=(
        "Full RSS Intelligence pipeline: fetch → process → embed → dedup → "
        "promote_taxonomy → graph → summary"
    ),
    schedule_interval="0 */3 * * *",
    catchup=False,
    max_active_runs=1,                  # Prevent overlap
    is_paused_upon_creation=False,      # Auto-start so users don't need to unpause
    tags=["rss", "intelligence", "nlp"],
)


# ────────────────────────────────────────────────────────────────
# Task 1: Fetch RSS feeds
# ────────────────────────────────────────────────────────────────
def fetch_rss_task(**context):
    """Fetch all RSS feeds and insert new raw articles."""
    from rss_fetcher import RSSFetcher
    fetcher = RSSFetcher()
    result = fetcher.run()

    stats = result if isinstance(result, dict) else {"fetched": result or 0}
    logger.info(f"[fetch_rss] Stats: {stats}")
    context["ti"].xcom_push(key="fetch_stats", value=stats)
    return stats


# ────────────────────────────────────────────────────────────────
# Task 2: Process articles (clean + extract technologies + NER)
# ────────────────────────────────────────────────────────────────
def process_articles_task(**context):
    """Process pending articles: clean content, extract technologies & entities."""
    from pipeline import ProcessingPipeline
    pipeline = ProcessingPipeline()
    success, fail = pipeline.run()

    stats = {"processed": success, "failed": fail}
    logger.info(f"[process_articles] Stats: {stats}")
    context["ti"].xcom_push(key="process_stats", value=stats)

    if fail > 0 and fail > success:
        raise RuntimeError(f"Too many failures: {fail} failed vs {success} succeeded")
    return stats


# ────────────────────────────────────────────────────────────────
# Task 3: Generate semantic vectors for new articles
# ────────────────────────────────────────────────────────────────
def semantic_vectorize_task(**context):
    """Generate MiniLM semantic vectors for articles and entities."""
    from semantic_vectorizer import SemanticVectorizer
    v = SemanticVectorizer()
    v.vectorize_articles(batch_size=500)
    v.vectorize_entities(batch_size=2000)

    stats = {"vectorized": "completed"}
    logger.info(f"[semantic_vectorize] {stats}")
    context["ti"].xcom_push(key="vector_stats", value=stats)
    return stats


# ────────────────────────────────────────────────────────────────
# Task 4: Deduplicate extracted technologies semantically
# ────────────────────────────────────────────────────────────────
def tech_dedup_task(**context):
    """
    Semantic deduplication: cluster extracted technology terms by embedding
    similarity and map variants to a single canonical term.
    """
    from tech_deduplicator import TechDeduplicator
    dedup = TechDeduplicator()
    stats = dedup.run()

    logger.info(f"[tech_dedup] Stats: {stats}")
    context["ti"].xcom_push(key="dedup_stats", value=stats)
    return stats


# ────────────────────────────────────────────────────────────────
# Task 4b: Promote frequently-mentioned Others-bucket techs into the
# real taxonomy. Runs AFTER tech_dedup so the candidate canonical_terms
# are stable, and BEFORE graph_sync so newly-promoted nodes are linked
# into Neo4j on this same cycle.
# ────────────────────────────────────────────────────────────────
def promote_taxonomy_task(**context):
    """
    Scan the Others bucket for canonical_terms with ≥ min_articles
    distinct article mentions and promote them to first-class taxonomy
    entries via LLM classification. See processing/taxonomy_promoter.py
    for thresholds and config.
    """
    from taxonomy_promoter import TaxonomyPromoter
    promoter = TaxonomyPromoter()
    stats = promoter.run()
    logger.info(f"[promote_taxonomy] Stats: {stats}")
    context["ti"].xcom_push(key="promote_stats", value=stats)
    return stats


# ────────────────────────────────────────────────────────────────
# Task 5: Sync to Neo4j knowledge graph
# ────────────────────────────────────────────────────────────────
def graph_sync_task(**context):
    """Sync PostgreSQL data → Neo4j knowledge graph."""
    from neo4j_manager import Neo4jManager
    from graph_builder import GraphBuilder

    neo4j = Neo4jManager()
    neo4j.connect()
    try:
        builder = GraphBuilder(neo4j)
        stats = builder.full_build()
        logger.info(f"[graph_sync] Stats: {stats}")
        context["ti"].xcom_push(key="graph_stats", value={k: v for k, v in stats.items()})
        return stats
    finally:
        neo4j.close()


# ────────────────────────────────────────────────────────────────
# Task 6: Generate daily summary via LLM and log it
# ────────────────────────────────────────────────────────────────
def daily_summary_task(**context):
    """
    Generate an LLM-powered digest of today's top technology signals
    and push it to the audit_log for retrieval by the UI.
    """
    import json
    from database import execute_query
    from chat_engine import ChatEngine

    # Collect articles from last 6 hours
    rows = execute_query(
        """
        SELECT ra.title, pa.summary, ra.published_date
        FROM processed_articles pa
        JOIN raw_articles ra ON pa.raw_article_id = ra.id
        WHERE ra.fetched_at >= NOW() - INTERVAL '7 hours'
        ORDER BY ra.published_date DESC
        LIMIT 20
        """,
        fetch=True,
    )

    if not rows:
        logger.info("[daily_summary] No new articles in last 7 hours, skipping summary.")
        return {"summary": "No new articles"}

    # Build context
    article_list = "\n".join(
        f"- {r['title']} ({str(r['published_date'])[:10]}): {(r['summary'] or '')[:200]}"
        for r in rows[:15]
    )

    prompt = f"""You are a technology intelligence analyst providing a brief digest.

Based on the following recent articles, provide:
1. **Top 3 Technologies** mentioned most this cycle
2. **Key Development** - the single most important story
3. **Signal to Watch** - one emerging trend worth monitoring

Articles:
{article_list}

Keep the digest under 200 words. Be specific, name real technologies."""

    try:
        engine = ChatEngine()
        summary = engine._call_llm(prompt) or "LLM unavailable for summary."
        engine.close()
    except Exception as e:
        summary = f"Summary generation failed: {e}"
        logger.error(f"[daily_summary] LLM error: {e}")

    # Persist to audit_log for reading from UI
    execute_query(
        """
        INSERT INTO audit_log (pipeline_stage, event_type, event_details, success)
        VALUES (%s, %s, %s, %s)
        """,
        (
            "daily_summary",
            "llm_digest",
            json.dumps({
                "summary": summary,
                "article_count": len(rows),
                "generated_at": datetime.utcnow().isoformat(),
            }),
            True,
        ),
    )

    logger.info(f"[daily_summary] Summary persisted to audit_log. Length: {len(summary)}")
    context["ti"].xcom_push(key="summary", value=summary[:500])
    return {"summary_length": len(summary), "articles_processed": len(rows)}


# ────────────────────────────────────────────────────────────────
# Define task operators
# ────────────────────────────────────────────────────────────────
start = EmptyOperator(task_id="start", dag=dag)
end = EmptyOperator(task_id="end", dag=dag)

fetch_rss = PythonOperator(
    task_id="fetch_rss_feeds",
    python_callable=fetch_rss_task,
    dag=dag,
    provide_context=True,
)

process_articles = PythonOperator(
    task_id="process_articles",
    python_callable=process_articles_task,
    dag=dag,
    provide_context=True,
)

semantic_vectorize = PythonOperator(
    task_id="semantic_vectorize",
    python_callable=semantic_vectorize_task,
    dag=dag,
    provide_context=True,
)

tech_dedup = PythonOperator(
    task_id="tech_dedup",
    python_callable=tech_dedup_task,
    dag=dag,
    provide_context=True,
)

promote_taxonomy = PythonOperator(
    task_id="promote_taxonomy",
    python_callable=promote_taxonomy_task,
    dag=dag,
    provide_context=True,
    # Promotion is best-effort; LLM errors / quota issues shouldn't fail the pipeline.
    trigger_rule="all_done",
    retries=1,
)

graph_sync = PythonOperator(
    task_id="graph_sync",
    python_callable=graph_sync_task,
    dag=dag,
    provide_context=True,
)

daily_summary = PythonOperator(
    task_id="daily_summary",
    python_callable=daily_summary_task,
    dag=dag,
    provide_context=True,
    trigger_rule="all_done",   # Run even if upstream tasks partially fail
)

# ────────────────────────────────────────────────────────────────
# Define execution order
# fetch → process → vectorize → dedup → promote_taxonomy → graph → summary
# ────────────────────────────────────────────────────────────────
(
    start
    >> fetch_rss
    >> process_articles
    >> semantic_vectorize
    >> tech_dedup
    >> promote_taxonomy
    >> graph_sync
    >> daily_summary
    >> end
)