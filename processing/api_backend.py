import logging
import sys
import os
import re
import html as _html
from dotenv import load_dotenv

# ── PyTorch compatibility shim ─────────────────────────────────────────────
# Some PyTorch / torchvision version combos remove or rename
# torch.utils._pytree.register_pytree_node, which sentence-transformers
# relies on.  Patch the attribute back in before any torch import so the
# API server starts cleanly regardless of the installed versions.
try:
    import torch.utils._pytree as _pt
    if not hasattr(_pt, 'register_pytree_node'):
        _pt.register_pytree_node = lambda *a, **kw: None
except Exception:
    pass  # torch not yet installed — will surface naturally on first request
# ──────────────────────────────────────────────────────────────────────────

# Load .env variables — override=True ensures .env always wins over stale system env vars
load_dotenv(override=True)

# Ensure processing directory is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, Header, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from contextlib import asynccontextmanager
from fastapi.responses import HTMLResponse, Response

logger = logging.getLogger(__name__)

# Lazy-initialized singletons
_engine = None
_trend = None


# ── Lightweight LLM caller (no vector-store / qdrant dependency) ───────────────
# Mirrors chat_engine.ChatEngine._call_llm but is importable without qdrant_client.
# Used by the AI-summary endpoint so a missing Qdrant install doesn't block it.

def _llm_call(prompt: str, max_tokens: int = 1024) -> Optional[str]:
    """
    Call the configured LLM provider directly, without the full RAG stack.
    Reads provider / keys from config + env vars — same sources as ChatEngine.
    Falls back through Groq → OpenAI → Anthropic until one succeeds.
    Returns the generated text or None on failure.
    """
    import requests as _req
    try:
        from database import load_config as _load_cfg
        cfg = _load_cfg()
    except Exception:
        cfg = {}

    rag = cfg.get('rag', {})
    provider = rag.get('llm_provider', 'openai')
    temperature = float(rag.get('temperature', 0.3))

    groq_key    = os.getenv('GROQ_API_KEY', '') or rag.get('groq_api_key', '')
    openai_key  = os.getenv('OPENAI_API_KEY', '')
    anthropic_key = os.getenv('ANTHROPIC_API_KEY', '')

    def _groq(p: str) -> Optional[str]:
        if not groq_key:
            return None
        model = rag.get('groq_model', 'llama-3.1-8b-instant')
        try:
            r = _req.post(
                'https://api.groq.com/openai/v1/chat/completions',
                headers={'Authorization': f'Bearer {groq_key}', 'Content-Type': 'application/json'},
                json={'model': model, 'messages': [{'role': 'user', 'content': p}],
                      'temperature': temperature, 'max_tokens': max_tokens},
                timeout=90,
            )
            if not r.ok:
                logger.warning(f"Groq HTTP {r.status_code}: {r.text[:200]}")
                return None
            return r.json()['choices'][0]['message']['content']
        except Exception as e:
            logger.warning(f"Groq call failed: {e}")
            return None

    def _openai(p: str) -> Optional[str]:
        if not openai_key:
            return None
        model = rag.get('model_name', 'gpt-4o-mini')
        if 'gpt' not in model:
            model = 'gpt-4o-mini'
        try:
            r = _req.post(
                'https://api.openai.com/v1/chat/completions',
                headers={'Authorization': f'Bearer {openai_key}', 'Content-Type': 'application/json'},
                json={'model': model, 'messages': [{'role': 'user', 'content': p}],
                      'temperature': temperature, 'max_tokens': max_tokens},
                timeout=90,
            )
            r.raise_for_status()
            return r.json()['choices'][0]['message']['content']
        except Exception as e:
            logger.warning(f"OpenAI call failed: {e}")
            return None

    def _anthropic(p: str) -> Optional[str]:
        if not anthropic_key:
            return None
        model = rag.get('model_name', 'claude-3-haiku-20240307')
        if 'claude' not in model:
            model = 'claude-3-haiku-20240307'
        try:
            r = _req.post(
                'https://api.anthropic.com/v1/messages',
                headers={'x-api-key': anthropic_key, 'anthropic-version': '2023-06-01',
                         'Content-Type': 'application/json'},
                json={'model': model, 'max_tokens': max_tokens,
                      'messages': [{'role': 'user', 'content': p}],
                      'temperature': temperature},
                timeout=90,
            )
            r.raise_for_status()
            return r.json()['content'][0]['text']
        except Exception as e:
            logger.warning(f"Anthropic call failed: {e}")
            return None

    # Route by configured provider first, then fall back
    ordered = {'groq': _groq, 'openai': _openai, 'anthropic': _anthropic}
    callers = [ordered.get(provider)]  # primary
    for k, fn in ordered.items():       # fallbacks
        if k != provider:
            callers.append(fn)

    for caller in callers:
        if caller is None:
            continue
        result = caller(prompt)
        if result:
            return result.strip()

    logger.error("All LLM providers failed or are unconfigured.")
    return None


def _get_engine():
    global _engine
    if _engine is None:
        from chat_engine import ChatEngine
        _engine = ChatEngine()
    return _engine


def _get_trend():
    global _trend
    if _trend is None:
        from trend_analyzer import TrendAnalyzer
        _trend = TrendAnalyzer()
    return _trend


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RSS Intelligence API starting up")
    # Ensure Feed Reader DB schema exists on startup (idempotent)
    try:
        from database import get_db_connection
        _conn = get_db_connection()
        try:
            with _conn.cursor() as _cur:
                _cur.execute("""
                    ALTER TABLE raw_articles
                        ADD COLUMN IF NOT EXISTS is_read       BOOLEAN NOT NULL DEFAULT FALSE,
                        ADD COLUMN IF NOT EXISTS is_bookmarked BOOLEAN NOT NULL DEFAULT FALSE
                """)
                _cur.execute("""
                    CREATE TABLE IF NOT EXISTS feed_subscriptions (
                        id                     SERIAL PRIMARY KEY,
                        feed_url               TEXT NOT NULL UNIQUE,
                        name                   TEXT,
                        category               TEXT,
                        refresh_interval_hours INTEGER NOT NULL DEFAULT 4,
                        last_fetched_at        TIMESTAMPTZ,
                        created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """)

                # ── Extraction-layer migration (canonical_term + body_verified) ──
                # Added 2026-05: makes company-profile queries safe to reference
                # these columns even before the extractor has run.  All ADD
                # COLUMN / CREATE INDEX statements are idempotent (IF NOT EXISTS).
                _cur.execute("""
                    ALTER TABLE extracted_technologies
                        ADD COLUMN IF NOT EXISTS canonical_term VARCHAR(255),
                        ADD COLUMN IF NOT EXISTS body_verified  BOOLEAN DEFAULT TRUE
                """)
                _cur.execute("""
                    ALTER TABLE extracted_entities
                        ADD COLUMN IF NOT EXISTS body_verified  BOOLEAN DEFAULT TRUE,
                        ADD COLUMN IF NOT EXISTS mention_count  INTEGER DEFAULT 1
                """)
                _cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_extracted_tech_canonical
                        ON extracted_technologies(canonical_term)
                """)
                _cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_extracted_tech_body_verified
                        ON extracted_technologies(body_verified)
                """)
                _cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_extracted_entities_body_verified
                        ON extracted_entities(body_verified)
                """)

                _conn.commit()
            logger.info("Feed Reader + extraction-layer schema migration OK")
        finally:
            _conn.close()
    except Exception as _exc:
        logger.warning(f"Feed Reader schema migration skipped (DB not ready yet): {_exc}")
    yield
    # Cleanup
    global _engine
    if _engine:
        _engine.close()
        _engine = None
    logger.info("RSS Intelligence API shut down")


app = FastAPI(
    title="RSS Intelligence Platform",
    description="RAG-powered intelligence system for technology trend analysis",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static assets (images, etc.) ───────────────────────────────
# Mount /assets so HTML files can reference <img src="/assets/logo.png">
_UI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "UI")
_ASSETS_DIR = os.path.join(_UI_DIR, "assets")
if os.path.isdir(_ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=_ASSETS_DIR), name="assets")


# ── Request / Response Models ──────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=12, ge=1, le=30)
    # When `conversation_id` is provided, server-side conversation memory
    # (Redis + Postgres) is used and history is fetched from there. This is
    # the production path. The legacy `history` field is kept for backward
    # compatibility — used only when conversation_id is absent.
    conversation_id: Optional[str] = None
    history: Optional[List[Dict[str, str]]] = None


class NewConversationRequest(BaseModel):
    title: Optional[str] = None


class RenameConversationRequest(BaseModel):
    title: str


class TrendRequest(BaseModel):
    technology: str
    window_days: int = Field(default=90, ge=7, le=365)

class ForecastRequest(BaseModel):
    technology: str
    forecast_weeks: int = Field(default=4, ge=1, le=12)


# ── Endpoints ──────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "2.0.0"}


@app.get("/stats")
async def platform_stats():
    """Platform statistics from both PostgreSQL and Neo4j."""
    try:
        from database import get_db_connection
        from psycopg2 import sql as _sql

        stats: Dict = {}
        conn = None
        try:
            conn = get_db_connection()
            with conn.cursor() as cur:
                for table, label in [
                    ('raw_articles', 'total_articles'),
                    ('processed_articles', 'processed_articles'),
                    ('extracted_technologies', 'technology_extractions'),
                    ('extracted_entities', 'entity_extractions'),
                    ('article_semantic_vectors', 'article_vectors'),
                ]:
                    try:
                        # Use psycopg2.sql.Identifier so the table name is
                        # safely quoted (no f-string SQL construction).
                        cur.execute(
                            _sql.SQL("SELECT COUNT(*) FROM {}").format(
                                _sql.Identifier(table)
                            )
                        )
                        stats[label] = cur.fetchone()[0]
                    except Exception:
                        # Roll back the aborted sub-transaction so the
                        # remaining COUNT queries can still run.
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                        stats[label] = 'N/A'
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        # Neo4j stats (optional)
        neo4j = None
        try:
            from neo4j_manager import Neo4jManager
            neo4j = Neo4jManager()
            neo4j.connect()
            stats['graph_nodes'] = neo4j.get_node_count()
            stats['graph_relationships'] = neo4j.get_relationship_count()
        except Exception:
            stats['graph_nodes'] = 'N/A'
            stats['graph_relationships'] = 'N/A'
        finally:
            if neo4j is not None:
                try:
                    neo4j.close()
                except Exception:
                    pass

        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
async def query(
    req: QueryRequest,
    background_tasks: BackgroundTasks,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    """
    Main RAG query endpoint.

    Two modes:
      • Stateful (preferred): client sends `conversation_id`. The server
        loads turns from Redis (hot) → Postgres (fallback), runs RAG with
        that context, and persists both the user turn and the assistant
        response to the store. Long conversations get auto-summarized.
      • Legacy: client sends `history` directly. Used as a fallback when
        no conversation_id is present (e.g. anonymous dashboard quick-ask).
    """
    try:
        engine = _get_engine()
        user_id = x_user_id or "anon"
        conv_id = req.conversation_id

        # Load history from the conversation store when available
        history = req.history
        if conv_id:
            try:
                from conversation_store import get_store
                store = get_store()
                recent, summary = store.get_context(conv_id, user_id)
                if recent:
                    history = recent
                # Prefix the summary as a synthetic "assistant" memory turn
                # so the LLM treats it as background context
                if summary:
                    history = [
                        {"role": "assistant", "content": f"[Earlier conversation summary]: {summary}"}
                    ] + (history or [])
            except Exception as e:
                logger.warning(f"Conversation store read failed: {e}")

        # Persist the user turn BEFORE the LLM call so it's not lost on error
        if conv_id:
            try:
                from conversation_store import get_store
                get_store().append_turn(conv_id, user_id, "user", req.question)
            except Exception as e:
                logger.warning(f"Conversation store write (user turn) failed: {e}")

        result = engine.ask(req.question, top_k=req.top_k, history=history)

        # Persist the assistant turn
        if conv_id and isinstance(result, dict) and result.get("answer"):
            try:
                from conversation_store import get_store
                store = get_store()
                store.append_turn(
                    conv_id, user_id, "assistant",
                    result["answer"],
                    intent=result.get("intent"),
                    sources=result.get("sources"),
                )
                # Trigger background summarization for long conversations
                background_tasks.add_task(_summarize_if_needed, conv_id)
            except Exception as e:
                logger.warning(f"Conversation store write (assistant turn) failed: {e}")

        # Include conversation_id in response so the client can confirm
        if conv_id and isinstance(result, dict):
            result["conversation_id"] = conv_id

        return result
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Background summarization helper ────────────────────────────

def _summarize_if_needed(conv_id: str) -> None:
    """
    Triggered by BackgroundTasks after each assistant turn. Calls the
    conversation store's maybe_summarize which checks the threshold
    internally and is a no-op if the conversation is short.
    """
    try:
        from conversation_store import get_store
        store = get_store()
        store.maybe_summarize(conv_id, llm_call_fn=_llm_call)
    except Exception as e:
        logger.warning(f"Background summarization failed for {conv_id}: {e}")


# ══════════════════════════════════════════════════════════════════
#  Conversation management endpoints
# ══════════════════════════════════════════════════════════════════

@app.post("/chat/conversations")
async def create_chat_conversation(
    req: NewConversationRequest,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    """Create a new chat conversation and return its ID."""
    try:
        from conversation_store import get_store
        user_id = x_user_id or "anon"
        conv_id = get_store().create_conversation(user_id, req.title)
        return {"id": conv_id, "user_id": user_id}
    except Exception as e:
        logger.error(f"create_conversation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat/conversations")
async def list_chat_conversations(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    limit: int = 50,
):
    """List the user's conversations newest-first."""
    try:
        from conversation_store import get_store
        user_id = x_user_id or "anon"
        items = get_store().list_conversations(user_id, limit=limit)
        return {"conversations": items, "user_id": user_id}
    except Exception as e:
        logger.error(f"list_conversations failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat/conversations/{conv_id}")
async def get_chat_conversation(
    conv_id: str,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    """Fetch a conversation and all its messages."""
    try:
        from conversation_store import get_store
        user_id = x_user_id or "anon"
        conv = get_store().get_conversation(conv_id, user_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conv
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"get_conversation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/chat/conversations/{conv_id}")
async def delete_chat_conversation(
    conv_id: str,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    """Permanently delete a conversation and all its messages."""
    try:
        from conversation_store import get_store
        user_id = x_user_id or "anon"
        ok = get_store().delete_conversation(conv_id, user_id)
        return {"ok": ok}
    except Exception as e:
        logger.error(f"delete_conversation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.patch("/chat/conversations/{conv_id}")
async def rename_chat_conversation(
    conv_id: str,
    req: RenameConversationRequest,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    """Rename a conversation."""
    try:
        from conversation_store import get_store
        user_id = x_user_id or "anon"
        ok = get_store().rename_conversation(conv_id, user_id, req.title)
        return {"ok": ok}
    except Exception as e:
        logger.error(f"rename_conversation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/status")
async def platform_status():
    """
    Lightweight readiness check for each subsystem.
    Returns HTTP 200 with a per-component status dict so the UI can
    surface actionable diagnostics without digging through server logs.
    """
    import os as _os

    status: Dict = {
        "api": "ok",
        "postgres": "unknown",
        "qdrant": "unknown",
        "neo4j": "unknown",
        "openai_key": "missing",
        "groq_key": "missing",
        "vector_count": 0,
    }

    # ── PostgreSQL ──────────────────────────────────────────────
    try:
        from database import get_db_connection
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM raw_articles")
            status["postgres"] = f"ok ({cur.fetchone()[0]} articles)"
        conn.close()
    except Exception as exc:
        status["postgres"] = f"error: {exc}"

    # ── Qdrant ──────────────────────────────────────────────────
    try:
        from qdrant_client import QdrantClient
        from database import load_config
        cfg = load_config()
        qcfg = cfg.get("qdrant", {})
        qhost = _os.getenv("QDRANT_HOST", "localhost")
        qport = int(_os.getenv("QDRANT_PORT") or qcfg.get("port", 6333))
        # check_compatibility=False: we use only the stable API surface
        # (count / get_collection / upsert) which works across major versions.
        try:
            qc = QdrantClient(
                host=qhost, port=qport, timeout=5, check_compatibility=False
            )
        except TypeError:
            qc = QdrantClient(host=qhost, port=qport, timeout=5)
        col = qcfg.get("article_collection", "article_vectors")
        # Verify collection exists, then use exact count (stable across versions).
        qc.get_collection(col)  # raises if missing
        try:
            res = qc.count(collection_name=col, exact=True)
            cnt = int(getattr(res, "count", 0) or 0)
        except Exception:
            info = qc.get_collection(col)
            cnt = int(info.points_count or 0)
        status["qdrant"] = f"ok ({cnt} vectors)"
        status["vector_count"] = cnt
        if cnt == 0:
            status["qdrant"] = "ok but EMPTY — run semantic_vectorizer.py first"
    except Exception as exc:
        status["qdrant"] = f"error: {exc}"

    # ── Neo4j ───────────────────────────────────────────────────
    try:
        from neo4j_manager import Neo4jManager
        nm = Neo4jManager()
        nm.connect()
        rows = nm.execute_query("MATCH (n) RETURN count(n) AS cnt LIMIT 1")
        cnt = rows[0]["cnt"] if rows else 0
        nm.close()
        status["neo4j"] = f"ok ({cnt} nodes)"
    except Exception as exc:
        status["neo4j"] = f"unavailable (graph enrichment disabled): {exc}"

    # ── API Keys ────────────────────────────────────────────────
    if _os.getenv("OPENAI_API_KEY", "").startswith("sk-"):
        status["openai_key"] = "configured"
    if _os.getenv("GROQ_API_KEY", "").startswith("gsk_"):
        status["groq_key"] = "configured"

    return status




@app.post("/trends")
async def trends(req: TrendRequest):
    """Get technology trend analysis."""
    try:
        analyzer = _get_trend()
        result = analyzer.get_technology_trend(req.technology, req.window_days)

        # ── Frontend-compatibility aliases ────────────────────────
        # The frontend JS looks for weekly_counts / time_series / counts
        # and trend_direction; the analyzer returns 'timeline' and 'trend'.
        # Add aliases so both old and new consumers work unchanged.
        timeline = result.get('timeline', [])
        result['weekly_counts']   = timeline   # primary alias the UI uses
        result['time_series']     = timeline   # secondary alias
        result['trend_direction'] = result.get('trend', 'stable')

        return result
    except Exception as e:
        logger.error(f"Trend error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/forecast")
async def forecast(req: ForecastRequest):
    """Forecast a technology trend."""
    try:
        from datetime import datetime as _dt, timedelta as _td

        analyzer = _get_trend()
        result = analyzer.forecast_trend(req.technology, req.forecast_weeks)

        if 'error' in result:
            return result

        # ── Rebuild historical timeline from the trend call ───────
        # forecast_trend() calls get_technology_trend() internally but
        # doesn't expose the timeline in its return value.  Re-fetch it
        # (cheap cached-query) so we can build the chart.
        trend_data = analyzer.get_technology_trend(req.technology, window_days=120)
        timeline   = trend_data.get('timeline', [])

        # historical: Prophet-style {ds, yhat} so the chart can reuse
        # the same field names for both historical and forecast segments
        historical = [
            {'ds': t['week'], 'yhat': float(t['count']), 'y': float(t['count'])}
            for t in timeline
        ]

        # ── Generate date labels for forecast weeks ───────────────
        # Start from the Monday immediately after the last historical week
        if timeline:
            try:
                last_date = _dt.strptime(timeline[-1]['week'], '%Y-%m-%d')
            except ValueError:
                last_date = _dt.today()
        else:
            last_date = _dt.today()

        predicted = result.get('predicted_weekly', [])
        ci        = result.get('confidence_intervals', [])

        forecast_pts = []
        for i, val in enumerate(predicted):
            week_date = last_date + _td(weeks=i + 1)
            ci_row    = ci[i] if i < len(ci) else {}
            forecast_pts.append({
                'ds'          : week_date.strftime('%Y-%m-%d'),
                'yhat'        : val,
                'yhat_lower'  : ci_row.get('lower', 0),
                'yhat_upper'  : ci_row.get('upper', val * 2),
                # flat aliases so the frontend fallback lookup also works
                'value'       : val,
                'lower'       : ci_row.get('lower', 0),
                'upper'       : ci_row.get('upper', val * 2),
            })

        # Attach to response (additive — no existing fields removed)
        result['historical'] = historical
        result['forecast']   = forecast_pts
        result['history']    = historical   # secondary alias

        return result
    except Exception as e:
        logger.error(f"Forecast error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/emerging-signals")
async def emerging_signals(lookback_days: int = 30, baseline_days: int = 90):
    """Detect emerging technology signals."""
    try:
        analyzer = _get_trend()
        signals = analyzer.detect_emerging_signals(lookback_days, baseline_days)
        return {"signals": signals, "count": len(signals)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/entity/{name}/analysis")
async def entity_analysis(name: str):
    """Deep-dive analysis for a company or technology."""
    try:
        engine = _get_engine()
        retriever = engine.retriever

        company_ctx = retriever.get_company_context(name)
        tech_ctx = retriever.get_technology_context(name)

        analyzer = _get_trend()
        trend = analyzer.get_technology_trend(name)

        return {
            'entity': name,
            'as_company': company_ctx,
            'as_technology': tech_ctx,
            'trend': trend,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cooccurrence")
async def topic_cooccurrence(days: int = 60, min_cooccurrence: int = 3):
    """Find technology pairs frequently mentioned together."""
    try:
        analyzer = _get_trend()
        pairs = analyzer.detect_topic_cooccurrence(days, min_cooccurrence)
        return {"pairs": pairs, "count": len(pairs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cooccurrence/articles")
async def cooccurrence_articles(tech1: str, tech2: str, limit: int = 15):
    """
    Return articles that mention BOTH technologies (drill-down for the
    co-occurrence UI). Joins extracted_technologies twice on the same
    article and filters out hallucinated rows.
    """
    try:
        from database import execute_query
        rows = execute_query(
            """
            SELECT
                ra.id,
                ra.title,
                ra.article_url AS url,
                ra.published_date,
                pa.summary
            FROM extracted_technologies e1
            JOIN extracted_technologies e2
                ON e1.article_id = e2.article_id
               AND e1.id < e2.id
            JOIN processed_articles pa ON e1.article_id = pa.id
            JOIN raw_articles ra        ON pa.raw_article_id = ra.id
            WHERE LOWER(e1.original_term) = LOWER(%s)
              AND LOWER(e2.original_term) = LOWER(%s)
              AND COALESCE(e1.body_verified, TRUE) = TRUE
              AND COALESCE(e2.body_verified, TRUE) = TRUE
            ORDER BY ra.published_date DESC NULLS LAST
            LIMIT %s
            """,
            (tech1, tech2, limit),
            fetch=True,
        )
        # Also try the reverse order (e1=tech2, e2=tech1) and merge
        # — the e1.id < e2.id constraint means order matters here.
        if not rows:
            rows = execute_query(
                """
                SELECT
                    ra.id,
                    ra.title,
                    ra.article_url AS url,
                    ra.published_date,
                    pa.summary
                FROM extracted_technologies e1
                JOIN extracted_technologies e2
                    ON e1.article_id = e2.article_id
                   AND e1.id < e2.id
                JOIN processed_articles pa ON e1.article_id = pa.id
                JOIN raw_articles ra        ON pa.raw_article_id = ra.id
                WHERE LOWER(e1.original_term) = LOWER(%s)
                  AND LOWER(e2.original_term) = LOWER(%s)
                  AND COALESCE(e1.body_verified, TRUE) = TRUE
                  AND COALESCE(e2.body_verified, TRUE) = TRUE
                ORDER BY ra.published_date DESC NULLS LAST
                LIMIT %s
                """,
                (tech2, tech1, limit),
                fetch=True,
            )
        articles = [
            {
                "id": r["id"],
                "title": r["title"] or "Untitled",
                "url": r["url"] or "",
                "published_date": str(r["published_date"] or "")[:10],
                "summary": (r["summary"] or "")[:240],
            }
            for r in (rows or [])
        ]
        return {
            "tech1": tech1,
            "tech2": tech2,
            "article_count": len(articles),
            "articles": articles,
        }
    except Exception as e:
        logger.error(f"/cooccurrence/articles error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/top-technologies")
async def top_technologies(days: int = 30, limit: int = 20):
    """Get most mentioned technologies."""
    try:
        analyzer = _get_trend()
        top = analyzer.get_top_technologies(days, limit)
        return {"technologies": top, "period_days": days}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Article preview helpers ───────────────────────────────────────
# Strips HTML, collapses whitespace, and truncates to a readable
# snippet at a word boundary. Used to give every article a non-empty
# preview even when no LLM summary has been generated yet.
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
# Boilerplate lines that some feeds prepend (cookie/subscribe notices).
_BOILERPLATE_RE = re.compile(
    r"(read more|continue reading|the post .* appeared first|"
    r"share this|subscribe|advertisement)\b.*$",
    re.IGNORECASE,
)


def _clean_snippet(text: Optional[str], max_len: int = 240) -> str:
    """Turn raw/HTML text into a clean, truncated preview snippet."""
    if not text:
        return ""
    # Drop scripts/styles wholesale before stripping the remaining tags.
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text,
                  flags=re.IGNORECASE | re.DOTALL)
    text = _TAG_RE.sub(" ", text)          # strip tags
    text = _html.unescape(text)            # &amp; → &, &#39; → '
    text = _WS_RE.sub(" ", text).strip()   # collapse whitespace
    text = _BOILERPLATE_RE.sub("", text).strip()
    if len(text) <= max_len:
        return text
    # Truncate on a word boundary, then add an ellipsis.
    cut = text[:max_len].rsplit(" ", 1)[0].rstrip(",.;:–- ")
    return f"{cut}…"


def _favicon_url(domain: str) -> str:
    """Google's favicon service — returns the site's real logo, no API key."""
    if not domain or domain == "Unknown":
        return ""
    return f"https://www.google.com/s2/favicons?domain={domain}&sz=64"


# ══════════════════════════════════════════════════════════════════
#  COMPANY LOGO RESOLVER  (server-side fetch + on-disk cache)
#
#  Why server-side: third-party logo services (unavatar, clearbit, …) are
#  rate-limited and flaky when hit directly from the browser. Here we resolve
#  each company's logo ONCE, cache the image bytes to disk, and serve every
#  later request straight from our own API — fast, reliable, no render-time
#  dependency on any third party.
#
#  Flow:  /company/{name}/logo
#     1. hit  → return cached image bytes (long browser cache too)
#     2. miss → try providers in order, validate, cache, return
#     3. none → write a short-lived negative marker, return 404 (UI shows
#               the letter-initial fallback)
# ══════════════════════════════════════════════════════════════════
_LOGO_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "logo_cache"
)
_LOGO_NEG_TTL = 7 * 24 * 3600        # re-try a "no logo" company after 7 days
_LOGO_MIN_BYTES = 256                # smaller than this ⇒ blank/placeholder pixel
# Common name→domain corrections where the naive guess would be wrong.
_LOGO_DOMAIN_OVERRIDES = {
    "amd": "amd.com",
    "intel": "intel.com",
    "nvidia": "nvidia.com",
    "broadcom": "broadcom.com",
    "tsmc": "tsmc.com",
    "sk hynix": "skhynix.com",
    "skhynix": "skhynix.com",
    "samsung": "samsung.com",
    "micron": "micron.com",
    "qualcomm": "qualcomm.com",
    "arm": "arm.com",
    "asml": "asml.com",
    "meta": "meta.com",
    "google": "google.com",
    "alphabet": "abc.xyz",
    "microsoft": "microsoft.com",
    "apple": "apple.com",
    "amazon": "amazon.com",
    "openai": "openai.com",
}
_LOGO_STOP_WORDS = {
    "inc", "corp", "corporation", "ltd", "llc", "group", "co", "company",
    "technologies", "technology", "systems", "holdings", "sa", "ag", "plc",
    "the", "limited", "gmbh",
}


def _company_domain(name: str) -> str:
    """Best-effort primary domain for a company name."""
    key = (name or "").strip().lower()
    if key in _LOGO_DOMAIN_OVERRIDES:
        return _LOGO_DOMAIN_OVERRIDES[key]
    tokens = [t for t in re.split(r"[^a-z0-9]+", key) if t and t not in _LOGO_STOP_WORDS]
    slug = "".join(tokens)
    return f"{slug}.com" if slug else ""


def _logo_cache_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_") or "_"


def _logo_providers(domain: str) -> List[str]:
    """Ordered logo sources — best quality first, reliable fallback last."""
    return [
        f"https://unavatar.io/{domain}?fallback=false",
        f"https://icons.duckduckgo.com/ip3/{domain}.ico",
        f"https://www.google.com/s2/favicons?domain={domain}&sz=128",
    ]


def _fetch_logo_bytes(domain: str):
    """Try each provider; return (content, content_type) for the first valid
    image, else None."""
    import requests as _req
    for url in _logo_providers(domain):
        try:
            r = _req.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0 (logo-resolver)"})
            ctype = r.headers.get("Content-Type", "")
            if (r.status_code == 200 and r.content
                    and len(r.content) >= _LOGO_MIN_BYTES
                    and ("image" in ctype or "icon" in ctype)):
                ext = "png"
                if "svg" in ctype:
                    ext = "svg"
                elif "x-icon" in ctype or "vnd.microsoft.icon" in ctype or url.endswith(".ico"):
                    ext = "ico"
                elif "jpeg" in ctype:
                    ext = "jpg"
                return r.content, ctype or "image/png", ext
        except Exception as e:
            logger.debug(f"[logo] provider failed {url}: {e}")
            continue
    return None


@app.get("/company/{name}/logo")
async def company_logo(name: str):
    """Resolve, cache, and serve a company's logo image. 404 when none found."""
    try:
        os.makedirs(_LOGO_CACHE_DIR, exist_ok=True)
        key = _logo_cache_key(name)

        # 1. Positive cache hit — serve the stored image.
        for ext, mime in (("png", "image/png"), ("svg", "image/svg+xml"),
                          ("ico", "image/x-icon"), ("jpg", "image/jpeg")):
            path = os.path.join(_LOGO_CACHE_DIR, f"{key}.{ext}")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    data = f.read()
                return Response(content=data, media_type=mime,
                                headers={"Cache-Control": "public, max-age=604800"})

        # 2. Negative cache — recently confirmed "no logo".
        neg = os.path.join(_LOGO_CACHE_DIR, f"{key}.miss")
        import time as _time
        if os.path.exists(neg) and (_time.time() - os.path.getmtime(neg)) < _LOGO_NEG_TTL:
            raise HTTPException(status_code=404, detail="no logo")

        # 3. Resolve from providers.
        domain = _company_domain(name)
        result = _fetch_logo_bytes(domain) if domain else None
        if not result:
            with open(neg, "w") as f:
                f.write(domain or "")
            raise HTTPException(status_code=404, detail="no logo")

        content, mime, ext = result
        with open(os.path.join(_LOGO_CACHE_DIR, f"{key}.{ext}"), "wb") as f:
            f.write(content)
        return Response(content=content, media_type=mime,
                        headers={"Cache-Control": "public, max-age=604800"})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/company/{name}/logo error: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="logo error")


@app.get("/articles/categories")
async def article_categories():
    """Real, data-driven feed categories (taxonomy level-1) with live article
    counts, for rendering the feed filter tabs. Excludes the catch-all
    'Others' bucket and any category with zero verified articles."""
    try:
        from database import execute_query
        rows = execute_query(
            """
            SELECT t.level1 AS category,
                   COUNT(DISTINCT et.article_id) AS article_count
            FROM taxonomy t
            JOIN extracted_technologies et
              ON et.technology_id = t.id
             AND COALESCE(et.body_verified, TRUE) = TRUE
            WHERE t.level1 IS NOT NULL
              AND t.level1 <> 'Others'
            GROUP BY t.level1
            HAVING COUNT(DISTINCT et.article_id) > 0
            ORDER BY article_count DESC
            """,
            fetch=True,
        )
        return {"categories": [
            {"name": r["category"], "count": r["article_count"]} for r in rows
        ]}
    except Exception as e:
        logger.error(f"Error in /articles/categories: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/articles/recent")
async def recent_articles(limit: int = 50, category: Optional[str] = None):
    """Most recent articles — ordered newest-fetched first so every pipeline
    run surfaces fresh content at the top. Each article carries a text preview,
    the source website's favicon/logo, and its taxonomy categories. Pass
    `category` to filter the feed to a single taxonomy level-1 area."""
    try:
        from database import execute_query
        import urllib.parse

        cat = (category or "").strip()
        cat = None if (not cat or cat.lower() == "all") else cat

        rows = execute_query(
            """
            WITH recent AS (
                SELECT
                    ra.id,
                    ra.title,
                    ra.article_url   AS url,
                    ra.published_date,
                    ra.fetched_at,
                    ra.feed_url,
                    ra.raw_content,
                    pa.id            AS pa_id,
                    pa.summary,
                    pa.clean_text
                FROM raw_articles ra
                LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
                WHERE ra.title IS NOT NULL
                  AND (
                        %(cat)s IS NULL
                        OR EXISTS (
                            SELECT 1
                            FROM extracted_technologies et
                            JOIN taxonomy t ON t.id = et.technology_id
                            WHERE et.article_id = pa.id
                              AND t.level1 = %(cat)s
                              AND COALESCE(et.body_verified, TRUE) = TRUE
                        )
                  )
                ORDER BY ra.fetched_at DESC NULLS LAST,
                         ra.published_date DESC NULLS LAST
                LIMIT %(limit)s
            )
            SELECT
                r.id, r.title, r.url, r.published_date, r.fetched_at,
                r.feed_url, r.raw_content, r.summary, r.clean_text,
                COALESCE(
                    ARRAY_AGG(DISTINCT t.level1)
                        FILTER (WHERE t.level1 IS NOT NULL AND t.level1 <> 'Others'),
                    ARRAY[]::text[]
                ) AS categories
            FROM recent r
            LEFT JOIN extracted_technologies et
                   ON et.article_id = r.pa_id
                  AND COALESCE(et.body_verified, TRUE) = TRUE
            LEFT JOIN taxonomy t ON t.id = et.technology_id
            GROUP BY r.id, r.title, r.url, r.published_date, r.fetched_at,
                     r.feed_url, r.raw_content, r.summary, r.clean_text
            ORDER BY r.fetched_at DESC NULLS LAST,
                     r.published_date DESC NULLS LAST
            """,
            {"cat": cat, "limit": limit},
            fetch=True,
        )
        articles = []
        for r in rows:
            # Prefer the real publisher domain (from the article URL); fall
            # back to the feed URL's host so the favicon still resolves.
            domain = "Unknown"
            for candidate in (r.get("url"), r.get("feed_url")):
                if candidate:
                    netloc = urllib.parse.urlparse(candidate).netloc.replace("www.", "")
                    if netloc:
                        domain = netloc
                        break

            # Preview fallback chain: LLM summary → cleaned body → raw HTML.
            preview = (
                _clean_snippet(r.get("summary"))
                or _clean_snippet(r.get("clean_text"))
                or _clean_snippet(r.get("raw_content"))
            )

            articles.append({
                "id": r["id"],
                "title": r["title"],
                "url": r["url"] or "",
                "published_date": str(r["published_date"] or "")[:19],
                "fetched_at": str(r["fetched_at"] or "")[:19],
                "source": domain,
                "favicon": _favicon_url(domain),
                "summary": r["summary"] or "",
                "preview": preview,
                "categories": list(r.get("categories") or []),
            })
        return {"articles": articles}
    except Exception as e:
        logger.error(f"Error in /articles/recent: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# ══════════════════════════════════════════════════════════════════
#  FEED READER ENDPOINTS
# ══════════════════════════════════════════════════════════════════

class AddFeedRequest(BaseModel):
    feed_url: str
    name: Optional[str] = None
    category: Optional[str] = None
    refresh_interval_hours: int = 4


def _ensure_feed_reader_schema(conn) -> None:
    """Idempotently add columns and tables needed by the Feed Reader."""
    with conn.cursor() as cur:
        cur.execute("""
            ALTER TABLE raw_articles
                ADD COLUMN IF NOT EXISTS is_read      BOOLEAN NOT NULL DEFAULT FALSE,
                ADD COLUMN IF NOT EXISTS is_bookmarked BOOLEAN NOT NULL DEFAULT FALSE
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS feed_subscriptions (
                id                    SERIAL PRIMARY KEY,
                feed_url              TEXT NOT NULL UNIQUE,
                name                  TEXT,
                category              TEXT,
                refresh_interval_hours INTEGER NOT NULL DEFAULT 4,
                last_fetched_at       TIMESTAMPTZ,
                created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        conn.commit()


def _get_source_domain(feed_url: Optional[str]) -> str:
    if not feed_url:
        return "Unknown"
    import urllib.parse
    try:
        return urllib.parse.urlparse(feed_url).netloc.replace("www.", "") or "Unknown"
    except Exception:
        return "Unknown"


@app.get("/api/feeds/sources")
async def feed_sources():
    """
    Return all distinct feed sources with article / unread counts.
    Also seeds feed_subscriptions from existing feed_urls in raw_articles
    so the list is populated even before the user manually adds feeds.
    """
    try:
        from database import get_db_connection
        conn = get_db_connection()
        try:
            _ensure_feed_reader_schema(conn)
            with conn.cursor() as cur:
                # Seed subscriptions from existing articles (idempotent)
                cur.execute("""
                    INSERT INTO feed_subscriptions (feed_url, name)
                    SELECT DISTINCT feed_url,
                           regexp_replace(
                               split_part(
                                   regexp_replace(feed_url, '^https?://(www\\.)?', ''),
                                   '/', 1
                               ),
                               '\\.[^.]+$', ''
                           )
                    FROM raw_articles
                    WHERE feed_url IS NOT NULL
                    ON CONFLICT (feed_url) DO NOTHING
                """)
                conn.commit()

                cur.execute("""
                    SELECT
                        fs.feed_url,
                        COALESCE(fs.name, split_part(regexp_replace(fs.feed_url, '^https?://(www\\.)?', ''), '/', 1)) AS name,
                        fs.category,
                        COUNT(ra.id)                                     AS article_count,
                        COUNT(ra.id) FILTER (WHERE ra.is_read = FALSE)   AS unread_count
                    FROM feed_subscriptions fs
                    LEFT JOIN raw_articles ra ON ra.feed_url = fs.feed_url
                    GROUP BY fs.feed_url, fs.name, fs.category
                    ORDER BY unread_count DESC, article_count DESC
                """)
                rows = cur.fetchall()

            total_unread = sum(r[4] for r in rows)
            sources = [
                {
                    "feed_url": r[0],
                    "name": r[1] or _get_source_domain(r[0]),
                    "category": r[2],
                    "article_count": r[3],
                    "unread_count": r[4],
                }
                for r in rows
            ]
            return {"sources": sources, "unread_count": total_unread}
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"/api/feeds/sources error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/articles")
async def list_articles(
    page: int = 1,
    per_page: int = 30,
    sort: str = "newest",
    filter: str = "all",       # all | unread | bookmarked
    feed_url: Optional[str] = None,
    q: Optional[str] = None,
    today: Optional[str] = None,   # "1" = only today's articles
):
    """
    Paginated article list for the Feed Reader with filtering and search.
    """
    try:
        from database import get_db_connection
        import urllib.parse as _up
        conn = get_db_connection()
        try:
            _ensure_feed_reader_schema(conn)
            where_clauses = ["ra.title IS NOT NULL"]
            params: list = []
            if today == "1":
                where_clauses.append("ra.published_date >= CURRENT_DATE")

            if feed_url:
                where_clauses.append("ra.feed_url = %s")
                params.append(feed_url)

            if filter == "unread":
                where_clauses.append("ra.is_read = FALSE")
            elif filter == "bookmarked":
                where_clauses.append("ra.is_bookmarked = TRUE")

            if q:
                where_clauses.append(
                    "(ra.title ILIKE %s OR pa.summary ILIKE %s OR ra.feed_url ILIKE %s)"
                )
                like = f"%{q}%"
                params += [like, like, like]

            where_sql = " AND ".join(where_clauses)
            order_sql = "ra.published_date DESC NULLS LAST" if sort != "oldest" else "ra.published_date ASC NULLS LAST"
            offset = (page - 1) * per_page

            with conn.cursor() as cur:
                # Total count
                cur.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM raw_articles ra
                    LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
                    WHERE {where_sql}
                    """,
                    params,
                )
                total = cur.fetchone()[0]

                # Articles page
                # NOTE: extracted_technologies.article_id → processed_articles.id
                #       raw_articles.categories is a plain TEXT column (comma-separated tags from feed)
                cur.execute(
                    f"""
                    SELECT
                        ra.id, ra.title, ra.article_url AS url,
                        ra.published_date, ra.feed_url,
                        ra.is_read, ra.is_bookmarked,
                        pa.summary,
                        ra.categories
                    FROM raw_articles ra
                    LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
                    WHERE {where_sql}
                    ORDER BY {order_sql}
                    LIMIT %s OFFSET %s
                    """,
                    params + [per_page, offset],
                )
                rows = cur.fetchall()

            articles = []
            for r in rows:
                # ra.categories can be comma-separated; take first tag for the card
                raw_cats = (r[8] or "").strip()
                category = raw_cats.split(",")[0].strip() if raw_cats else None
                articles.append({
                    "id": r[0],
                    "title": r[1],
                    "url": r[2] or "",
                    "published_date": str(r[3] or "")[:19],
                    "source": _get_source_domain(r[4]),
                    "feed_url": r[4],
                    "is_read": bool(r[5]),
                    "is_bookmarked": bool(r[6]),
                    "summary": (r[7] or "")[:180],
                    "category": category,
                })
            return {"articles": articles, "total": total, "page": page, "per_page": per_page}
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"/api/articles error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/articles/{article_id}")
async def get_article(article_id: int):
    """
    Full article detail with entities and technologies for the reader panel.
    """
    try:
        from database import get_db_connection
        conn = get_db_connection()
        try:
            _ensure_feed_reader_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        ra.id, ra.title, ra.article_url AS url,
                        ra.published_date, ra.feed_url,
                        ra.is_read, ra.is_bookmarked,
                        pa.summary, pa.clean_text, ra.raw_content
                    FROM raw_articles ra
                    LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
                    WHERE ra.id = %s
                    """,
                    (article_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail="Article not found")

                # Entities — article_id → raw_articles.id, column is entity_text
                cur.execute(
                    """
                    SELECT entity_type, entity_text
                    FROM extracted_entities
                    WHERE article_id = %s
                    """,
                    (article_id,),
                )
                ent_rows = cur.fetchall()
                entities: Dict[str, List[str]] = {}
                for etype, ename in ent_rows:
                    key = (etype or "other").lower()
                    entities.setdefault(key, [])
                    if ename and ename not in entities[key]:
                        entities[key].append(ename)

                # Technologies — article_id → processed_articles.id, column is original_term
                cur.execute(
                    """
                    SELECT DISTINCT et.original_term
                    FROM extracted_technologies et
                    JOIN processed_articles pa ON pa.id = et.article_id
                    WHERE pa.raw_article_id = %s
                    ORDER BY et.original_term
                    """,
                    (article_id,),
                )
                techs = [r[0] for r in cur.fetchall() if r[0]]

            return {
                "id": row[0],
                "title": row[1],
                "url": row[2] or "",
                "published_date": str(row[3] or "")[:19],
                "source": _get_source_domain(row[4]),
                "feed_url": row[4],
                "is_read": bool(row[5]),
                "is_bookmarked": bool(row[6]),
                "summary": row[7] or "",
                "full_text": row[8] or row[9] or "",   # pa.clean_text → ra.raw_content fallback
                "entities": entities,
                "technologies": techs,
            }
        finally:
            conn.close()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/api/articles/{article_id} error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/articles/{article_id}/ai-summary")
async def get_ai_summary(article_id: int):
    """
    Generate (or return cached) a detailed AI summary for an article.

    Logic:
    - If the stored summary is already substantial (> 300 chars), return it as-is.
    - Otherwise call the LLM to generate a proper 3-5 sentence summary and cache
      the result back to processed_articles.summary so future requests are instant.
    """
    try:
        from database import get_db_connection
        import html as _html
        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        ra.title,
                        pa.summary,
                        pa.clean_text,
                        ra.raw_content,
                        pa.id AS processed_id
                    FROM raw_articles ra
                    LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
                    WHERE ra.id = %s
                    """,
                    (article_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail="Article not found")

            title, existing_summary, clean_text, raw_content, processed_id = row

            # Return cached summary if it's already detailed
            if existing_summary and len(existing_summary.strip()) > 300:
                return {"summary": existing_summary.strip(), "cached": True}

            # Pick the best available text source
            text = clean_text or ""
            if not text and raw_content:
                # Strip HTML tags from raw_content for readability
                import re as _re
                text = _re.sub(r'<[^>]+>', ' ', _html.unescape(raw_content))
                text = _re.sub(r'\s+', ' ', text).strip()

            if not text:
                return {
                    "summary": existing_summary or "",
                    "cached": True,
                    "error": "No article text available to summarize",
                }

            # Truncate to ~4000 chars to keep prompt cost low while giving the LLM
            # enough context for a meaningful summary
            snippet = text[:4000]
            if len(text) > 4000:
                snippet += " [...]"

            prompt = (
                f"You are a technology intelligence analyst. Write a detailed 3-5 sentence "
                f"summary of the article below. Be specific: include key facts, numbers, "
                f"company names, product names, and technologies mentioned. Do NOT start "
                f"with 'This article' or 'The article'.\n\n"
                f"Title: {title}\n\n"
                f"Article:\n{snippet}\n\n"
                f"Summary:"
            )

            summary = _llm_call(prompt, max_tokens=512)
            if not summary:
                return {
                    "summary": existing_summary or "",
                    "cached": True,
                    "error": "LLM unavailable — check GROQ_API_KEY / OPENAI_API_KEY in .env",
                }

            summary = summary.strip()

            # Cache back to processed_articles if a row exists
            conn2 = get_db_connection()
            try:
                with conn2.cursor() as cur2:
                    if processed_id:
                        cur2.execute(
                            "UPDATE processed_articles SET summary = %s WHERE id = %s",
                            (summary, processed_id),
                        )
                    else:
                        # Article wasn't processed yet — insert a minimal processed row
                        cur2.execute(
                            """
                            INSERT INTO processed_articles
                                (raw_article_id, clean_text, summary, word_count, language)
                            VALUES (%s, %s, %s, %s, 'en')
                            ON CONFLICT (raw_article_id) DO UPDATE
                                SET summary = EXCLUDED.summary
                            """,
                            (article_id, clean_text or "", summary,
                             len((clean_text or text).split())),
                        )
                    conn2.commit()
            finally:
                conn2.close()

            return {"summary": summary, "cached": False}

        finally:
            conn.close()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/api/articles/{article_id}/ai-summary error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/articles/{article_id}/read")
async def mark_article_read(article_id: int):
    """Mark an article as read."""
    try:
        from database import get_db_connection
        conn = get_db_connection()
        try:
            _ensure_feed_reader_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE raw_articles SET is_read = TRUE WHERE id = %s",
                    (article_id,),
                )
                conn.commit()
            return {"ok": True}
        finally:
            conn.close()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/articles/{article_id}/bookmark")
async def toggle_bookmark(article_id: int):
    """Toggle bookmark state for an article."""
    try:
        from database import get_db_connection
        conn = get_db_connection()
        try:
            _ensure_feed_reader_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE raw_articles
                    SET is_bookmarked = NOT is_bookmarked
                    WHERE id = %s
                    RETURNING is_bookmarked
                    """,
                    (article_id,),
                )
                row = cur.fetchone()
                conn.commit()
                if not row:
                    raise HTTPException(status_code=404, detail="Article not found")
            return {"ok": True, "is_bookmarked": bool(row[0])}
        finally:
            conn.close()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/articles/{article_id}/related")
async def related_articles(article_id: int, limit: int = 5):
    """
    Return related articles using the vector store similarity search.
    Falls back to same-source recency if vectors unavailable.
    """
    try:
        from database import get_db_connection
        conn = get_db_connection()
        try:
            # Try semantic similarity first
            related = []
            try:
                from vector_store import VectorStore
                vs = VectorStore()
                # Get the article title to use as query
                with conn.cursor() as cur:
                    cur.execute("SELECT title, feed_url FROM raw_articles WHERE id = %s", (article_id,))
                    row = cur.fetchone()
                if row and row[0]:
                    hits = vs.search(row[0], top_k=limit + 1)
                    ids = [h["article_id"] for h in hits if h["article_id"] != article_id][:limit]
                    if ids:
                        ph = ",".join(["%s"] * len(ids))
                        with conn.cursor() as cur:
                            cur.execute(
                                f"""
                                SELECT ra.id, ra.title, ra.article_url, ra.published_date, ra.feed_url
                                FROM raw_articles ra
                                WHERE ra.id IN ({ph}) AND ra.title IS NOT NULL
                                """,
                                ids,
                            )
                            for r in cur.fetchall():
                                related.append({
                                    "id": r[0], "title": r[1], "url": r[2] or "",
                                    "published_date": str(r[3] or "")[:19],
                                    "source": _get_source_domain(r[4]),
                                })
            except Exception:
                pass  # fall through to recency fallback

            # Fallback: same feed, recent
            if not related:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, title, article_url, published_date, feed_url
                        FROM raw_articles
                        WHERE id != %s AND title IS NOT NULL
                        ORDER BY published_date DESC NULLS LAST
                        LIMIT %s
                        """,
                        (article_id, limit),
                    )
                    for r in cur.fetchall():
                        related.append({
                            "id": r[0], "title": r[1], "url": r[2] or "",
                            "published_date": str(r[3] or "")[:19],
                            "source": _get_source_domain(r[4]),
                        })

            return {"related": related}
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"/api/articles/{article_id}/related error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/feeds/detect")
async def detect_feed(url: str):
    """
    Given any webpage URL attempt to discover its RSS / Atom feed URL.
    Uses <link rel="alternate"> discovery then common path probing.
    """
    import urllib.parse as _up
    try:
        import requests as _req
        from bs4 import BeautifulSoup as _BS

        headers = {"User-Agent": "Mozilla/5.0 (FeedReader/1.0)"}
        resp = _req.get(url, headers=headers, timeout=10, allow_redirects=True)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")

        # If the URL itself is already a feed
        if any(x in content_type for x in ("rss", "atom", "xml", "application/rss", "application/atom")):
            return {"feed_url": url, "title": None}

        soup = _BS(resp.text, "lxml")

        # <link rel="alternate" type="application/rss+xml">
        for link in soup.find_all("link", rel="alternate"):
            lt = link.get("type", "")
            if any(x in lt for x in ("rss", "atom", "xml")):
                href = link.get("href", "")
                if href:
                    feed_url = _up.urljoin(url, href)
                    title = link.get("title") or soup.title.string if soup.title else None
                    return {"feed_url": feed_url, "title": title}

        # Probe common feed paths
        parsed = _up.urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        for path in ["/feed", "/rss", "/feed.xml", "/rss.xml", "/atom.xml", "/feed/rss", "/index.xml"]:
            probe_url = base + path
            try:
                pr = _req.head(probe_url, headers=headers, timeout=5, allow_redirects=True)
                ct = pr.headers.get("content-type", "")
                if pr.status_code == 200 and any(x in ct for x in ("rss", "atom", "xml")):
                    return {"feed_url": probe_url, "title": None}
            except Exception:
                continue

        return {"feed_url": None, "title": None}

    except Exception as e:
        logger.warning(f"/api/feeds/detect error for {url}: {e}")
        return {"feed_url": None, "title": None, "error": str(e)}


@app.post("/api/feeds")
async def add_feed(req: AddFeedRequest):
    """Add a new feed subscription."""
    try:
        from database import get_db_connection
        conn = get_db_connection()
        try:
            _ensure_feed_reader_schema(conn)
            name = req.name or _get_source_domain(req.feed_url)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO feed_subscriptions (feed_url, name, category, refresh_interval_hours)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (feed_url) DO UPDATE
                        SET name = EXCLUDED.name,
                            category = EXCLUDED.category,
                            refresh_interval_hours = EXCLUDED.refresh_interval_hours
                    RETURNING id
                    """,
                    (req.feed_url, name, req.category, req.refresh_interval_hours),
                )
                row = cur.fetchone()
                conn.commit()
            return {"ok": True, "id": row[0], "name": name}
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"/api/feeds POST error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── UI page helpers ────────────────────────────────────────────
def _serve_html(filename: str) -> str:
    """Read and return an HTML file from the UI directory."""
    ui_path = os.path.join(_UI_DIR, filename)
    try:
        with open(ui_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"{filename} not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the main intelligence platform dashboard."""
    return _serve_html("rss_intelligence_laptop_view.html")


@app.get("/reader", response_class=HTMLResponse)
async def serve_rss_reader():
    """Serve the standalone RSS Reader UI."""
    return _serve_html("rss_reader.html")


@app.get("/landing", response_class=HTMLResponse)
async def serve_landing():
    """Serve the public landing page."""
    return _serve_html("landing_page.html")


@app.get("/login", response_class=HTMLResponse)
async def serve_login():
    """Serve the login page."""
    return _serve_html("login.html")


@app.get("/register", response_class=HTMLResponse)
async def serve_registration():
    """Serve the registration / sign-up page."""
    return _serve_html("registration.html")


@app.get("/pricing", response_class=HTMLResponse)
async def serve_pricing():
    """Serve the pricing page."""
    return _serve_html("pricing.html")


@app.get("/learn-more", response_class=HTMLResponse)
async def serve_learn_more():
    """Serve the product details / learn-more page."""
    return _serve_html("learn_more.html")




# ── Taxonomy Endpoints ─────────────────────────────────────────

@app.get("/taxonomy")
async def get_taxonomy():
    """
    Return the full taxonomy tree as a nested dict:
    { level1: { level2: [ {id, name, article_count}, ...] } }

    Each leaf includes article_count — the number of articles whose
    extracted_technologies row points at this taxonomy id (filtered to
    body_verified=TRUE so hallucinated extractions don't inflate counts).
    The UI uses this to gray-out / hide zero-article leaves, exposing
    where the extraction pipeline is missing coverage.
    """
    try:
        from database import execute_query
        rows = execute_query(
            """
            SELECT
                t.id, t.level1, t.level2, t.level3,
                COALESCE(et.cnt, 0) AS article_count
            FROM taxonomy t
            LEFT JOIN (
                SELECT technology_id, COUNT(DISTINCT article_id) AS cnt
                FROM extracted_technologies
                WHERE COALESCE(body_verified, TRUE) = TRUE
                GROUP BY technology_id
            ) et ON et.technology_id = t.id
            ORDER BY t.level1, t.level2, t.level3
            """,
            fetch=True,
        )
        tree: Dict = {}
        total_with_articles = 0
        for row in rows:
            l1, l2, l3 = row['level1'], row['level2'], row['level3']
            cnt = int(row['article_count'] or 0)
            if cnt > 0:
                total_with_articles += 1
            tree.setdefault(l1, {}).setdefault(l2, []).append({
                "id": row['id'],
                "name": l3,
                "article_count": cnt,
            })
        return {
            "taxonomy": tree,
            "total": len(rows),
            "total_with_articles": total_with_articles,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/taxonomy/{level1}/categories")
async def get_taxonomy_categories(level1: str):
    """Return all level2 categories and their technologies under a level1."""
    try:
        from database import execute_query
        rows = execute_query(
            """SELECT id, level2, level3
               FROM taxonomy
               WHERE LOWER(level1) = LOWER(%s)
               ORDER BY level2, level3""",
            (level1,),
            fetch=True,
        )
        cats: Dict = {}
        for row in rows:
            cats.setdefault(row['level2'], []).append(
                {"id": row['id'], "name": row['level3']}
            )
        return {"level1": level1, "categories": cats, "total": len(rows)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/technology/{tech_name}/articles")
async def get_technology_articles(tech_name: str, limit: int = 30):
    """
    Return articles associated with a specific taxonomy technology.
    Joins extracted_technologies → processed_articles → raw_articles.
    """
    try:
        from database import execute_query
        rows = execute_query(
            """
            SELECT
                ra.id,
                ra.title,
                ra.article_url       AS url,
                ra.published_date,
                pa.summary,
                et.confidence_score,
                et.original_term,
                t.level1,
                t.level2,
                t.level3
            FROM extracted_technologies et
            JOIN taxonomy t ON et.technology_id = t.id
            JOIN processed_articles pa ON et.article_id = pa.id
            JOIN raw_articles ra ON pa.raw_article_id = ra.id
            WHERE LOWER(t.level3) = LOWER(%s)
               OR LOWER(t.level2) = LOWER(%s)
               OR LOWER(t.level1) = LOWER(%s)
               OR LOWER(et.original_term) ILIKE %s
            ORDER BY ra.published_date DESC
            LIMIT %s
            """,
            (tech_name, tech_name, tech_name, f"%{tech_name}%", limit),
            fetch=True,
        )
        articles = []
        for r in rows:
            articles.append({
                "id": r["id"],
                "title": r["title"] or "Untitled",
                "url": r["url"] or "",
                "published_date": str(r["published_date"] or "")[:10],
                "summary": r["summary"] or "",
                "confidence": round(r["confidence_score"] or 0, 3),
                "matched_term": r["original_term"],
                "taxonomy": f"{r['level1']} → {r['level2']} → {r['level3']}",
            })
        return {
            "technology": tech_name,
            "article_count": len(articles),
            "articles": articles,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/technology/{tech_name}/summarize")
async def summarize_technology(tech_name: str):
    """
    Ask the LLM to summarize all articles related to a technology.
    Returns a structured intelligence summary.
    """
    try:
        # Fetch articles
        from database import execute_query
        rows = execute_query(
            """
            SELECT ra.title, pa.summary, ra.published_date
            FROM extracted_technologies et
            JOIN taxonomy t ON et.technology_id = t.id
            JOIN processed_articles pa ON et.article_id = pa.id
            JOIN raw_articles ra ON pa.raw_article_id = ra.id
            WHERE LOWER(t.level3) = LOWER(%s)
               OR LOWER(t.level2) = LOWER(%s)
               OR LOWER(et.original_term) ILIKE %s
            ORDER BY ra.published_date DESC
            LIMIT 15
            """,
            (tech_name, tech_name, f"%{tech_name}%"),
            fetch=True,
        )

        if not rows:
            return {"technology": tech_name, "summary": "No articles found for this technology.", "article_count": 0}

        # Build context
        context_parts = [f"Technology: {tech_name}\n\nRelevant Articles:\n"]
        for i, r in enumerate(rows, 1):
            date = str(r['published_date'] or '')[:10]
            title = r['title'] or 'Untitled'
            summary = (r['summary'] or '')[:300]
            context_parts.append(f"[{i}] {title} ({date})\n{summary}\n")

        context = "\n".join(context_parts)
        prompt = f"""You are a technology intelligence analyst.

Based on the following articles about "{tech_name}", provide a structured intelligence summary:

1. **Overview**: What is this technology and what is its current state?
2. **Key Developments**: What are the most important recent developments?
3. **Key Players**: Which companies/organizations are most active?
4. **Trend**: Is adoption RISING, STABLE, or DECLINING based on article dates?
5. **Outlook**: What does the near-term future look like?

{context}

Provide a concise but comprehensive summary (3-5 sentences per section):"""

        engine = _get_engine()
        # Call LLM directly
        answer = engine._call_llm(prompt)
        if not answer:
            answer = f"LLM unavailable. Found {len(rows)} articles about {tech_name}."

        return {
            "technology": tech_name,
            "summary": answer,
            "article_count": len(rows),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



# ── Company Intelligence Endpoints ─────────────────────────────
# Pure PostgreSQL — no Neo4j dependency.
# Finds articles by searching entity mentions AND article titles.

@app.get("/company/{company_name}")
async def get_company_profile(company_name: str):
    """
    Return a full company intelligence profile:
    - Technologies the company is associated with (from extracted_technologies)
    - Co-mentioned companies (other ORG entities in the same articles)
    - Monthly article timeline
    - Top 20 recent articles with summaries
    """
    from database import execute_query

    profile: Dict = {
        "company": company_name,
        "technologies": [],
        "co_mentioned_companies": [],
        "article_timeline": [],
        "recent_articles": [],
        "total_articles": 0,
    }

    try:
        # ── Step 1: Find all raw_article IDs that genuinely discuss this company ──
        #
        # Production-grade matching, in order of trust:
        #   (A) Title contains the company as a whole word
        #         — strongest signal, accept immediately
        #   (B) ORG entity matches as a whole word AND the company name
        #         actually appears in the article body (clean_text)
        #         — kills "Henkel"-style false positives from NER
        #         hallucinations or scraped ads / footers
        #
        # Anti-false-positive guarantees:
        #   • POSIX word-boundary regex (\m...\M) — "henkel" won't match
        #     "henkelmann" or "henkels-AB"; "AI" won't match "aid" / "aim".
        #   • body_verified=TRUE filter — excludes entities flagged by the
        #     extractor as hallucinations (since the extractor upgrade).
        #   • Article body cross-check via clean_text — catches legacy rows
        #     where body_verified is missing or wrongly TRUE.
        #
        # POSIX regex word-boundary syntax:
        #   \m = start word boundary, \M = end word boundary
        wb = r"\m" + re.escape(company_name) + r"\M"
        body_like = f"%{company_name}%"

        article_id_rows = execute_query(
            """
            SELECT DISTINCT ra.id
            FROM raw_articles ra
            LEFT JOIN extracted_entities ee
                   ON ee.article_id = ra.id
                  AND ee.entity_type = 'ORG'
                  AND COALESCE(ee.body_verified, TRUE) = TRUE
                  AND ee.entity_text ~* %s
            LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
            WHERE
                -- (A) Title contains the company as a whole word
                ra.title ~* %s
                -- (B) Entity matched AND the name appears in the body
                OR (
                    ee.id IS NOT NULL
                    AND (
                        pa.clean_text ILIKE %s
                        OR ra.raw_content ILIKE %s
                        OR ra.title ILIKE %s
                    )
                )
            """,
            (wb, wb, body_like, body_like, body_like),
            fetch=True,
        )
        article_ids = [r["id"] for r in article_id_rows] if article_id_rows else []

        if not article_ids:
            return profile   # No data found

        profile["total_articles"] = len(article_ids)

        # Build a safe IN clause
        id_placeholders = ",".join(["%s"] * len(article_ids))

        # ── Step 2: Technologies from those articles ──────────────────
        # When a technology was extracted by the LLM but didn't map to any
        # taxonomy entry, it sits in the 'Others / Others / Others' bucket
        # with its actual name preserved in canonical_term / original_term.
        # Previously the query grouped everything under "Others" — losing
        # the real names. Now we use canonical_term (or original_term as
        # fallback) for any tech routed to the Others bucket.
        #
        # Also exclude body-unverified rows (anti-hallucination): if an
        # LLM extraction couldn't be confirmed against the article body,
        # it shouldn't appear in the public company profile.
        tech_rows = execute_query(
            f"""
            SELECT
                CASE
                    WHEN LOWER(t.level1) = 'others' OR t.level3 IS NULL
                        THEN INITCAP(COALESCE(
                                NULLIF(et.canonical_term, ''),
                                et.original_term))
                    ELSE t.level3
                END AS tech_name,
                COUNT(DISTINCT et.article_id) AS article_count
            FROM extracted_technologies et
            JOIN processed_articles pa ON et.article_id = pa.id
            LEFT JOIN taxonomy t       ON et.technology_id = t.id
            WHERE pa.raw_article_id IN ({id_placeholders})
              AND COALESCE(et.body_verified, TRUE) = TRUE
            GROUP BY tech_name
            ORDER BY article_count DESC
            LIMIT 30
            """,
            tuple(article_ids),
            fetch=True,
        )
        profile["technologies"] = [
            {"name": r["tech_name"], "article_count": r["article_count"]}
            for r in (tech_rows or [])
            if r["tech_name"]
        ]

        # ── Step 3: Co-mentioned companies ─────────────────────────────
        # Use word-boundary regex to exclude the queried company itself
        # (so "Henkel AG", "Henkel KGaA" don't show up as peers of Henkel),
        # AND require body_verified=TRUE so we don't list NER hallucinations
        # as peer companies.
        co_rows = execute_query(
            f"""
            SELECT
                ee.entity_text AS company,
                COUNT(DISTINCT ee.article_id) AS co_count,
                ARRAY_AGG(DISTINCT ee.article_id) AS article_ids
            FROM extracted_entities ee
            WHERE ee.article_id IN ({id_placeholders})
              AND ee.entity_type = 'ORG'
              AND COALESCE(ee.body_verified, TRUE) = TRUE
              AND ee.entity_text !~* %s
            GROUP BY ee.entity_text
            ORDER BY co_count DESC
            LIMIT 20
            """,
            tuple(article_ids) + (wb,),
            fetch=True,
        )
        
        peer_article_ids = set()
        for r in (co_rows or []):
            peer_article_ids.update(r["article_ids"][:5])
            
        peer_articles_map = {}
        if peer_article_ids:
            peer_id_placeholders = ",".join(["%s"] * len(peer_article_ids))
            peer_articles_rows = execute_query(
                f"""
                SELECT id, title, article_url AS url, published_date
                FROM raw_articles
                WHERE id IN ({peer_id_placeholders})
                """,
                tuple(peer_article_ids),
                fetch=True
            )
            peer_articles_map = {
                r["id"]: {
                    "title": r["title"] or "Untitled", 
                    "url": r["url"] or "",
                    "date": str(r["published_date"] or "")[:10]
                }
                for r in (peer_articles_rows or [])
            }

        profile["co_mentioned_companies"] = [
            {
                "name": r["company"], 
                "co_count": r["co_count"],
                "shared_articles": [peer_articles_map.get(aid) for aid in r["article_ids"][:5] if aid in peer_articles_map]
            }
            for r in (co_rows or [])
        ]

        # ── Step 4: Monthly article timeline ──────────────────────────
        timeline_rows = execute_query(
            f"""
            SELECT
                TO_CHAR(ra.published_date, 'YYYY-MM') AS month,
                COUNT(*) AS article_count
            FROM raw_articles ra
            WHERE ra.id IN ({id_placeholders})
              AND ra.published_date IS NOT NULL
            GROUP BY month
            ORDER BY month DESC
            LIMIT 24
            """,
            tuple(article_ids),
            fetch=True,
        )
        profile["article_timeline"] = [
            {"month": r["month"], "count": r["article_count"]}
            for r in timeline_rows
        ]

        # ── Step 5: Recent articles with summaries ────────────────────
        article_rows = execute_query(
            f"""
            SELECT DISTINCT
                ra.id,
                ra.title,
                ra.article_url    AS url,
                ra.published_date,
                pa.summary
            FROM raw_articles ra
            LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
            WHERE ra.id IN ({id_placeholders})
            ORDER BY ra.published_date DESC NULLS LAST
            LIMIT 20
            """,
            tuple(article_ids),
            fetch=True,
        )
        profile["recent_articles"] = [
            {
                "id": r["id"],
                "title": r["title"] or "Untitled",
                "url": r["url"] or "",
                "published_date": str(r["published_date"] or "")[:10],
                "summary": r["summary"] or "",
            }
            for r in article_rows
        ]
    except Exception as e:
        logger.error(f"Company profile error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    return profile


@app.post("/company/{company_name}/summarize")
async def summarize_company(company_name: str):
    """
    LLM-generated company intelligence brief.
    Fetches articles from PostgreSQL and passes them to the LLM.
    """
    from database import execute_query

    # Fetch articles that genuinely discuss this company.
    # Uses the same word-boundary + body-text validation as the profile
    # endpoint so the LLM brief is grounded only on real coverage, not on
    # NER false positives.
    wb = r"\m" + re.escape(company_name) + r"\M"
    body_like = f"%{company_name}%"
    rows = execute_query(
        """
        SELECT DISTINCT ra.title, pa.summary, ra.published_date
        FROM raw_articles ra
        LEFT JOIN extracted_entities ee
               ON ee.article_id = ra.id
              AND ee.entity_type = 'ORG'
              AND COALESCE(ee.body_verified, TRUE) = TRUE
              AND ee.entity_text ~* %s
        LEFT JOIN processed_articles pa ON pa.raw_article_id = ra.id
        WHERE (
                ra.title ~* %s
                OR (
                    ee.id IS NOT NULL
                    AND (
                        pa.clean_text ILIKE %s
                        OR ra.raw_content ILIKE %s
                        OR ra.title ILIKE %s
                    )
                )
              )
          AND pa.summary IS NOT NULL
        ORDER BY ra.published_date DESC
        LIMIT 12
        """,
        (wb, wb, body_like, body_like, body_like),
        fetch=True,
    )

    if not rows:
        return {
            "company": company_name,
            "brief": f"No articles found mentioning '{company_name}'. Try the exact company name.",
            "article_count": 0,
        }

    context = "\n".join(
        f"[{i+1}] {r['title']} ({str(r['published_date'] or '')[:10]})\n{(r['summary'] or '')[:250]}"
        for i, r in enumerate(rows)
    )

    prompt = f"""You are a technology industry analyst writing a concise company intelligence brief.

Company: {company_name}

Based on the following recent news articles, provide a structured brief:

**1. Company Overview** (2-3 sentences on what they do and current focus)
**2. Key Initiatives** (bullet list of their most active projects/products)
**3. Technology Bets** (what technologies are they investing in most?)
**4. Competitive Position** (market standing, key rivals)
**5. Signals to Watch** (one or two things to monitor closely)

Recent Articles:
{context}

Write concisely (150-250 words total). Be specific, use real product/technology names where available."""

    engine = _get_engine()
    brief = engine._call_llm(prompt)
    if not brief:
        brief = f"LLM unavailable. Found {len(rows)} articles mentioning {company_name}."

    return {
        "company": company_name,
        "brief": brief,
        "article_count": len(rows),
    }


if __name__ == "__main__":
    import uvicorn
    from logging_config import setup_logging
    setup_logging(component="api")
    # Use 127.0.0.1 by default on Windows to avoid WinError 10013 (socket
    # permission denied when binding to 0.0.0.0 without admin rights).
    # Override via env vars: API_HOST=0.0.0.0  API_PORT=8000
    _host = os.getenv("API_HOST", "127.0.0.1")
    _port = int(os.getenv("API_PORT", "8000"))
    # log_config=None tells uvicorn NOT to install its own dictConfig — our
    # root logger (installed above) owns stdout/stderr and the files.
    uvicorn.run(app, host=_host, port=_port, log_config=None)


