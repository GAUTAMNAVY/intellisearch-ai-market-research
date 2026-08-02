"""
Conversation Store — Production-grade chat memory.

Two-tier storage layer for chat conversations:

  Tier 1 (Hot)  : Redis
    - Last N turns of the active conversation (default N=10)
    - Sliding TTL: 30 min of inactivity → evicted automatically
    - Key shape: chat:{user_id}:{conv_id}:turns  (LIST of JSON blobs)
    - Sub-5ms lookups for the "is this user mid-conversation?" path

  Tier 2 (Warm) : PostgreSQL
    - Durable conversation log + running LLM-generated summary
    - Tables: conversations, messages
    - Survives Redis evictions, container restarts, redeploys
    - Used to repopulate Tier 1 on a cache miss (lazy rehydration)

Architecture notes
------------------
* The hot tier is best-effort. If Redis is down, the store transparently
  falls back to Postgres (slower but still correct).
* Writes are double-written (Redis + Postgres) to ensure no message loss.
* Reads are Redis-first, Postgres-fallback.
* When a conversation exceeds SUMMARIZE_THRESHOLD turns, the older turns
  are LLM-summarized into conversations.summary and dropped from the hot
  context — this keeps the prompt size bounded for unboundedly long chats.

Schema is created idempotently on first use (see _ensure_schema).
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Tuning constants ────────────────────────────────────────────
HOT_TURN_LIMIT       = 10      # Max turns kept in Redis per conversation
HOT_TTL_SECONDS      = 30 * 60 # 30 min idle → drop from Redis (still in PG)
SUMMARIZE_THRESHOLD  = 20      # Trigger summarization when conv > 20 msgs
SUMMARIZE_KEEP_RECENT = 10     # When summarizing, keep this many recent turns
MAX_ASSISTANT_CHARS  = 600     # Per-turn truncation when feeding prompt
DEFAULT_USER_ID      = "anon"  # When request has no auth/session header


# ──────────────────────────────────────────────────────────────────
#  Redis client (lazy, fault-tolerant)
# ──────────────────────────────────────────────────────────────────

_redis_client = None


def _get_redis():
    """
    Lazy Redis singleton. Returns None if Redis is unreachable so callers
    can gracefully degrade to Postgres-only mode.
    """
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    try:
        import redis as _redis_lib
        host = os.getenv("REDIS_HOST", "localhost")
        port = int(os.getenv("REDIS_PORT", "6380"))
        password = os.getenv("REDIS_PASSWORD") or None
        client = _redis_lib.Redis(
            host=host, port=port, password=password,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        _redis_client = client
        logger.info(f"Redis connected at {host}:{port}")
        return client
    except Exception as e:
        logger.warning(f"Redis unavailable ({e}); falling back to Postgres-only memory")
        return None


# ──────────────────────────────────────────────────────────────────
#  Schema bootstrap
# ──────────────────────────────────────────────────────────────────

_SCHEMA_READY = False


def _ensure_schema(conn) -> None:
    """Create conversations + messages tables if they don't exist. Idempotent."""
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id              UUID PRIMARY KEY,
                user_id         TEXT NOT NULL,
                title           TEXT,
                summary         TEXT,
                message_count   INTEGER NOT NULL DEFAULT 0,
                created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS ix_conversations_user_updated
                ON conversations (user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS messages (
                id              BIGSERIAL PRIMARY KEY,
                conversation_id UUID NOT NULL
                                  REFERENCES conversations(id) ON DELETE CASCADE,
                role            TEXT NOT NULL,          -- 'user' | 'assistant'
                content         TEXT NOT NULL,
                intent          TEXT,                   -- query intent classification
                tokens          INTEGER,
                sources         JSONB,                  -- citations for assistant turns
                created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS ix_messages_conv_created
                ON messages (conversation_id, created_at);
        """)
        conn.commit()
    _SCHEMA_READY = True
    logger.info("Conversation schema OK (conversations + messages)")


# ──────────────────────────────────────────────────────────────────
#  ConversationStore
# ──────────────────────────────────────────────────────────────────


class ConversationStore:
    """
    Public API for the chat memory layer. Used by the FastAPI app and by
    the chat engine.  Thread-safe: each method opens its own DB connection
    (psycopg2 connections are not thread-safe to share).
    """

    # ── Internal helpers ──────────────────────────────────────────

    @contextmanager
    def _conn(self):
        from database import get_db_connection
        conn = get_db_connection()
        try:
            _ensure_schema(conn)
            yield conn
        finally:
            try:
                conn.close()
            except Exception:
                pass

    @staticmethod
    def _hot_key(user_id: str, conv_id: str) -> str:
        return f"chat:{user_id}:{conv_id}:turns"

    # ── Conversation lifecycle ────────────────────────────────────

    def create_conversation(self, user_id: str, title: Optional[str] = None) -> str:
        """Insert a new conversation row and return its UUID."""
        user_id = user_id or DEFAULT_USER_ID
        conv_id = str(uuid.uuid4())
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO conversations (id, user_id, title)
                    VALUES (%s, %s, %s)
                    """,
                    (conv_id, user_id, title),
                )
                conn.commit()
        logger.info(f"Created conversation {conv_id} for user {user_id}")
        return conv_id

    def list_conversations(self, user_id: str, limit: int = 50) -> List[Dict]:
        """Return the user's conversations newest-first for the sidebar."""
        user_id = user_id or DEFAULT_USER_ID
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, title, message_count, created_at, updated_at
                    FROM conversations
                    WHERE user_id = %s
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (user_id, limit),
                )
                rows = cur.fetchall()
        return [
            {
                "id"            : str(r[0]),
                "title"         : r[1] or "New conversation",
                "message_count" : r[2],
                "created_at"    : r[3].isoformat() if r[3] else None,
                "updated_at"    : r[4].isoformat() if r[4] else None,
            }
            for r in rows
        ]

    def get_conversation(self, conv_id: str, user_id: str) -> Optional[Dict]:
        """Fetch a conversation and all its messages.  Used when the user opens an existing chat."""
        user_id = user_id or DEFAULT_USER_ID
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, user_id, title, summary, message_count, created_at, updated_at
                    FROM conversations
                    WHERE id = %s AND user_id = %s
                    """,
                    (conv_id, user_id),
                )
                row = cur.fetchone()
                if not row:
                    return None
                cur.execute(
                    """
                    SELECT role, content, intent, sources, created_at
                    FROM messages
                    WHERE conversation_id = %s
                    ORDER BY created_at ASC, id ASC
                    """,
                    (conv_id,),
                )
                msgs = cur.fetchall()
        return {
            "id"            : str(row[0]),
            "user_id"       : row[1],
            "title"         : row[2] or "New conversation",
            "summary"       : row[3] or "",
            "message_count" : row[4],
            "created_at"    : row[5].isoformat() if row[5] else None,
            "updated_at"    : row[6].isoformat() if row[6] else None,
            "messages"      : [
                {
                    "role"      : m[0],
                    "content"   : m[1],
                    "intent"    : m[2],
                    "sources"   : m[3] or [],
                    "created_at": m[4].isoformat() if m[4] else None,
                }
                for m in msgs
            ],
        }

    def delete_conversation(self, conv_id: str, user_id: str) -> bool:
        """Permanently delete a conversation (and all its messages via cascade)."""
        user_id = user_id or DEFAULT_USER_ID
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM conversations WHERE id = %s AND user_id = %s",
                    (conv_id, user_id),
                )
                deleted = cur.rowcount
                conn.commit()
        # Evict from hot tier too
        r = _get_redis()
        if r is not None:
            try:
                r.delete(self._hot_key(user_id, conv_id))
            except Exception:
                pass
        return deleted > 0

    def rename_conversation(self, conv_id: str, user_id: str, title: str) -> bool:
        user_id = user_id or DEFAULT_USER_ID
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE conversations
                    SET title = %s, updated_at = NOW()
                    WHERE id = %s AND user_id = %s
                    """,
                    (title[:200], conv_id, user_id),
                )
                updated = cur.rowcount
                conn.commit()
        return updated > 0

    # ── Turn append ───────────────────────────────────────────────

    def append_turn(
        self,
        conv_id: str,
        user_id: str,
        role: str,
        content: str,
        intent: Optional[str] = None,
        sources: Optional[List[Dict]] = None,
        tokens: Optional[int] = None,
    ) -> None:
        """
        Persist a chat turn to both Redis (hot) and Postgres (durable).
        - Redis: append to the turns list, trim to HOT_TURN_LIMIT, refresh TTL.
        - Postgres: INSERT into messages, bump conversations.message_count + updated_at.
        """
        user_id = user_id or DEFAULT_USER_ID
        role = role if role in ("user", "assistant") else "user"
        ts = datetime.utcnow().isoformat()

        # ── Postgres (durable) ────────────────────────────────────
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO messages
                        (conversation_id, role, content, intent, tokens, sources)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (conv_id, role, content, intent, tokens,
                     json.dumps(sources) if sources else None),
                )
                cur.execute(
                    """
                    UPDATE conversations
                    SET message_count = message_count + 1,
                        updated_at = NOW()
                    WHERE id = %s
                    """,
                    (conv_id,),
                )
                # Auto-title the conversation from the first user turn.
                # Cheap heuristic: take first ~60 chars of the first user message.
                if role == "user":
                    cur.execute(
                        """
                        UPDATE conversations
                        SET title = LEFT(%s, 60)
                        WHERE id = %s AND (title IS NULL OR title = '')
                        """,
                        (content, conv_id),
                    )
                conn.commit()

        # ── Redis (hot tier) ──────────────────────────────────────
        r = _get_redis()
        if r is not None:
            try:
                key = self._hot_key(user_id, conv_id)
                payload = json.dumps({
                    "role"   : role,
                    "content": content,
                    "intent" : intent,
                    "ts"     : ts,
                })
                pipe = r.pipeline()
                pipe.rpush(key, payload)
                pipe.ltrim(key, -HOT_TURN_LIMIT, -1)
                pipe.expire(key, HOT_TTL_SECONDS)
                pipe.execute()
            except Exception as e:
                logger.warning(f"Redis append_turn failed (non-fatal): {e}")

    # ── Context retrieval (used by chat_engine) ───────────────────

    def get_context(
        self,
        conv_id: str,
        user_id: str,
    ) -> Tuple[List[Dict], str]:
        """
        Return (recent_turns, running_summary) for prompt building.

        Strategy:
          1. Try Redis hot tier — last HOT_TURN_LIMIT turns.
          2. If Redis is empty (cache miss, eviction, or unavailable),
             repopulate from Postgres (lazy rehydration).
          3. Always fetch the running summary from Postgres.

        `recent_turns` is a list of {role, content} dicts ordered oldest→newest.
        `running_summary` is the LLM-generated summary of older dropped turns
        (empty string if the conversation hasn't crossed the threshold yet).
        """
        user_id = user_id or DEFAULT_USER_ID
        recent: List[Dict] = []

        # 1. Hot tier
        r = _get_redis()
        if r is not None:
            try:
                key = self._hot_key(user_id, conv_id)
                raw = r.lrange(key, 0, -1)
                # Refresh TTL on read — sliding window
                if raw:
                    r.expire(key, HOT_TTL_SECONDS)
                for blob in raw:
                    try:
                        turn = json.loads(blob)
                        recent.append({
                            "role"   : turn.get("role"),
                            "content": turn.get("content", ""),
                        })
                    except Exception:
                        continue
            except Exception as e:
                logger.warning(f"Redis get_context read failed: {e}")

        # 2. Postgres fallback / rehydrate hot tier
        if not recent:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT role, content
                        FROM messages
                        WHERE conversation_id = %s
                        ORDER BY created_at DESC, id DESC
                        LIMIT %s
                        """,
                        (conv_id, HOT_TURN_LIMIT),
                    )
                    rows = cur.fetchall()
            # Postgres returned newest-first; reverse so list is oldest→newest
            recent = [{"role": r0, "content": r1} for (r0, r1) in reversed(rows)]
            # Warm the hot tier so the next call hits Redis
            if recent and (r := _get_redis()) is not None:
                try:
                    key = self._hot_key(user_id, conv_id)
                    pipe = r.pipeline()
                    pipe.delete(key)
                    for turn in recent:
                        pipe.rpush(key, json.dumps(turn))
                    pipe.expire(key, HOT_TTL_SECONDS)
                    pipe.execute()
                except Exception:
                    pass

        # 3. Running summary
        summary = ""
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT summary FROM conversations WHERE id = %s",
                    (conv_id,),
                )
                row = cur.fetchone()
                if row and row[0]:
                    summary = row[0]

        return recent, summary

    # ── Summarization (called by background task or inline) ───────

    def maybe_summarize(self, conv_id: str, llm_call_fn) -> bool:
        """
        If the conversation has grown beyond SUMMARIZE_THRESHOLD, LLM-summarize
        the older turns and update conversations.summary.  The hot tier (Redis)
        is unaffected — it already only holds the last HOT_TURN_LIMIT turns.

        `llm_call_fn` is a callable that takes a prompt string and returns the
        LLM response.  We pass it in so we don't import chat_engine here
        (avoids circular imports).

        Returns True if a summary was generated, False otherwise.
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT message_count, summary FROM conversations WHERE id = %s",
                    (conv_id,),
                )
                row = cur.fetchone()
                if not row:
                    return False
                msg_count, existing_summary = row[0], row[1]
                if msg_count < SUMMARIZE_THRESHOLD:
                    return False

                # Pull the OLDER messages — everything except the most recent
                # SUMMARIZE_KEEP_RECENT, which we leave untouched in the hot tier.
                cur.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE conversation_id = %s
                    ORDER BY created_at ASC, id ASC
                    LIMIT GREATEST(0, %s - %s)
                    """,
                    (conv_id, msg_count, SUMMARIZE_KEEP_RECENT),
                )
                old_msgs = cur.fetchall()

        if not old_msgs:
            return False

        # Build a compact transcript for the summarizer
        lines = []
        for role, content in old_msgs:
            tag = "USER" if role == "user" else "ASSISTANT"
            snippet = content if len(content) <= 400 else content[:400] + " […]"
            lines.append(f"{tag}: {snippet}")
        transcript = "\n".join(lines)

        prompt = (
            "You are summarizing the earlier portion of a chat conversation "
            "between a user and a technology intelligence assistant. Write a "
            "concise, fact-dense summary that captures: (1) topics discussed, "
            "(2) user's interests and intent, (3) any specific entities, dates, "
            "or numbers mentioned, (4) decisions or conclusions reached. The "
            "summary will be used as context for future turns, so prioritize "
            "information the assistant might need to reference.\n\n"
            f"PREVIOUS SUMMARY (extend, don't restart):\n{existing_summary or '(none)'}\n\n"
            f"NEW MESSAGES TO SUMMARIZE:\n{transcript}\n\n"
            "UPDATED SUMMARY (max 250 words):"
        )

        try:
            new_summary = llm_call_fn(prompt)
        except Exception as e:
            logger.error(f"Summarization LLM call failed for {conv_id}: {e}")
            return False
        if not new_summary:
            return False

        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE conversations SET summary = %s WHERE id = %s",
                    (new_summary.strip()[:4000], conv_id),
                )
                conn.commit()
        logger.info(f"Conversation {conv_id} summarized ({len(new_summary)} chars)")
        return True


# ──────────────────────────────────────────────────────────────────
#  Singleton accessor
# ──────────────────────────────────────────────────────────────────

_store_singleton: Optional[ConversationStore] = None


def get_store() -> ConversationStore:
    global _store_singleton
    if _store_singleton is None:
        _store_singleton = ConversationStore()
    return _store_singleton
