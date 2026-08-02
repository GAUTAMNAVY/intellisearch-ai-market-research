# processing/semantic_vectorizer.py
"""
Semantic vectorization of articles and entities.

Uses BAAI/bge-large-en-v1.5 (1024d) by default (configured via settings.yaml embeddings.model_name).

BGE encoding rules:
  - Documents stored in DB  → encode WITHOUT any prefix (normalize_embeddings=True)
  - Queries at retrieval    → encode WITH BGE_QUERY_PREFIX

Storage backends
----------------
Vectors are written to TWO backends on every batch:
  1. PostgreSQL tables (article_semantic_vectors / entity_vectors) — used as the
     incremental "already vectorized" tracker (LEFT JOIN check on next run).
  2. Qdrant collections (article_vectors / entity_vectors) — the persistent
     on-disk ANN index consumed by VectorStore / RAGRetriever at query time.

Model-change auto-migration
---------------------------
The active embedding model is tracked in the DB table `platform_metadata`
(key='embedding_model').  On every startup SemanticVectorizer compares the
currently configured model against the stored value.  If they differ it
automatically:
  1. Truncates article_semantic_vectors  (old vectors are incompatible)
  2. Truncates entity_vectors            (same reason)
  3. Deletes the Qdrant collections      (recreated on next upsert)
  4. Deletes the taxonomy_vectors.pkl    (TaxonomyVectorCache rebuilds it)
  5. Updates platform_metadata with the new model name

This means switching the model in settings.yaml is all that is ever needed —
no manual migration scripts.
"""
import logging
import os
import platform
import pickle
import uuid
from typing import List, Optional

# ── PyTorch compatibility shim ─────────────────────────────────────────────
# Newer transformers (≥4.40) calls register_pytree_node with a
# `serialized_type_name` kwarg that old PyTorch (<2.3) private APIs don't
# accept.  Replace the missing symbol with a true no-op BEFORE
# sentence_transformers (and transitively transformers) is imported.
try:
    import torch.utils._pytree as _pt
    if not hasattr(_pt, 'register_pytree_node'):
        _pt.register_pytree_node = lambda *a, **kw: None
except Exception:
    pass  # torch not installed yet — will surface naturally on first use
# ──────────────────────────────────────────────────────────────────────────

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from database import get_db_connection, execute_query, load_config


def _is_docker() -> bool:
    """Mirror the Docker detection used in database.get_db_connection."""
    return (
        platform.system() != 'Windows'
        and os.path.exists('/opt/airflow')
        and os.path.exists('/.dockerenv')
    )

# NOTE: Logging is configured centrally by logging_config.setup_logging().
# Library modules must NEVER call logging.basicConfig() at import time —
# that would clobber the root config installed by the entry point.
logger = logging.getLogger(__name__)

# BGE-family models need a query instruction prefix at retrieval time.
# NEVER apply this prefix when encoding documents for storage.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Path to the taxonomy vector cache (needs deletion on model change)
# Support both legacy .pkl and newer .npz cache formats
_TAXONOMY_CACHE_PATH_PKL = os.path.join(os.path.dirname(__file__), "taxonomy_vectors.pkl")
_TAXONOMY_CACHE_PATH_NPZ = os.path.join(os.path.dirname(__file__), "taxonomy_vectors.npz")
_TAXONOMY_CACHE_PATH = _TAXONOMY_CACHE_PATH_PKL  # backward compat reference

# Metadata key stored in platform_metadata table
_META_KEY = "embedding_model"


# ── platform_metadata helpers ─────────────────────────────────────────────────

def _ensure_metadata_table() -> None:
    """Create platform_metadata table if it doesn't exist yet."""
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS platform_metadata (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.warning(f"Could not create platform_metadata table: {e}")
    finally:
        cur.close()
        conn.close()


def _get_stored_model() -> Optional[str]:
    """Return the embedding model name stored in platform_metadata, or None."""
    try:
        rows = execute_query(
            "SELECT value FROM platform_metadata WHERE key = %s",
            (_META_KEY,),
            fetch=True,
        )
        return rows[0]["value"] if rows else None
    except Exception:
        return None


def _set_stored_model(model_name: str) -> None:
    """Upsert the embedding model name in platform_metadata."""
    try:
        execute_query(
            """
            INSERT INTO platform_metadata (key, value, updated_at)
            VALUES (%s, %s, CURRENT_TIMESTAMP)
            ON CONFLICT (key) DO UPDATE
                SET value = EXCLUDED.value,
                    updated_at = CURRENT_TIMESTAMP
            """,
            (_META_KEY, model_name),
        )
    except Exception as e:
        logger.warning(f"Could not persist embedding model metadata: {e}")


# ── SemanticVectorizer ────────────────────────────────────────────────────────

class SemanticVectorizer:
    """
    Vectorizes articles and entities using the configured sentence-transformer model.

    On __init__ the class checks whether the configured embedding model matches
    the one recorded in platform_metadata.  If the model has changed it
    automatically clears the stale vectors so they are rebuilt with the new model.
    No manual migration step is needed.
    """

    def __init__(self, model_name: str = None):
        self.config = load_config()

        # Resolve model: argument → settings.yaml → hard-coded default
        if model_name is None:
            emb_cfg = self.config.get("embeddings", {})
            model_name = emb_cfg.get("model_name", "BAAI/bge-large-en-v1.5").strip()

        self.model_name = model_name
        self._uses_bge: bool = "bge" in model_name.lower()
        self.model = None
        self._qdrant_client: Optional[QdrantClient] = None   # lazy-init

        # Auto-migrate if the embedding model has changed since last run
        self._sync_model_if_changed()

        # Heal PG–Qdrant split-brain (PG has vectors, Qdrant empty)
        # Happens after FAISS→Qdrant migration or after Qdrant volume wipe.
        self._check_and_repair_qdrant_sync()

    # ── Model management ──────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Lazy-load the sentence transformer model."""
        if self.model is None:
            logger.info(f"Loading sentence transformer model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Model loaded successfully.")

    def _sync_model_if_changed(self) -> None:
        """
        Compare the configured model against what is stored in platform_metadata.

        If they differ, automatically:
          - Truncate article_semantic_vectors   (incompatible with new model)
          - Truncate entity_vectors             (same)
          - Delete taxonomy_vectors.pkl         (TaxonomyVectorCache will rebuild)
          - Update platform_metadata            (records new model for future runs)

        If they match, or if this is the very first run, do nothing except
        persist the current model name.
        """
        _ensure_metadata_table()
        stored = _get_stored_model()

        if stored is None:
            # First time — just record the model, no clearing needed
            logger.info(
                f"First run. Recording embedding model: {self.model_name}"
            )
            _set_stored_model(self.model_name)
            return

        if stored == self.model_name:
            logger.debug(
                f"Embedding model unchanged ({self.model_name}). No migration needed."
            )
            return

        # Model has changed — clear all stale vectors
        logger.warning(
            f"Embedding model changed: '{stored}' → '{self.model_name}'. "
            "Clearing stale vectors and rebuilding..."
        )
        self._clear_stale_vectors()
        _set_stored_model(self.model_name)
        logger.info("Stale vector data cleared. Fresh vectors will be built on next run.")

    def _clear_stale_vectors(self) -> None:
        """
        Remove all stored vectors that were built with the previous model.
        Called automatically when the embedding model changes.
        """
        conn = get_db_connection()
        cur = conn.cursor()
        try:
            # Clear article vectors
            cur.execute("SELECT COUNT(*) FROM article_semantic_vectors")
            article_count = cur.fetchone()[0]
            cur.execute("TRUNCATE TABLE article_semantic_vectors RESTART IDENTITY")

            # Clear entity vectors (CASCADE handles entity_canonical_map)
            cur.execute("SELECT COUNT(*) FROM entity_vectors")
            entity_count = cur.fetchone()[0]
            cur.execute("TRUNCATE TABLE entity_vectors RESTART IDENTITY CASCADE")

            conn.commit()
            logger.info(
                f"Cleared {article_count} article vectors and "
                f"{entity_count} entity vectors from DB."
            )
        except Exception as e:
            conn.rollback()
            logger.error(f"Failed to clear stale vectors from DB: {e}")
        finally:
            cur.close()
            conn.close()

        # Delete taxonomy caches — TaxonomyVectorCache will rebuild
        for cache_path in (_TAXONOMY_CACHE_PATH_PKL, _TAXONOMY_CACHE_PATH_NPZ):
            if os.path.exists(cache_path):
                try:
                    os.remove(cache_path)
                    logger.info(f"Deleted taxonomy cache: {cache_path}")
                except OSError as e:
                    logger.warning(
                        f"Could not delete taxonomy cache at {cache_path}: {e}. "
                        "The cache will be invalidated by the model_name check inside "
                        "TaxonomyVectorCache._build_or_load_cache()."
                    )

        # Delete Qdrant collections — recreated on the next upsert batch
        self._clear_qdrant_collections()

    # ── Qdrant helpers ────────────────────────────────────────────────────────

    def _get_qdrant_client(self) -> QdrantClient:
        """
        Lazy-initialize the Qdrant client.
        Reuses the same connection for all batches in a single run.
        Host resolution mirrors database.get_db_connection():
          - Inside Docker  → service name from settings.yaml
          - Outside Docker → localhost
          - QDRANT_HOST / QDRANT_PORT env vars override both.
        """
        if self._qdrant_client is None:
            qdrant_cfg = self.config.get("qdrant", {})

            if os.getenv("QDRANT_HOST"):
                host = os.environ["QDRANT_HOST"]
            elif _is_docker():
                host = qdrant_cfg.get("host", "qdrant")
            else:
                host = "localhost"

            port = int(os.getenv("QDRANT_PORT") or qdrant_cfg.get("port", 6333))
            timeout = int(qdrant_cfg.get("timeout", 30))

            # check_compatibility=False suppresses the noisy "client X
            # incompatible with server Y" warning.  We are defensively
            # using the lowest-common-denominator API surface (count,
            # upsert, get_collection) which is stable across all
            # supported Qdrant versions, so a major-version mismatch is
            # safe for *our* operations.  The client version is still
            # logged below for forensic visibility.
            try:
                self._qdrant_client = QdrantClient(
                    host=host, port=port, timeout=timeout,
                    check_compatibility=False,
                )
            except TypeError:
                # Older qdrant-client versions don't have check_compatibility
                self._qdrant_client = QdrantClient(
                    host=host, port=port, timeout=timeout
                )

            try:
                client_ver = __import__("qdrant_client").__version__
            except Exception:
                client_ver = "unknown"
            logger.info(
                f"Qdrant client connected to {host}:{port} "
                f"(client_version={client_ver})"
            )
        return self._qdrant_client

    def _ensure_qdrant_collection(
        self, collection_name: str, dimension: int
    ) -> None:
        """
        Create the Qdrant collection if it does not already exist.
        Uses cosine distance — correct for normalized BGE embeddings.
        """
        client = self._get_qdrant_client()
        try:
            client.get_collection(collection_name)
            # Collection exists — nothing to do
        except Exception:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )
            logger.info(
                f"Created Qdrant collection '{collection_name}' "
                f"(dim={dimension}, distance=COSINE)"
            )

    def _upsert_article_vectors_to_qdrant(
        self, article_ids: List[int], embeddings: "np.ndarray"
    ) -> None:
        """
        Upsert a batch of article vectors into the Qdrant article collection.
        Point ID = article_id (integer), payload carries article_id for retrieval.
        Errors are logged but do not abort the pipeline — the PostgreSQL write
        already succeeded, so the batch can be re-synced on the next run.
        """
        qdrant_cfg = self.config.get("qdrant", {})
        collection = qdrant_cfg.get("article_collection", "article_vectors")
        try:
            self._ensure_qdrant_collection(collection, embeddings.shape[1])
            points = [
                PointStruct(
                    id=int(article_ids[i]),
                    vector=embeddings[i].tolist(),
                    payload={"article_id": int(article_ids[i])},
                )
                for i in range(len(article_ids))
            ]
            self._get_qdrant_client().upsert(
                collection_name=collection, points=points, wait=True
            )
            logger.info(
                f"Qdrant: upserted {len(points)} article vectors "
                f"into '{collection}'."
            )
        except Exception as exc:
            logger.error(
                f"Failed to upsert article vectors to Qdrant "
                f"(collection='{collection}'): {exc}"
            )

    def _upsert_entity_vectors_to_qdrant(
        self, entity_texts: List[str], embeddings: "np.ndarray"
    ) -> None:
        """
        Upsert a batch of entity vectors into the Qdrant entity collection.
        Point ID = UUID5(entity_text) — stable, reproducible, collision-resistant.
        Errors are logged but do not abort the pipeline.
        """
        qdrant_cfg = self.config.get("qdrant", {})
        collection = qdrant_cfg.get("entity_collection", "entity_vectors")
        try:
            self._ensure_qdrant_collection(collection, embeddings.shape[1])
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, entity_texts[i])),
                    vector=embeddings[i].tolist(),
                    payload={"entity_text": entity_texts[i]},
                )
                for i in range(len(entity_texts))
            ]
            self._get_qdrant_client().upsert(
                collection_name=collection, points=points, wait=True
            )
            logger.info(
                f"Qdrant: upserted {len(points)} entity vectors "
                f"into '{collection}'."
            )
        except Exception as exc:
            logger.error(
                f"Failed to upsert entity vectors to Qdrant "
                f"(collection='{collection}'): {exc}"
            )

    def _clear_qdrant_collections(self) -> None:
        """
        Delete both Qdrant vector collections so they are rebuilt from scratch
        with the new embedding model.  Called from _clear_stale_vectors() when
        a model change is detected.  A missing collection is silently ignored.
        """
        qdrant_cfg = self.config.get("qdrant", {})
        collections = [
            qdrant_cfg.get("article_collection", "article_vectors"),
            qdrant_cfg.get("entity_collection", "entity_vectors"),
        ]
        try:
            client = self._get_qdrant_client()
            for name in collections:
                try:
                    client.delete_collection(name)
                    logger.info(f"Deleted Qdrant collection: '{name}'")
                except Exception as exc:
                    # Collection may not exist yet — safe to ignore
                    logger.warning(
                        f"Could not delete Qdrant collection '{name}' "
                        f"(may not exist yet): {exc}"
                    )
        except Exception as exc:
            logger.warning(
                f"Could not connect to Qdrant for collection cleanup: {exc}. "
                "Stale Qdrant collections (if any) will be overwritten incrementally."
            )

    # ── Qdrant / PG sync helpers ──────────────────────────────────────────────

    def _qdrant_collection_exists(self, collection: str) -> bool:
        """Return True if the Qdrant collection exists, False otherwise.
        Defensive: any exception (network, auth, missing) is treated as 'doesn't exist'."""
        try:
            self._get_qdrant_client().get_collection(collection)
            return True
        except Exception:
            return False

    def _get_qdrant_article_count(self) -> int:
        """
        Return the EXACT number of points in the Qdrant article collection.

        Uses client.count(exact=True) instead of CollectionInfo.points_count
        because:
          • count() is stable across major client/server version mismatches.
          • points_count on CollectionInfo can return cached/approximate values
            that lag behind the actual storage, especially after upserts or
            during a major-version mismatch (e.g. client 1.17 → server 1.9).
          • exact=True forces a full scan so the number is authoritative.

        Returns 0 when the collection does not exist or any error occurs.
        Never raises.
        """
        qdrant_cfg = self.config.get("qdrant", {})
        collection = qdrant_cfg.get("article_collection", "article_vectors")

        if not self._qdrant_collection_exists(collection):
            logger.info(
                f"Qdrant collection '{collection}' does not exist yet — count=0."
            )
            return 0

        try:
            result = self._get_qdrant_client().count(
                collection_name=collection, exact=True
            )
            # CountResult has a .count attribute in every Qdrant client version
            count = int(getattr(result, "count", 0) or 0)
            logger.info(f"Qdrant exact count for '{collection}': {count}")
            return count
        except Exception as exc:
            # Fall back to the (less reliable) get_collection().points_count
            # so we still get *some* number even if count() is unsupported.
            logger.warning(
                f"Qdrant count(exact=True) on '{collection}' failed: {exc}. "
                "Falling back to get_collection().points_count."
            )
            try:
                info = self._get_qdrant_client().get_collection(collection)
                fallback = int(info.points_count or 0)
                logger.warning(
                    f"Qdrant fallback points_count for '{collection}': {fallback}"
                )
                return fallback
            except Exception as exc2:
                logger.error(
                    f"Both Qdrant count APIs failed for '{collection}': {exc2}. "
                    "Treating as 0."
                )
                return 0

    def _sync_pg_to_qdrant(self, batch_size: int = 500) -> int:
        """
        Push vectors that already exist in PostgreSQL into Qdrant without re-encoding.

        This is called automatically when PostgreSQL has vectors but Qdrant is
        empty — the classic symptom of:
          • migrating from FAISS to Qdrant on an existing install, OR
          • Qdrant data volume being wiped while PG data is intact.

        The double precision[] stored in PG is read back directly and upserted
        as float32 vectors into Qdrant (no sentence-transformer inference needed).

        Returns the total number of vectors synced.
        """
        import numpy as np

        qdrant_cfg = self.config.get("qdrant", {})
        collection = qdrant_cfg.get("article_collection", "article_vectors")

        # Determine vector dimension from the first PG row
        sample = execute_query(
            "SELECT vector FROM article_semantic_vectors LIMIT 1",
            fetch=True,
        )
        if not sample:
            logger.info("PG→Qdrant sync: no vectors in PostgreSQL to sync.")
            return 0

        dimension = len(sample[0]["vector"])
        self._ensure_qdrant_collection(collection, dimension)

        total_synced = 0
        offset = 0

        logger.info(
            f"PG→Qdrant sync: pushing {self._pg_article_vector_count()} existing "
            f"PG vectors into Qdrant collection '{collection}' (dim={dimension})..."
        )

        while True:
            rows = execute_query(
                """
                SELECT article_id, vector
                FROM article_semantic_vectors
                ORDER BY article_id
                LIMIT %s OFFSET %s
                """,
                (batch_size, offset),
                fetch=True,
            )
            if not rows:
                break

            points = [
                PointStruct(
                    id=int(r["article_id"]),
                    vector=[float(x) for x in r["vector"]],
                    payload={"article_id": int(r["article_id"])},
                )
                for r in rows
            ]
            try:
                self._get_qdrant_client().upsert(
                    collection_name=collection, points=points, wait=True
                )
                total_synced += len(points)
                logger.info(
                    f"PG→Qdrant sync: {total_synced} vectors upserted so far..."
                )
            except Exception as exc:
                logger.error(f"PG→Qdrant sync batch failed at offset {offset}: {exc}")

            offset += batch_size

        logger.info(f"PG→Qdrant sync complete. Total vectors synced: {total_synced}")
        return total_synced

    def _pg_article_vector_count(self) -> int:
        """Return the number of rows in article_semantic_vectors."""
        try:
            rows = execute_query(
                "SELECT COUNT(*) AS cnt FROM article_semantic_vectors",
                fetch=True,
            )
            return rows[0]["cnt"] if rows else 0
        except Exception:
            return 0

    def _check_and_repair_qdrant_sync(self, force: bool = False) -> None:
        """
        Reconcile PG ↔ Qdrant on every startup with full transparency.

        Decision matrix:
          PG=0,  Qdrant=*       → no-op (clean install, nothing to vectorize yet)
          PG>0,  Qdrant=0       → FULL SYNC (split-brain — Qdrant lost)
          PG>0,  Qdrant<PG      → DRIFT SYNC (partial population; resync everything)
          PG>0,  Qdrant=PG      → no-op (in sync) ✓
          PG>0,  Qdrant>PG      → WARNING (Qdrant has orphans, but don't auto-prune)
          force=True            → ALWAYS sync regardless of counts

        Every branch logs PG count, Qdrant count, and the decision.
        Nothing is ever silent — operators can always grep the log to know
        exactly what the vectorizer chose.
        """
        pg_count = self._pg_article_vector_count()
        qdrant_count = self._get_qdrant_article_count()

        logger.info(
            f"Reconciliation check | PG={pg_count} vectors | "
            f"Qdrant={qdrant_count} points | force_resync={force}"
        )

        if force:
            logger.warning(
                f"--force-resync requested. Resyncing all {pg_count} PG vectors → Qdrant."
            )
            self._sync_pg_to_qdrant()
            return

        if pg_count == 0:
            logger.info(
                "PG vector table is empty. Nothing to sync — "
                "run pipeline.py first to process articles."
            )
            return

        if qdrant_count == 0:
            logger.warning(
                f"SPLIT-BRAIN: PG has {pg_count} vectors but Qdrant has 0. "
                f"Auto-healing by replaying PG → Qdrant (no re-encoding)..."
            )
            self._sync_pg_to_qdrant()
            return

        if qdrant_count < pg_count:
            drift = pg_count - qdrant_count
            logger.warning(
                f"DRIFT: Qdrant has {qdrant_count}/{pg_count} points "
                f"({drift} missing). Resyncing PG → Qdrant to converge..."
            )
            self._sync_pg_to_qdrant()
            return

        if qdrant_count > pg_count:
            orphans = qdrant_count - pg_count
            logger.warning(
                f"ORPHANS: Qdrant has {orphans} more points than PG. "
                "Not auto-pruning (potential data loss). "
                "Run with --rebuild to truncate both stores and re-encode."
            )
            return

        # qdrant_count == pg_count
        logger.info(f"PG ↔ Qdrant in sync ({pg_count} vectors). No action needed.")

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def print_status(self) -> None:
        """
        Print a human-readable health snapshot of the vectorization layer.
        Exposed via the --status CLI flag so operators can probe the system
        without running a full vectorization.
        """
        import sys

        qdrant_cfg = self.config.get("qdrant", {})
        article_collection = qdrant_cfg.get("article_collection", "article_vectors")
        entity_collection = qdrant_cfg.get("entity_collection", "entity_vectors")

        pg_articles = self._pg_article_vector_count()
        qdrant_articles = self._get_qdrant_article_count()
        stored_model = _get_stored_model()

        # Qdrant entity count (best-effort)
        try:
            if self._qdrant_collection_exists(entity_collection):
                res = self._get_qdrant_client().count(
                    collection_name=entity_collection, exact=True
                )
                qdrant_entities = int(getattr(res, "count", 0) or 0)
            else:
                qdrant_entities = 0
        except Exception:
            qdrant_entities = -1  # unknown

        # Client / server version info
        try:
            client_ver = __import__("qdrant_client").__version__
        except Exception:
            client_ver = "unknown"

        try:
            srv_info = self._get_qdrant_client().get_collections()
            # Server version is not directly exposed; collection names tell us it's reachable
            server_reachable = True
            n_collections = len(srv_info.collections)
        except Exception as exc:
            server_reachable = False
            n_collections = -1

        sync_state = "OK"
        if pg_articles == 0:
            sync_state = "EMPTY (no PG vectors)"
        elif qdrant_articles == 0:
            sync_state = "SPLIT-BRAIN (Qdrant empty)"
        elif qdrant_articles < pg_articles:
            sync_state = f"DRIFT ({pg_articles - qdrant_articles} missing in Qdrant)"
        elif qdrant_articles > pg_articles:
            sync_state = f"ORPHANS ({qdrant_articles - pg_articles} extra in Qdrant)"

        sys.stdout.write("\n")
        sys.stdout.write("─" * 60 + "\n")
        sys.stdout.write("  Semantic Vectorizer — Status\n")
        sys.stdout.write("─" * 60 + "\n")
        sys.stdout.write(f"  Configured model    : {self.model_name}\n")
        sys.stdout.write(f"  Stored model (DB)   : {stored_model}\n")
        sys.stdout.write(f"  Qdrant client ver.  : {client_ver}\n")
        sys.stdout.write(f"  Qdrant reachable    : {server_reachable} ({n_collections} collections)\n")
        sys.stdout.write(f"  PG article vectors  : {pg_articles}\n")
        sys.stdout.write(f"  Qdrant articles     : {qdrant_articles} (collection='{article_collection}')\n")
        sys.stdout.write(f"  Qdrant entities     : {qdrant_entities} (collection='{entity_collection}')\n")
        sys.stdout.write(f"  Sync state          : {sync_state}\n")
        sys.stdout.write("─" * 60 + "\n\n")

    # ── Destructive ops (manual escape hatches) ───────────────────────────────

    def rebuild_from_scratch(self) -> None:
        """
        Nuclear option: truncate PG vector tables AND delete Qdrant collections,
        then let the normal vectorize_articles/vectorize_entities re-encode
        everything from raw text.

        Used by --rebuild flag.  Slow (full re-encoding) but guaranteed clean state.
        """
        logger.warning(
            "Rebuild requested. Truncating PG vector tables and deleting "
            "Qdrant collections. All vectors will be re-encoded from scratch."
        )
        self._clear_stale_vectors()
        logger.info("Rebuild prep complete. Run vectorize_articles() next.")

    # ── Vectorization ─────────────────────────────────────────────────────────

    def vectorize_articles(self, batch_size: int = 1000) -> int:
        """
        Vectorize all processed articles that don't yet have a semantic vector.

        Documents are encoded WITHOUT the BGE query prefix.
        normalize_embeddings=True stores unit-length vectors so that
        dot product equals cosine similarity at retrieval time.

        Returns total number of articles vectorized in this run.
        """
        self.load_model()
        total_processed = 0

        while True:
            rows = execute_query(
                """
                SELECT r.id, CONCAT(r.title, ' ', r.raw_content) AS text
                FROM raw_articles r
                LEFT JOIN article_semantic_vectors v ON r.id = v.article_id
                WHERE v.id IS NULL AND r.processing_status = 'processed'
                LIMIT %s
                """,
                (batch_size,),
                fetch=True,
            )

            if not rows:
                logger.info(
                    f"No more articles to vectorize. "
                    f"Total this run: {total_processed}"
                )
                break

            texts = [r["text"] for r in rows]
            ids = [r["id"] for r in rows]

            logger.info(
                f"Encoding batch of {len(texts)} articles "
                f"(model={self.model_name})..."
            )
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=True,
                normalize_embeddings=True,
            )

            conn = get_db_connection()
            cursor = conn.cursor()
            try:
                for i, vector in enumerate(embeddings):
                    cursor.execute(
                        "INSERT INTO article_semantic_vectors (article_id, vector) "
                        "VALUES (%s, %s)",
                        (ids[i], vector.tolist()),
                    )
                conn.commit()
                total_processed += len(embeddings)
                logger.info(
                    f"Saved {len(embeddings)} article vectors to PostgreSQL "
                    f"(total: {total_processed})."
                )
            except Exception as e:
                conn.rollback()
                logger.error(f"Error saving article vector batch to PostgreSQL: {e}")
                # Skip Qdrant upsert — PostgreSQL is the source of truth for
                # the incremental tracker; do not mark vectors as written.
                cursor.close()
                conn.close()
                continue
            finally:
                cursor.close()
                conn.close()

            # Upsert to Qdrant (persistent ANN index for retrieval)
            self._upsert_article_vectors_to_qdrant(ids, embeddings)

        return total_processed

    def vectorize_entities(self, batch_size: int = 5000) -> int:
        """
        Vectorize all extracted entities that don't yet have a vector.

        Entities are short strings (company names, products, etc.).
        Encoded without the BGE query prefix (document side).

        Returns total number of entity vectors saved in this run.
        """
        self.load_model()
        total_processed = 0

        while True:
            rows = execute_query(
                """
                SELECT DISTINCT e.entity_text
                FROM extracted_entities e
                LEFT JOIN entity_vectors v ON e.entity_text = v.entity_text
                WHERE v.id IS NULL
                LIMIT %s
                """,
                (batch_size,),
                fetch=True,
            )

            if not rows:
                logger.info(
                    f"No more entities to vectorize. "
                    f"Total this run: {total_processed}"
                )
                break

            texts = [r["entity_text"] for r in rows]

            logger.info(
                f"Encoding batch of {len(texts)} entities "
                f"(model={self.model_name})..."
            )
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=True,
                normalize_embeddings=True,
            )

            conn = get_db_connection()
            cursor = conn.cursor()
            try:
                for i, vector in enumerate(embeddings):
                    try:
                        cursor.execute(
                            "INSERT INTO entity_vectors (entity_text, vector) "
                            "VALUES (%s, %s) ON CONFLICT (entity_text) DO NOTHING",
                            (texts[i], vector.tolist()),
                        )
                    except Exception as inner_e:
                        logger.warning(
                            f"Failed to vectorise entity '{texts[i]}': {inner_e}"
                        )
                conn.commit()
                total_processed += len(embeddings)
                logger.info(
                    f"Saved {len(embeddings)} entity vectors to PostgreSQL "
                    f"(total: {total_processed})."
                )
            except Exception as e:
                conn.rollback()
                logger.error(f"Error saving entity vector batch to PostgreSQL: {e}")
                # Skip Qdrant upsert for this batch
                cursor.close()
                conn.close()
                continue
            finally:
                cursor.close()
                conn.close()

            # Upsert to Qdrant (persistent ANN index for retrieval)
            self._upsert_entity_vectors_to_qdrant(texts, embeddings)

        return total_processed


if __name__ == "__main__":
    import argparse
    from logging_config import setup_logging

    parser = argparse.ArgumentParser(
        description=(
            "Semantic vectorizer for RSS Intelligence Platform.\n"
            "By default: encodes any new articles + reconciles PG ↔ Qdrant."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print PG/Qdrant health snapshot and exit (no work performed).",
    )
    parser.add_argument(
        "--force-resync",
        action="store_true",
        help=(
            "Force a full PG → Qdrant replay even if counts look in sync. "
            "Useful after a Qdrant volume wipe or suspected corruption. "
            "Does NOT re-encode; reuses the vectors already stored in PG."
        ),
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help=(
            "DESTRUCTIVE: truncate PG vector tables and delete Qdrant "
            "collections, then re-encode everything from raw article text. "
            "Use only when changing embedding model manually or when both "
            "stores are believed to be corrupt."
        ),
    )
    parser.add_argument(
        "--skip-entities",
        action="store_true",
        help="Vectorize articles only; skip entity vectorization.",
    )
    args = parser.parse_args()

    setup_logging(component="semantic_vectorizer")

    vectorizer = SemanticVectorizer()

    # ── --status: diagnostics only, no work ───────────────────────────────
    if args.status:
        vectorizer.print_status()
        raise SystemExit(0)

    # ── --rebuild: destructive reset ──────────────────────────────────────
    if args.rebuild:
        vectorizer.rebuild_from_scratch()
        # fall through to vectorize_articles to re-encode from scratch

    # ── --force-resync: PG → Qdrant replay without re-encoding ────────────
    if args.force_resync and not args.rebuild:
        vectorizer._check_and_repair_qdrant_sync(force=True)
        # fall through to vectorize_articles in case there are new articles

    print(f"Running Semantic Vectorization | model: {vectorizer.model_name}")
    total_articles = vectorizer.vectorize_articles()
    total_entities = 0 if args.skip_entities else vectorizer.vectorize_entities()

    # ── Post-run verification: always log final reconciliation state ──────
    final_pg = vectorizer._pg_article_vector_count()
    final_qdrant = vectorizer._get_qdrant_article_count()
    drift = abs(final_pg - final_qdrant)
    health = "OK" if drift == 0 else f"DRIFT ({drift} delta)"

    print()
    print("─" * 60)
    print(f"  Done | Articles encoded this run: {total_articles}")
    print(f"       | Entities encoded this run: {total_entities}")
    print(f"       | Final PG vectors    : {final_pg}")
    print(f"       | Final Qdrant points : {final_qdrant}")
    print(f"       | Reconciliation      : {health}")
    print("─" * 60)

    if drift > 0:
        logger.error(
            f"Post-run reconciliation FAILED: PG={final_pg} ≠ Qdrant={final_qdrant}. "
            "Re-run with --force-resync to retry, or --rebuild for a clean reset."
        )
        raise SystemExit(2)
