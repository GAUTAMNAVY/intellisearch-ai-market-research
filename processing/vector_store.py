# processing/vector_store.py
"""
Qdrant vector store + Cross-Encoder reranking for article retrieval.

Architecture:
  1. Qdrant searches persistent on-disk vectors (no full rebuild on startup)
  2. Cross-encoder reranks top-N → top-K  (optional, settings.yaml → reranker.enabled)
  3. Article details fetched from PostgreSQL

The cross-encoder step is optional — controlled by settings.yaml → reranker.enabled.
When disabled, the pipeline behaves identically to the original Qdrant-only path.

Dimension is read from settings.yaml → embeddings.dimension (default 1024 for bge-large).
Qdrant connection is read from settings.yaml → qdrant section.

Host resolution follows the same Docker-detection logic used in database.py:
  - Inside Docker  → use the service name from settings.yaml (e.g. "qdrant")
  - Outside Docker → always "localhost", port from settings.yaml
  Override either with the QDRANT_HOST / QDRANT_PORT environment variables.
"""
import logging
import os
import platform
import time
import numpy as np
from typing import List, Dict, Optional

# ── PyTorch compatibility shim ─────────────────────────────────────────────
# sentence-transformers calls torch.utils._pytree.register_pytree_node which
# is missing in some PyTorch + torchvision version combinations.  Patch the
# attribute back BEFORE sentence_transformers is imported.
try:
    import torch.utils._pytree as _pt
    if not hasattr(_pt, 'register_pytree_node'):
        _pt.register_pytree_node = lambda *a, **kw: None
except Exception:
    pass  # torch not installed yet — will surface naturally on first use
# ──────────────────────────────────────────────────────────────────────────

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from sentence_transformers import SentenceTransformer
from database import get_db_connection, load_config

logger = logging.getLogger(__name__)

# ── Cross-encoder singleton ────────────────────────────────────────────────
# Lazy-loaded; heavy import only when reranking is actually used.
_cross_encoder = None
_cross_encoder_model_name: Optional[str] = None


def _get_cross_encoder(model_name: str):
    """
    Lazy-load the cross-encoder model.
    Cached in a module-level singleton so it survives across multiple
    VectorStore.search_with_details() calls without reloading.
    """
    global _cross_encoder, _cross_encoder_model_name
    if _cross_encoder is None or _cross_encoder_model_name != model_name:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading cross-encoder model: {model_name}")
        _cross_encoder = CrossEncoder(model_name)
        _cross_encoder_model_name = model_name
        logger.info("Cross-encoder loaded.")
    return _cross_encoder


# ── Docker detection (mirrors database.get_db_connection) ─────────────────

def _is_docker() -> bool:
    return (
        platform.system() != 'Windows'
        and os.path.exists('/opt/airflow')
        and os.path.exists('/.dockerenv')
    )


# ── VectorStore ────────────────────────────────────────────────────────────

class VectorStore:
    """
    Qdrant-backed vector store with optional cross-encoder reranking.

    Public API is identical to the former FAISS implementation so that
    RAGRetriever and ChatEngine require zero changes.
    """

    def __init__(self, model_name: str = None, dimension: int = None):
        self.config = load_config()

        emb_cfg = self.config.get("embeddings", {})
        self.model_name = model_name or emb_cfg.get(
            "model_name", "BAAI/bge-large-en-v1.5"
        )
        self.dimension = dimension or int(emb_cfg.get("dimension", 1024))

        reranker_cfg = self.config.get("reranker", {})
        self.reranker_enabled: bool = reranker_cfg.get("enabled", False)
        self.reranker_model: str = reranker_cfg.get(
            "model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.rerank_candidates: int = int(reranker_cfg.get("rerank_candidates", 20))

        qdrant_cfg = self.config.get("qdrant", {})
        self.collection_name: str = qdrant_cfg.get(
            "article_collection", "article_vectors"
        )

        self.model: Optional[SentenceTransformer] = None
        self._client: Optional[QdrantClient] = None

    # ── Qdrant client ──────────────────────────────────────────────────────

    def _get_client(self) -> QdrantClient:
        """Lazy-initialize and return the Qdrant client (connection is reused)."""
        if self._client is None:
            qdrant_cfg = self.config.get("qdrant", {})

            # Env-var overrides take priority; then Docker vs local detection.
            if os.getenv("QDRANT_HOST"):
                host = os.environ["QDRANT_HOST"]
            elif _is_docker():
                host = qdrant_cfg.get("host", "qdrant")
            else:
                host = "localhost"

            port = int(os.getenv("QDRANT_PORT") or qdrant_cfg.get("port", 6333))
            timeout = int(qdrant_cfg.get("timeout", 30))

            self._client = QdrantClient(host=host, port=port, timeout=timeout)
            logger.info(f"Connected to Qdrant at {host}:{port}")

        return self._client

    # ── Embedding model ────────────────────────────────────────────────────

    def _load_model(self) -> None:
        if self.model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)

    # ── Index management (backward-compat shim) ────────────────────────────

    def build_index(self) -> int:
        """
        With Qdrant, there is no in-memory index to build — all vectors are
        stored persistently on disk and served directly.

        Retained for API compatibility: verifies the collection exists and
        returns the current point count using the exact-count API (stable
        across client/server version mismatches).
        """
        client = self._get_client()
        try:
            # Verify collection exists first
            client.get_collection(self.collection_name)
        except Exception:
            logger.warning(
                f"Qdrant collection '{self.collection_name}' not found — "
                "run semantic_vectorizer.py first to populate it."
            )
            return 0

        # Use exact count — points_count on CollectionInfo can be stale or
        # cached, especially under client/server version skew.
        try:
            result = client.count(collection_name=self.collection_name, exact=True)
            count = int(getattr(result, "count", 0) or 0)
        except Exception as exc:
            logger.warning(
                f"count(exact=True) failed on '{self.collection_name}': {exc}. "
                "Falling back to get_collection().points_count."
            )
            try:
                info = client.get_collection(self.collection_name)
                count = int(info.points_count or 0)
            except Exception:
                count = 0

        logger.info(
            f"Qdrant collection '{self.collection_name}': {count} points ready."
        )
        return count

    # ── Query embedding ────────────────────────────────────────────────────

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a text query into a normalized float32 vector.
        BGE models require a query-side prefix for asymmetric retrieval;
        the prefix is NEVER applied when encoding documents for storage.
        """
        self._load_model()

        query_text = query
        if "bge" in self.model_name.lower():
            query_text = (
                "Represent this sentence for searching relevant passages: " + query
            )

        vec = self.model.encode(
            [query_text], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        return vec.astype(np.float32)

    # ── Vector search ──────────────────────────────────────────────────────

    # Module-level flag: once we discover the modern /query endpoint is
    # missing on this server, stop trying it.  Avoids burning a failed
    # request on every single query for the lifetime of the process.
    _use_legacy_rest_search: bool = False

    def _qdrant_endpoint(self) -> str:
        """Return the base HTTP URL of the Qdrant REST API (for raw fallback)."""
        qdrant_cfg = self.config.get("qdrant", {})
        if os.getenv("QDRANT_HOST"):
            host = os.environ["QDRANT_HOST"]
        elif _is_docker():
            host = qdrant_cfg.get("host", "qdrant")
        else:
            host = "localhost"
        port = int(os.getenv("QDRANT_PORT") or qdrant_cfg.get("port", 6333))
        return f"http://{host}:{port}"

    def _raw_rest_search(self, query_vec: np.ndarray, limit: int) -> List[Dict]:
        """
        Direct REST call to the legacy /collections/{name}/points/search endpoint.

        Used as a fallback when the qdrant-client library calls the newer
        /points/query endpoint (Qdrant ≥ 1.10) but the running server is
        older (≤ 1.9) and returns 404.  This endpoint has been stable since
        Qdrant 0.x so it is a safe lowest-common-denominator transport.

        The returned shape matches what self._get_client().query_points()
        produces so the caller can treat both paths uniformly.
        """
        import requests
        url = (
            f"{self._qdrant_endpoint()}/collections/"
            f"{self.collection_name}/points/search"
        )
        payload = {
            "vector": query_vec.tolist(),
            "limit": int(limit),
            "with_payload": True,
        }
        try:
            r = requests.post(url, json=payload, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception as exc:
            logger.warning(f"Raw REST /points/search failed: {exc}")
            return []

        return data.get("result", []) or []

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search for articles similar to *query* using Qdrant ANN.

        Strategy:
          1. Try the modern qdrant-client API (query_points / search).
             Works on Qdrant server ≥ 1.10.
          2. If that returns 404, the server is older (≤ 1.9) and only
             supports the legacy /points/search REST endpoint.  Switch
             to the raw-REST path and remember that decision for the
             rest of the process lifetime.

        Returns list of {article_id: int, score: float} sorted by
        descending cosine similarity.
        """
        query_vec = self.embed_query(query)
        retrieve_k = self.rerank_candidates if self.reranker_enabled else top_k

        # Once we've seen a 404 we know the modern endpoint is missing —
        # go straight to the legacy REST path on every subsequent call.
        if VectorStore._use_legacy_rest_search:
            raw = self._raw_rest_search(query_vec, retrieve_k)
            return [
                {
                    "article_id": int(
                        (r.get("payload") or {}).get("article_id", r.get("id"))
                    ),
                    "score": float(r.get("score", 0.0)),
                }
                for r in raw
            ]

        # First attempt: modern client API.
        try:
            client = self._get_client()
            # Prefer query_points (qdrant-client ≥ 1.10) when available,
            # else fall back to the older .search() method.
            if hasattr(client, "query_points"):
                response = client.query_points(
                    collection_name=self.collection_name,
                    query=query_vec.tolist(),
                    limit=retrieve_k,
                    with_payload=True,
                )
                results = response.points
            else:
                results = client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vec.tolist(),
                    limit=retrieve_k,
                    with_payload=True,
                )
        except Exception as exc:
            msg = str(exc)
            is_404 = "404" in msg or "Not Found" in msg
            if is_404:
                logger.warning(
                    "Qdrant returned 404 for the modern search endpoint. "
                    "The server is older than the client (probably ≤ 1.9). "
                    "Switching to the legacy /points/search REST endpoint "
                    "for the rest of this process."
                )
                VectorStore._use_legacy_rest_search = True
                raw = self._raw_rest_search(query_vec, retrieve_k)
                return [
                    {
                        "article_id": int(
                            (r.get("payload") or {}).get("article_id", r.get("id"))
                        ),
                        "score": float(r.get("score", 0.0)),
                    }
                    for r in raw
                ]
            logger.warning(
                f"Qdrant search on '{self.collection_name}' failed: {exc}. "
                "Ensure Qdrant is running and semantic_vectorizer.py has been executed."
            )
            return []

        return [
            {
                "article_id": int(r.payload.get("article_id", r.id)),
                "score": float(r.score),
            }
            for r in results
        ]

    # ── Cross-encoder reranking ────────────────────────────────────────────
    # Identical to the former FAISS implementation — nothing changed here.

    def rerank(
        self, query: str, candidates: List[Dict], top_k: int = 5
    ) -> List[Dict]:
        """
        Re-score candidate articles using a cross-encoder for higher precision.

        The cross-encoder takes (query, document) pairs and scores them
        jointly, which is much more accurate than bi-encoder cosine
        similarity alone.

        Input : list of dicts with at least 'id' and 'clean_text' or 'title'
        Output: same list, re-sorted by cross-encoder score, trimmed to top_k
        """
        if not candidates:
            return []

        t0 = time.time()
        ce = _get_cross_encoder(self.reranker_model)

        pairs = []
        for c in candidates:
            passage = (
                c.get("clean_text") or c.get("summary") or c.get("title") or ""
            )
            if len(passage) > 1500:
                passage = passage[:1500]
            pairs.append((query, passage))

        ce_scores = ce.predict(pairs, show_progress_bar=False)

        for i, c in enumerate(candidates):
            c["ce_score"] = float(ce_scores[i])

        candidates.sort(key=lambda x: x["ce_score"], reverse=True)

        elapsed = time.time() - t0
        logger.info(
            f"Cross-encoder reranked {len(candidates)} candidates → top {top_k} "
            f"in {elapsed:.3f}s (model={self.reranker_model})"
        )
        return candidates[:top_k]

    # ── Article details (PostgreSQL fetch) ─────────────────────────────────
    # Identical to the former FAISS implementation — nothing changed here.

    def get_article_details(self, article_ids: List[int]) -> List[Dict]:
        """Fetch article metadata + clean text for a set of article IDs."""
        if not article_ids:
            return []

        safe_ids = [int(x) for x in article_ids]

        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT r.id, r.title, r.article_url, r.published_date,
                           r.categories, p.clean_text, p.summary
                    FROM raw_articles r
                    LEFT JOIN processed_articles p ON p.raw_article_id = r.id
                    WHERE r.id = ANY(%s)
                    ORDER BY r.published_date DESC
                    """,
                    (safe_ids,),
                )
                columns = [desc[0] for desc in cur.description]
                results = []
                for row in cur.fetchall():
                    d = dict(zip(columns, row))
                    # Truncate long clean_text to keep LLM context window manageable
                    if d.get("clean_text") and len(d["clean_text"]) > 2000:
                        d["clean_text"] = d["clean_text"][:2000] + "..."
                    results.append(d)
            return results
        finally:
            try:
                conn.close()
            except Exception:
                pass

    # ── Combined: search → fetch details → (optional) rerank ──────────────
    # Logic identical to the former FAISS implementation; only the first step
    # (vector search) changed from FAISS to Qdrant.

    def search_with_details(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search and return full article details with scores.

        Pipeline:
          1. Qdrant retrieves top-N candidates (N = rerank_candidates if reranking)
          2. Fetch article details from PostgreSQL
          3. Cross-encoder reranks and selects final top-K (if enabled)
          4. Return results sorted by similarity_score descending
        """
        # Step 1: Qdrant ANN retrieval
        hits = self.search(query, top_k)
        if not hits:
            return []

        # Step 2: PostgreSQL detail fetch
        article_ids = [h["article_id"] for h in hits]
        details = self.get_article_details(article_ids)

        # Merge Qdrant scores into detail dicts
        score_map = {h["article_id"]: h["score"] for h in hits}
        for d in details:
            d["similarity_score"] = score_map.get(d["id"], 0)

        # Step 3: Cross-encoder reranking (optional)
        if self.reranker_enabled and len(details) > 1:
            details = self.rerank(query, details, top_k=top_k)
            # Expose both scores for downstream consumers
            for d in details:
                d["vector_score"] = d.get("similarity_score", 0)
                d["similarity_score"] = d.get("ce_score", d["similarity_score"])
        else:
            details.sort(key=lambda x: x["similarity_score"], reverse=True)
            details = details[:top_k]

        return details


# ── CLI self-test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="vector_store")

    store = VectorStore()
    count = store.build_index()
    print(f"Qdrant collection '{store.collection_name}': {count} points (dim={store.dimension})")
    print(f"Reranker enabled: {store.reranker_enabled}")

    if count > 0:
        query = "6G technology trends"
        results = store.search_with_details(query, top_k=5)
        print(f"\nSearch: '{query}'")
        for r in results:
            ce = f" (CE: {r['ce_score']:.3f})" if "ce_score" in r else ""
            print(f"  [{r['similarity_score']:.3f}]{ce} {r['title']}")
