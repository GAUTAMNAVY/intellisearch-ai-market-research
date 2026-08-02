"""
Company Intelligence Platform — Embedding Industry Classifier.

Loads all taxonomy_library vectors from PostgreSQL into memory,
then classifies company descriptions via cosine similarity.

Usage:
    from extraction.embedding_classifier import EmbeddingIndustryClassifier
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer('all-MiniLM-L6-v2')
    clf = EmbeddingIndustryClassifier(model)
    clf.load(db_conn)
    result = clf.classify("We build ERP software for FMCG manufacturers")
"""

from typing import Optional, TypedDict
import numpy as np
import psycopg2
import psycopg2.extras
import structlog
from sentence_transformers import SentenceTransformer

log = structlog.get_logger()

CONFIDENCE_THRESHOLD = 0.40    # minimum cosine similarity to assign a taxonomy


# ──────────────────────────────────────────────
# Return type
# ──────────────────────────────────────────────
class ClassificationResult(TypedDict):
    macro_industry: Optional[str]
    sub_industry: Optional[str]
    similarity_score: float
    is_confident: bool        # True if similarity >= CONFIDENCE_THRESHOLD


# ──────────────────────────────────────────────
# EmbeddingIndustryClassifier
# ──────────────────────────────────────────────
class EmbeddingIndustryClassifier:
    """
    Classify a company description against the taxonomy_library.

    The SentenceTransformer model is passed in (loaded once externally).
    Call load(conn) once after instantiation to pull taxonomy vectors.
    """

    def __init__(self, model: SentenceTransformer) -> None:
        self._model = model
        self._taxonomy_matrix: Optional[np.ndarray] = None
        self._macro_industries: list[str] = []
        self._sub_industries: list[str] = []
        self._loaded = False

    def load(self, conn: psycopg2.extensions.connection) -> int:
        """
        Load all taxonomy vectors from PostgreSQL into memory.

        Returns the number of taxonomy entries loaded.
        Must be called once before classify().
        """
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT macro_industry, sub_industry, embedding_vector
                    FROM taxonomy_library
                    WHERE embedding_vector IS NOT NULL
                    ORDER BY sub_industry
                    """
                )
                rows = cur.fetchall()

            if not rows:
                log.warning("taxonomy_empty", msg="No vectors found in taxonomy_library. Run build_taxonomy.py first.")
                self._loaded = False
                return 0

            self._macro_industries = [r["macro_industry"] for r in rows]
            self._sub_industries   = [r["sub_industry"]   for r in rows]

            # Build matrix: shape (N_taxonomy, embedding_dim)
            vectors = []
            for r in rows:
                vec = r["embedding_vector"]
                if isinstance(vec, list):
                    vectors.append(np.array(vec, dtype=np.float32))
                else:
                    vectors.append(np.zeros(384, dtype=np.float32))

            self._taxonomy_matrix = np.vstack(vectors)  # (N, 384)

            # L2-normalise rows for efficient cosine similarity via dot product
            norms = np.linalg.norm(self._taxonomy_matrix, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)  # avoid div-by-zero
            self._taxonomy_matrix = self._taxonomy_matrix / norms

            self._loaded = True
            log.info("taxonomy_loaded", count=len(rows))
            return len(rows)

        except Exception as e:
            log.error("taxonomy_load_failed", error=str(e))
            self._loaded = False
            return 0

    def classify(self, description: str) -> ClassificationResult:
        """
        Find the best-matching taxonomy entry for a company description.

        Args:
            description: Company description text (from extraction).

        Returns:
            ClassificationResult with macro/sub industry and similarity score.
        """
        empty: ClassificationResult = {
            "macro_industry": None,
            "sub_industry": None,
            "similarity_score": 0.0,
            "is_confident": False,
        }

        if not self._loaded or self._taxonomy_matrix is None:
            return empty

        if not description or len(description.strip()) < 10:
            return empty

        try:
            # Encode and normalise the company description
            vec = self._model.encode(
                [description.strip()],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )                              # shape: (1, 384)

            # Dot product with normalised taxonomy matrix = cosine similarity
            similarities: np.ndarray = self._taxonomy_matrix @ vec.T   # (N, 1)
            similarities = similarities.flatten()

            best_idx = int(np.argmax(similarities))
            best_score = float(similarities[best_idx])

            return ClassificationResult(
                macro_industry=self._macro_industries[best_idx],
                sub_industry=self._sub_industries[best_idx],
                similarity_score=round(best_score, 4),
                is_confident=best_score >= CONFIDENCE_THRESHOLD,
            )

        except Exception as e:
            log.warning("classify_failed", error=str(e))
            return empty

    def top_n(self, description: str, n: int = 5) -> list[dict]:
        """
        Return the top-N taxonomy matches for a description.

        Useful for debugging classification quality.
        """
        if not self._loaded or self._taxonomy_matrix is None or not description:
            return []
        try:
            vec = self._model.encode(
                [description.strip()],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            similarities = (self._taxonomy_matrix @ vec.T).flatten()
            top_idxs = np.argsort(similarities)[::-1][:n]
            return [
                {
                    "rank": i + 1,
                    "macro_industry": self._macro_industries[idx],
                    "sub_industry": self._sub_industries[idx],
                    "similarity": round(float(similarities[idx]), 4),
                }
                for i, idx in enumerate(top_idxs)
            ]
        except Exception:
            return []

    @property
    def is_ready(self) -> bool:
        """True if the classifier has loaded taxonomy vectors."""
        return self._loaded
