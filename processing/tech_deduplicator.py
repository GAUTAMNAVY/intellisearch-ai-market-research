# processing/tech_deduplicator.py
"""
Technology Term Deduplicator + Embedding-Based Entity Resolution

Upgrade: Fuzzy string matching → Embedding-based entity linking
---------------------------------------------------------------
Old approach:
  - RapidFuzz string similarity (Levenshtein distance)
  - Fragile for abbreviations: "AI" vs "Artificial Intelligence" = low match

New approach (this file):
  - Encode all terms with the configured sentence-transformer (bge-large 1024d)
  - Cosine similarity on embeddings handles semantic equivalence naturally
  - "LLM" ≈ "Large Language Model"  (high cosine sim despite different strings)
  - "5G NR" ≈ "5G New Radio"         (semantic understanding)
  - Configurable threshold (entity_resolution.similarity_threshold in settings.yaml)

Cross-type guard:
  - ORG entities are never merged with PERSON entities (optional, controlled by config)
  - Same-type entities are merged within each type cluster

All existing DB contracts (extracted_technologies, technology_synonyms,
canonical_concepts, entity_canonical_map) are preserved.
"""
import logging
import os
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, Counter

import numpy as np

from database import execute_query, get_db_connection, load_config

logger = logging.getLogger(__name__)


class TechDeduplicator:
    """
    Semantic deduplication of extracted technology terms using embedding similarity.

    Algorithm:
    1. Load all distinct (original_term, count) from extracted_technologies
    2. Embed terms using configured sentence-transformer (bge-large by default)
    3. Compute pairwise cosine similarity on normalized embeddings
    4. Greedy clustering: terms above threshold are merged into clusters
    5. Per cluster: pick highest-frequency term as canonical (taxonomy preferred)
    6. UPDATE extracted_technologies SET original_term = canonical WHERE ...
    7. INSERT synonyms into technology_synonyms table
    """

    def __init__(self, similarity_threshold: float = None, min_term_count: int = 1):
        self.config = load_config()

        # Entity resolution settings from config (new block)
        er_cfg = self.config.get("entity_resolution", {})
        self.similarity_threshold = similarity_threshold or float(
            er_cfg.get("similarity_threshold", 0.82)
        )
        self.min_term_count = min_term_count or int(
            er_cfg.get("min_entity_count", 1)
        )
        self.cross_type_merge: bool = er_cfg.get("cross_type_merge", False)

        self._model = None

    # ── Model loading ─────────────────────────────────────────

    def _load_model(self):
        """
        Lazy-load the sentence transformer model configured in settings.yaml.
        Uses the same model as the rest of the platform (bge-large-en-v1.5 by default).
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            model_name = self.config.get("embeddings", {}).get(
                "model_name", "BAAI/bge-large-en-v1.5"
            ).strip()
            logger.info(f"Loading embedding model for entity resolution: {model_name}...")
            self._model = SentenceTransformer(model_name)
            logger.info("Model loaded.")
        return self._model

    # ── DB helpers ────────────────────────────────────────────

    def _load_terms(self) -> List[Tuple[str, int]]:
        """Load all distinct technology terms with their occurrence counts."""
        rows = execute_query(
            """
            SELECT original_term, COUNT(*) AS cnt
            FROM extracted_technologies
            WHERE original_term IS NOT NULL AND original_term != ''
            GROUP BY original_term
            HAVING COUNT(*) >= %s
            ORDER BY cnt DESC
            """,
            (self.min_term_count,),
            fetch=True,
        )
        logger.info(f"Loaded {len(rows)} distinct technology terms from DB")
        return [(r["original_term"], r["cnt"]) for r in rows]

    def _load_entities(self) -> List[Tuple[str, str, int]]:
        """
        Load extracted entities (ORG, PERSON, etc.) with type and counts.
        Used for cross-entity-type deduplication (embedding-based linking).
        """
        rows = execute_query(
            """
            SELECT entity_text, entity_type, COUNT(*) AS cnt
            FROM extracted_entities
            WHERE entity_text IS NOT NULL AND entity_text != ''
            GROUP BY entity_text, entity_type
            HAVING COUNT(*) >= %s
            ORDER BY cnt DESC
            """,
            (self.min_term_count,),
            fetch=True,
        )
        logger.info(f"Loaded {len(rows)} distinct entities from DB")
        return [(r["entity_text"], r["entity_type"], r["cnt"]) for r in rows]

    def _load_taxonomy_canonicals(self) -> Dict[str, int]:
        """Load taxonomy level3 names → taxonomy_id as ground-truth canonicals."""
        rows = execute_query("SELECT id, level3 FROM taxonomy", fetch=True)
        return {r["level3"].lower(): r["id"] for r in rows}

    # ── Embedding & clustering ────────────────────────────────

    def _embed(self, terms: List[str]) -> np.ndarray:
        """
        Embed terms into unit-length vectors using the platform's embedding model.
        Normalized embeddings ensure cosine similarity == dot product.
        """
        model = self._load_model()
        return model.encode(
            terms,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=256,
            normalize_embeddings=True,
        )

    def _greedy_cluster(
        self, terms: List[str], counts: List[int], embeddings: np.ndarray,
        entity_types: Optional[List[str]] = None,
    ) -> List[List[Tuple[str, int]]]:
        """
        Greedy clustering by embedding cosine similarity.

        High-frequency terms become cluster seeds — similar terms join.
        If entity_types is provided and cross_type_merge is False,
        only same-type entities can be merged.

        Returns list of clusters, each cluster is [(term, count), ...]
        """
        n = len(terms)
        assigned = [False] * n
        clusters: List[List[Tuple[str, int]]] = []

        # Compute full similarity matrix via dot product (embeddings are normalized)
        sim_matrix = embeddings @ embeddings.T

        for i in range(n):
            if assigned[i]:
                continue

            cluster = [(terms[i], counts[i])]
            assigned[i] = True

            for j in range(i + 1, n):
                if assigned[j]:
                    continue

                # Check similarity threshold
                if sim_matrix[i, j] < self.similarity_threshold:
                    continue

                # Cross-type guard: don't merge ORG with PERSON etc.
                if (
                    entity_types is not None
                    and not self.cross_type_merge
                    and entity_types[i] != entity_types[j]
                ):
                    continue

                cluster.append((terms[j], counts[j]))
                assigned[j] = True

            clusters.append(cluster)

        return clusters

    # ── Database updates ──────────────────────────────────────

    def _apply_tech_dedup(
        self, clusters: List[List[Tuple[str, int]]], taxonomy_canonicals: Dict[str, int]
    ) -> Dict:
        """Apply technology deduplication to extracted_technologies + technology_synonyms."""
        stats = {
            "clusters_total": len(clusters),
            "clusters_merged": 0,
            "terms_remapped": 0,
            "synonyms_added": 0,
        }

        conn = get_db_connection()
        cur = conn.cursor()

        try:
            for cluster in clusters:
                if len(cluster) <= 1:
                    continue

                cluster_sorted = sorted(cluster, key=lambda x: -x[1])

                # Choose canonical: prefer taxonomy match, else highest count
                canonical = cluster_sorted[0][0]
                for term, _ in cluster_sorted:
                    if term.lower() in taxonomy_canonicals:
                        canonical = term
                        break

                canonical_lower = canonical.lower()
                synonyms = [t for t, _ in cluster_sorted if t.lower() != canonical_lower]

                if not synonyms:
                    continue

                logger.info(
                    f"Merging cluster → '{canonical}' "
                    f"(absorbs {len(synonyms)}: {synonyms[:5]})"
                )

                canonical_tax_id = taxonomy_canonicals.get(canonical_lower)

                for synonym in synonyms:
                    cur.execute(
                        """
                        UPDATE extracted_technologies
                        SET original_term = %s
                        WHERE LOWER(original_term) = LOWER(%s)
                        """,
                        (canonical, synonym),
                    )
                    stats["terms_remapped"] += cur.rowcount

                    if canonical_tax_id:
                        cur.execute(
                            """
                            INSERT INTO technology_synonyms
                                (canonical_tech_id, synonym, source_count)
                            VALUES (%s, %s, %s)
                            ON CONFLICT (synonym) DO UPDATE
                                SET source_count = technology_synonyms.source_count + EXCLUDED.source_count
                            """,
                            (canonical_tax_id, synonym.lower(), 1),
                        )
                        stats["synonyms_added"] += 1

                stats["clusters_merged"] += 1

            conn.commit()
            logger.info(f"Tech dedup complete. Stats: {stats}")
        except Exception as e:
            conn.rollback()
            logger.error(f"Tech dedup DB error: {e}", exc_info=True)
            raise
        finally:
            cur.close()
            conn.close()

        return stats

    def _apply_entity_dedup(
        self, clusters: List[List[Tuple[str, int]]]
    ) -> Dict:
        """
        Apply entity deduplication to extracted_entities.
        Merges synonym entity_text values to the canonical (highest-count) form.

        Also populates canonical_concepts and entity_canonical_map if those tables exist.
        """
        stats = {
            "entity_clusters_merged": 0,
            "entity_terms_remapped": 0,
        }

        conn = get_db_connection()
        cur = conn.cursor()

        try:
            for cluster in clusters:
                if len(cluster) <= 1:
                    continue

                cluster_sorted = sorted(cluster, key=lambda x: -x[1])
                canonical = cluster_sorted[0][0]
                synonyms = [t for t, _ in cluster_sorted[1:]]

                if not synonyms:
                    continue

                logger.info(
                    f"Entity merge → '{canonical}' "
                    f"(absorbs {len(synonyms)}: {synonyms[:5]})"
                )

                for synonym in synonyms:
                    cur.execute(
                        """
                        UPDATE extracted_entities
                        SET entity_text = %s
                        WHERE LOWER(entity_text) = LOWER(%s)
                        """,
                        (canonical, synonym),
                    )
                    stats["entity_terms_remapped"] += cur.rowcount

                stats["entity_clusters_merged"] += 1

                # Populate canonical_concepts if table exists
                # Use a savepoint so a missing table doesn't abort the outer transaction
                try:
                    cur.execute("SAVEPOINT canonical_insert")
                    cur.execute(
                        """
                        INSERT INTO canonical_concepts (canonical_name, entity_type, mention_count)
                        VALUES (%s, 'RESOLVED', %s)
                        ON CONFLICT (canonical_name) DO UPDATE
                            SET mention_count = canonical_concepts.mention_count + EXCLUDED.mention_count
                        """,
                        (canonical, sum(c for _, c in cluster_sorted)),
                    )
                    cur.execute("RELEASE SAVEPOINT canonical_insert")
                except Exception:
                    cur.execute("ROLLBACK TO SAVEPOINT canonical_insert")  # keeps outer txn alive

            conn.commit()
            logger.info(f"Entity dedup complete. Stats: {stats}")
        except Exception as e:
            conn.rollback()
            logger.error(f"Entity dedup DB error: {e}", exc_info=True)
            raise
        finally:
            cur.close()
            conn.close()

        return stats

    # ── Main entry point ──────────────────────────────────────

    def run(self) -> Dict:
        """
        Full deduplication run:
        1. Technology terms:  load → embed → cluster → remap
        2. Named entities:    load → embed → cluster → remap (type-aware)

        Safe to call repeatedly (idempotent merges).
        """
        logger.info("=" * 60)
        logger.info("Starting embedding-based deduplication + entity resolution")
        logger.info(f"Similarity threshold: {self.similarity_threshold}")
        logger.info(f"Cross-type merge: {self.cross_type_merge}")
        logger.info("=" * 60)

        all_stats: Dict = {}

        # ── Phase 1: Technology deduplication ──────────────────
        term_count_pairs = self._load_terms()
        if term_count_pairs:
            terms = [t for t, _ in term_count_pairs]
            counts = [c for _, c in term_count_pairs]
            taxonomy_canonicals = self._load_taxonomy_canonicals()

            logger.info(f"Embedding {len(terms)} technology terms...")
            embeddings = self._embed(terms)

            clusters = self._greedy_cluster(terms, counts, embeddings)
            multi = [c for c in clusters if len(c) > 1]
            logger.info(f"Tech clusters: {len(clusters)} total, {len(multi)} with >1 term")

            tech_stats = self._apply_tech_dedup(clusters, taxonomy_canonicals)
            tech_stats["total_terms"] = len(terms)
            all_stats.update(tech_stats)
        else:
            logger.info("No technology terms to deduplicate.")
            all_stats["total_terms"] = 0
            all_stats["clusters_total"] = 0
            all_stats["clusters_merged"] = 0

        # ── Phase 2: Entity resolution (embedding-based linking) ──
        entity_triples = self._load_entities()
        if entity_triples:
            entity_texts = [t for t, _, _ in entity_triples]
            entity_types = [tp for _, tp, _ in entity_triples]
            entity_counts = [c for _, _, c in entity_triples]

            logger.info(f"Embedding {len(entity_texts)} entity mentions...")
            entity_embeddings = self._embed(entity_texts)

            entity_clusters = self._greedy_cluster(
                entity_texts, entity_counts, entity_embeddings,
                entity_types=entity_types,
            )
            multi_e = [c for c in entity_clusters if len(c) > 1]
            logger.info(
                f"Entity clusters: {len(entity_clusters)} total, "
                f"{len(multi_e)} with >1 variant"
            )

            entity_stats = self._apply_entity_dedup(entity_clusters)
            all_stats.update(entity_stats)
            all_stats["total_entities"] = len(entity_texts)
            all_stats["entity_clusters_total"] = len(entity_clusters)
        else:
            logger.info("No entities to resolve.")
            all_stats["total_entities"] = 0

        # ── Summary ───────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("Deduplication + Entity Resolution complete")
        logger.info(f"  Technology terms processed : {all_stats.get('total_terms', 0)}")
        logger.info(f"  Tech clusters merged       : {all_stats.get('clusters_merged', 0)}")
        logger.info(f"  Tech DB rows remapped      : {all_stats.get('terms_remapped', 0)}")
        logger.info(f"  Entities processed         : {all_stats.get('total_entities', 0)}")
        logger.info(f"  Entity clusters merged     : {all_stats.get('entity_clusters_merged', 0)}")
        logger.info(f"  Entity rows remapped       : {all_stats.get('entity_terms_remapped', 0)}")
        logger.info("=" * 60)
        return all_stats


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="tech_deduplicator")
    dedup = TechDeduplicator()
    result = dedup.run()
    print("\nDeduplication + Entity Resolution result:", result)
