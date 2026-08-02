"""
Company Intelligence Platform — Keyword Quality Filter.

Filters raw TF-IDF keyword candidates using 3 rules:
  1. Minimum 3 words in the phrase
  2. Not in the generic marketing blocklist
  3. Semantic similarity to company description >= 0.35

Usage:
    from extraction.keyword_filter import KeywordQualityFilter
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer('all-MiniLM-L6-v2')
    kf = KeywordQualityFilter()
    clean = kf.filter(raw_keywords, description, model)
"""

from typing import Optional
import numpy as np
from sentence_transformers import SentenceTransformer

# ──────────────────────────────────────────────
# Generic marketing blocklist
# ──────────────────────────────────────────────
GENERIC_BLOCKLIST: set[str] = {
    # Generic service words
    "solution", "solutions", "service", "services", "platform", "platforms",
    "tool", "tools", "system", "systems", "provider", "providers",
    # Marketing superlatives
    "leader", "leading", "innovative", "innovation", "best", "world class",
    "global", "international", "trusted", "experienced", "professional",
    "expert", "experts", "dedicated", "comprehensive", "seamless",
    "cutting edge", "cutting-edge", "state of art", "state of the art",
    "one stop", "full service", "end to end", "end-to-end", "turn key",
    "turnkey", "next generation", "next-generation",
    # Filler phrases
    "mission", "vision", "values", "about us", "contact us", "learn more",
    "click here", "read more", "find out more", "get started", "sign up",
    "privacy policy", "terms of service", "terms and conditions",
    "all rights reserved", "copyright", "cookie policy",
    "frequently asked questions", "faq",
    # Generic company descriptors
    "company overview", "who we are", "what we do", "our team",
    "our story", "our mission", "our vision", "our values",
    "home page", "welcome", "thank you",
}


# ──────────────────────────────────────────────
# KeywordQualityFilter
# ──────────────────────────────────────────────
class KeywordQualityFilter:
    """
    Filters keyword candidates using length, blocklist, and semantic similarity.

    The sentence-transformers model must be passed as an argument
    (loaded ONCE at script startup — never inside this class).
    """

    SIMILARITY_THRESHOLD: float = 0.35
    MAX_KEYWORDS: int = 15
    MIN_WORDS: int = 3

    def filter(
        self,
        keywords: list[str],
        description: str,
        model: SentenceTransformer,
    ) -> list[str]:
        """
        Apply all 3 quality filters and return the best keywords.

        Args:
            keywords:    Raw keyword candidates (from TF-IDF).
            description: Company description text for semantic comparison.
            model:       Pre-loaded SentenceTransformer (all-MiniLM-L6-v2).

        Returns:
            Filtered list of up to MAX_KEYWORDS high-quality keywords.
        """
        if not keywords:
            return []

        # Rule 1: minimum word count
        step1 = [kw for kw in keywords if len(kw.split()) >= self.MIN_WORDS]

        # Rule 2: not in the generic blocklist
        step2 = [kw for kw in step1 if not self._is_generic(kw)]

        if not step2:
            return []

        # Rule 3: semantic similarity to description
        if not description or len(description.strip()) < 10:
            # No description to compare against — keep step2 as-is
            return step2[: self.MAX_KEYWORDS]

        step3 = self._filter_by_similarity(step2, description, model)

        return step3[: self.MAX_KEYWORDS]

    # ── Private helpers ──────────────────────────
    def _is_generic(self, keyword: str) -> bool:
        """Return True if the keyword (or any word in it) is purely generic."""
        kw_lower = keyword.lower().strip()
        # Exact match against blocklist
        if kw_lower in GENERIC_BLOCKLIST:
            return True
        # Check if the entire phrase is made up of blocklisted words
        words = kw_lower.split()
        if all(w in GENERIC_BLOCKLIST for w in words):
            return True
        return False

    def _filter_by_similarity(
        self,
        keywords: list[str],
        description: str,
        model: SentenceTransformer,
    ) -> list[str]:
        """
        Keep only keywords with cosine similarity >= threshold to description.

        Encodes all keywords in a single batch for efficiency.
        """
        try:
            desc_vec = model.encode(
                [description],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            kw_vecs = model.encode(
                keywords,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=64,
            )

            # Cosine similarity: since vectors are L2-normalised, dot product = cosine sim
            similarities: np.ndarray = kw_vecs @ desc_vec.T     # shape: (N, 1)
            similarities = similarities.flatten()

            qualified = [
                kw for kw, sim in zip(keywords, similarities)
                if float(sim) >= self.SIMILARITY_THRESHOLD
            ]

            # Sort by descending similarity
            scored = sorted(
                zip(qualified, [float(s) for s in similarities if float(s) >= self.SIMILARITY_THRESHOLD]),
                key=lambda x: -x[1],
            )
            return [kw for kw, _ in scored]

        except Exception:
            # If encoding fails, fall back to unfiltered keywords
            return keywords
