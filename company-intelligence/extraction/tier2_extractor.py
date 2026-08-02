"""
Company Intelligence Platform — Tier 2 NLP Extractor.

Fills gaps left by Tier 1 using:
  2a. spaCy NER (GPE → location, DATE → founding, CARDINAL → employees)
  2b. TF-IDF keyword extraction (scikit-learn)
  2c. Embedding industry classifier (all-MiniLM-L6-v2 + taxonomy_library)
  2d. Keyword quality filter

All models are passed in at construction (loaded ONCE externally).
This class is stateless between calls.
"""

import re
from typing import Optional

import spacy
from spacy.language import Language
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

from extraction.tier1_extractor import (
    ExtractedFields, MERGEABLE_FIELDS, COUNTRY_CODE_MAP,
    map_employee_count, _to_int,
)
from extraction.embedding_classifier import EmbeddingIndustryClassifier
from extraction.keyword_filter import KeywordQualityFilter

import structlog
log = structlog.get_logger()

# ── Location proximity keywords ──────────────────────────
HQ_PROXIMITY_WORDS = {
    "office", "based", "located", "location", "headquartered",
    "hq", "headquarters", "head office", "registered",
}

# ── CARDINAL proximity keywords (for employee count) ─────
EMPLOYEE_PROXIMITY_WORDS = {
    "employee", "employees", "staff", "people", "team",
    "headcount", "workforce", "member", "members", "professional",
}

# ── Date proximity keywords (for founding year) ──────────
FOUNDING_PROXIMITY_WORDS = {
    "founded", "established", "since", "est", "incorporated",
    "started", "launched", "began", "inception",
}

# ── Simple country name → code lookup (no pycountry dep needed) ─
COUNTRY_NAME_TO_CODE: dict[str, str] = {v.lower(): k for k, v in COUNTRY_CODE_MAP.items()}
COUNTRY_NAME_TO_CODE.update({
    "usa": "US", "u.s.a": "US", "u.s.": "US", "america": "US",
    "uk": "GB", "u.k.": "GB", "britain": "GB", "great britain": "GB",
    "uae": "AE", "emirates": "AE",
})


class Tier2Extractor:
    """
    NLP-based extractor using spaCy NER + TF-IDF + embedding classifier.

    Constructor receives pre-loaded models — never loads inside a loop.
    """

    def __init__(
        self,
        spacy_model: Language,
        sentence_model: SentenceTransformer,
        classifier: EmbeddingIndustryClassifier,
    ) -> None:
        self._nlp = spacy_model
        self._sentence_model = sentence_model
        self._classifier = classifier
        self._kw_filter = KeywordQualityFilter()

    # ────────────────────────────────────────────────────────
    # 2a. spaCy NER
    # ────────────────────────────────────────────────────────
    def extract_ner(self, body_text: str) -> ExtractedFields:
        """
        Run spaCy NER pipeline on body_text.

        Extracts: hq_city, hq_country, founded_year, employee_range.
        Uses proximity rules to improve accuracy.
        """
        result: ExtractedFields = {}
        if not body_text or len(body_text.strip()) < 20:
            return result

        try:
            doc = self._nlp(body_text[:10_000])   # cap for speed
        except Exception as e:
            log.warning("spacy_failed", error=str(e))
            return result

        tokens = [t.text.lower() for t in doc]

        # ── Location (GPE) ───────────────────────
        hq_city_candidate: Optional[str] = None
        hq_country_candidate: Optional[str] = None

        for ent in doc.ents:
            if ent.label_ != "GPE":
                continue
            # Check proximity to HQ-related words
            start_i, end_i = ent.start, ent.end
            window = tokens[max(0, start_i - 8): end_i + 8]
            near_hq = any(w in window for w in HQ_PROXIMITY_WORDS)

            gpe_text = ent.text.strip()

            # Try to resolve as country
            code = self._resolve_country(gpe_text)
            if code:
                if hq_country_candidate is None or near_hq:
                    hq_country_candidate = COUNTRY_CODE_MAP.get(code, gpe_text)
                    result["hq_country_code"] = code
                    result["hq_country"] = hq_country_candidate
            else:
                # Treat as city
                if hq_city_candidate is None or near_hq:
                    hq_city_candidate = gpe_text
                    result["hq_city"] = gpe_text[:200]

            if hq_city_candidate and hq_country_candidate:
                break  # Both found — stop scanning

        # ── Founded year (DATE) ──────────────────
        best_year: Optional[int] = None
        best_near: bool = False

        for ent in doc.ents:
            if ent.label_ != "DATE":
                continue
            year_match = re.search(r"\b(1[89]\d{2}|20[0-2]\d)\b", ent.text)
            if not year_match:
                continue
            year = int(year_match.group(1))
            if not (1800 < year <= 2026):
                continue

            start_i = ent.start
            window = tokens[max(0, start_i - 6): ent.end + 6]
            near_founding = any(w in window for w in FOUNDING_PROXIMITY_WORDS)

            if best_year is None or (near_founding and not best_near):
                best_year = year
                best_near = near_founding

        if best_year:
            result["founded_year"] = best_year

        # ── Employee count (CARDINAL) ────────────
        for ent in doc.ents:
            if ent.label_ != "CARDINAL":
                continue
            n = _to_int(ent.text.replace(",", "").replace("+", ""))
            if n is None or not (1 < n < 10_000_000):
                continue

            window = tokens[max(0, ent.start - 10): ent.end + 10]
            near_employee = any(w in window for w in EMPLOYEE_PROXIMITY_WORDS)
            if near_employee:
                emp_range = map_employee_count(n)
                if emp_range:
                    result["employee_range"] = emp_range
                    break

        return result

    # ────────────────────────────────────────────────────────
    # 2b. TF-IDF keywords
    # ────────────────────────────────────────────────────────
    def extract_keywords(
        self,
        body_text: str,
        corpus: list[str],
    ) -> list[str]:
        """
        Extract top keyword ngrams using TF-IDF against a page corpus.

        Args:
            body_text: The company's body text.
            corpus:    All body texts available (for IDF weighting).

        Returns:
            Up to 20 raw keyword candidates (before quality filter).
        """
        if not body_text or len(body_text.split()) < 20:
            return []

        # Need at least 2 documents for meaningful IDF
        full_corpus = list(corpus) + [body_text]
        if len(full_corpus) < 2:
            return []

        try:
            vectorizer = TfidfVectorizer(
                ngram_range=(2, 4),
                max_df=0.85,
                min_df=1,
                stop_words="english",
                analyzer="word",
                max_features=50_000,
            )
            tfidf_matrix = vectorizer.fit_transform(full_corpus)
            feature_names = vectorizer.get_feature_names_out()

            # Last row = company being extracted
            company_vec = tfidf_matrix[-1].toarray().flatten()
            top_idxs = company_vec.argsort()[::-1][:20]

            keywords = [
                str(feature_names[i])
                for i in top_idxs
                if company_vec[i] > 0
            ]
            return keywords

        except Exception as e:
            log.warning("tfidf_failed", error=str(e))
            return []

    # ────────────────────────────────────────────────────────
    # 2c. Industry classification
    # ────────────────────────────────────────────────────────
    def classify_industry(self, description: str) -> ExtractedFields:
        """
        Run embedding-based industry classification.

        Returns ExtractedFields with macro_industry and sub_industry if
        similarity is above the confidence threshold.
        """
        result: ExtractedFields = {}
        if not self._classifier.is_ready or not description:
            return result

        classification = self._classifier.classify(description)
        if classification["is_confident"]:
            result["macro_industry"] = classification["macro_industry"]
            result["sub_industry"] = classification["sub_industry"]

        return result

    # ────────────────────────────────────────────────────────
    # Full Tier 2 extraction
    # ────────────────────────────────────────────────────────
    def extract(
        self,
        raw_crawl: dict,
        tier1_fields: ExtractedFields,
        corpus: list[str],
    ) -> tuple[ExtractedFields, list[str]]:
        """
        Run full Tier 2 pipeline on a raw crawl record.

        Args:
            raw_crawl:    Row dict from raw_crawls table.
            tier1_fields: Already extracted Tier 1 data (merged).
            corpus:       All available body_texts for TF-IDF IDF weighting.

        Returns:
            (merged_fields, filtered_keywords)
        """
        body_text = raw_crawl.get("body_text") or ""
        description = tier1_fields.get("description") or ""

        # 2a — NER
        ner_fields = self.extract_ner(body_text)

        # 2b — TF-IDF keywords
        raw_keywords = self.extract_keywords(body_text, corpus)

        # 2c — Industry classification (use description if available)
        classify_text = description or body_text[:500]
        industry_fields = self.classify_industry(classify_text)

        # 2d — Keyword quality filter
        filtered_keywords: list[str] = []
        if raw_keywords:
            filtered_keywords = self._kw_filter.filter(
                raw_keywords,
                classify_text,
                self._sentence_model,
            )

        # Merge Tier 1 + NER + Industry (Tier 1 takes absolute priority)
        # Order: tier1 → industry_classification → ner
        merged: ExtractedFields = {}
        for field in MERGEABLE_FIELDS:
            for source in [tier1_fields, industry_fields, ner_fields]:
                val = source.get(field)
                if val is not None and val != "" and val != []:
                    merged[field] = val  # type: ignore[literal-required]
                    break

        # Pass through emails/phones from Tier 1
        merged["emails"] = tier1_fields.get("emails") or []
        merged["phone_numbers"] = tier1_fields.get("phone_numbers") or []

        return merged, filtered_keywords

    # ── Private helpers ──────────────────────────
    def _resolve_country(self, gpe_text: str) -> Optional[str]:
        """Try to resolve a GPE entity text to an ISO country code."""
        text_lower = gpe_text.lower().strip()

        # Direct lookup
        code = COUNTRY_NAME_TO_CODE.get(text_lower)
        if code:
            return code

        # Partial match (useful for "United States of America" etc)
        for name, c in COUNTRY_NAME_TO_CODE.items():
            if name in text_lower or text_lower in name:
                return c

        # Try pycountry if available
        try:
            import pycountry
            result = pycountry.countries.search_fuzzy(gpe_text)
            if result:
                return result[0].alpha_2
        except Exception:
            pass

        return None
