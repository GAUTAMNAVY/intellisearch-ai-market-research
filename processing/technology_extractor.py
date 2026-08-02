# processing/technology_extractor.py

import os
import json
import logging
import requests
import re
import time
import numpy as np
from typing import List, Dict, Tuple, Optional
from database import execute_query, load_config
from dotenv import load_dotenv
load_dotenv(override=True)  # override=True ensures .env always wins over stale system env vars

logger = logging.getLogger(__name__)

# ── TAXONOMY VECTOR CACHE ─────────────────────────────────────

# Cache is stored as a numpy .npz archive (vectors + metadata).
# We deliberately avoid pickle to prevent arbitrary-code-execution risk from
# a tampered cache file. np.load(..., allow_pickle=False) guarantees that only
# plain numpy arrays are deserialised.
TAXONOMY_CACHE_PATH = os.path.join(os.path.dirname(__file__), 'taxonomy_vectors.npz')
# Legacy pickle path (pre-safe-cache). If present it is ignored & removed so
# we never execute untrusted pickle payloads on disk.
_LEGACY_PICKLE_CACHE_PATH = os.path.join(os.path.dirname(__file__), 'taxonomy_vectors.pkl')

# BGE models require a specific instruction prefix for queries (not for stored docs).
# See: https://huggingface.co/BAAI/bge-small-en-v1.5
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class TaxonomyVectorCache:
    """
    Embeds all taxonomy rows once using sentence-transformers and caches to disk.
    On subsequent runs, loads from .pkl file instantly.

    Cache is invalidated automatically if:
    - Taxonomy size changes (new entries added)
    - Embedding model name changes (e.g. MiniLM -> BGE)
    """

    def __init__(self, taxonomy: List[Dict], model_name: str = 'BAAI/bge-small-en-v1.5'):
        self.taxonomy = taxonomy
        self.model_name = model_name
        self.model = None
        self.taxonomy_vectors = None
        self._build_or_load_cache()

    def _build_or_load_cache(self):
        """Load from cache file if exists and still valid, otherwise embed and save.

        Uses numpy's .npz format with allow_pickle=False for safe deserialisation.
        Any legacy .pkl cache on disk is removed without being read.
        """
        # Proactively remove any legacy pickle cache so it can never be loaded.
        if os.path.exists(_LEGACY_PICKLE_CACHE_PATH):
            try:
                os.remove(_LEGACY_PICKLE_CACHE_PATH)
                logger.info(
                    f"Removed legacy pickle cache at {_LEGACY_PICKLE_CACHE_PATH} "
                    f"(unsafe format — rebuilding as .npz)."
                )
            except Exception as e:
                logger.warning(f"Could not remove legacy pickle cache: {e}")

        if os.path.exists(TAXONOMY_CACHE_PATH):
            try:
                # allow_pickle=False → only plain numpy arrays can be loaded,
                # eliminating arbitrary-code-execution risk from a tampered file.
                with np.load(TAXONOMY_CACHE_PATH, allow_pickle=False) as cached:
                    cached_count = int(cached['count'].item())
                    cached_model = str(cached['model_name'].item())
                    cached_vectors = cached['vectors']

                cache_valid = (
                    cached_count == len(self.taxonomy)
                    and cached_model == self.model_name
                )
                if cache_valid:
                    self.taxonomy_vectors = cached_vectors
                    logger.info(
                        f"Loaded taxonomy vector cache ({len(self.taxonomy)} entries, "
                        f"model={self.model_name})"
                    )
                    return
                else:
                    reason = (
                        "taxonomy size changed"
                        if cached_count != len(self.taxonomy)
                        else f"model changed ({cached_model} -> {self.model_name})"
                    )
                    logger.info(f"Cache invalidated: {reason}. Rebuilding...")
            except Exception as e:
                logger.warning(f"Cache load failed: {e}. Rebuilding...")

        # Build fresh embeddings — BGE models encode documents without prefix
        self._load_model()
        texts = [
            f"{t['canonical_name']} {t.get('level1', '')} {t.get('level2', '')} {t.get('level3', '')}"
            for t in self.taxonomy
        ]
        logger.info(f"Embedding {len(texts)} taxonomy entries with model={self.model_name}...")
        self.taxonomy_vectors = self.model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True
        )

        # Save to disk as a safe .npz archive. Scalars are stored as 0-d numpy
        # arrays so they round-trip without pickle.
        try:
            np.savez(
                TAXONOMY_CACHE_PATH,
                vectors=np.asarray(self.taxonomy_vectors),
                count=np.asarray(len(self.taxonomy)),
                model_name=np.asarray(self.model_name),
            )
            logger.info(f"Taxonomy vector cache saved to {TAXONOMY_CACHE_PATH}")
        except Exception as e:
            logger.warning(f"Failed to write taxonomy cache: {e}")

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)

    def get_relevant_taxonomy(self, article_text: str, threshold: float = 0.35,
                              min_results: int = 5, max_results: int = 35) -> List[Dict]:
        """
        Build a richer query from the article text, then find taxonomy entries
        above the similarity threshold.

        Query strategy (improved over naive first-200-chars):
          - Take the first 500 chars (intro/abstract) — captures the main topic.
          - Append the last 200 chars (conclusion) — often names key technologies.
          - Together this gives a better cross-section than title-only matching.

        BGE models use a special query prefix for retrieval (not for documents).

        Rules:
        - Only entries with cosine similarity >= threshold are included.
        - At least min_results entries always returned (safety net for short articles).
        - At most max_results entries (token cost control).
        """
        self._load_model()

        # ── Use the full article for a richer taxonomy query ───────────────
        # First 1500 chars cover the intro/abstract; last 500 capture the
        # conclusion which often explicitly names the core technologies.
        intro = article_text[:1500].strip()
        conclusion = article_text[-500:].strip() if len(article_text) > 2000 else ""
        query_text = intro + (" " + conclusion if conclusion else "")

        # BGE models need the query prefix for asymmetric search
        uses_bge = 'bge' in self.model_name.lower()
        if uses_bge:
            query_text = BGE_QUERY_PREFIX + query_text

        # normalize_embeddings=True means dot-product == cosine similarity
        query_vec = self.model.encode(
            [query_text], convert_to_numpy=True, normalize_embeddings=True
        )[0]

        # Dot product on unit-normalised vectors = cosine similarity
        similarities = self.taxonomy_vectors @ query_vec

        # Sort by similarity (highest first)
        sorted_indices = np.argsort(similarities)[::-1]

        # Apply threshold filter
        relevant = []
        for idx in sorted_indices:
            if len(relevant) >= max_results:
                break
            if similarities[idx] >= threshold or len(relevant) < min_results:
                relevant.append(self.taxonomy[idx])

        logger.info(
            f"Taxonomy RAG: {len(relevant)} entries (threshold={threshold}, "
            f"top_sim={similarities[sorted_indices[0]]:.3f}, model={self.model_name})"
        )
        return relevant


# ── TOKEN USAGE TRACKER ──────────────────────────────────────

class TokenUsageTracker:
    """
    Tracks cumulative OpenAI token usage for the current pipeline run.
    Logs per-call and session totals with cost estimates.

    gpt-4o-mini pricing (as of 2025):
      Input:  $0.150 per 1M tokens
      Output: $0.600 per 1M tokens
    """

    # gpt-4o-mini pricing per 1M tokens (USD)
    INPUT_COST_PER_1M  = 0.150
    OUTPUT_COST_PER_1M = 0.600

    def __init__(self):
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.total_calls             = 0
        self.total_429s              = 0

    def record(self, usage: dict, article_id: int = None) -> None:
        """
        Call this after every successful API response.
        `usage` is the dict from resp.json()["usage"].
        """
        pt  = usage.get("prompt_tokens", 0)
        ct  = usage.get("completion_tokens", 0)
        tot = usage.get("total_tokens", pt + ct)

        self.total_prompt_tokens     += pt
        self.total_completion_tokens += ct
        self.total_calls             += 1

        # Per-call cost
        call_cost = (pt / 1_000_000) * self.INPUT_COST_PER_1M \
                  + (ct / 1_000_000) * self.OUTPUT_COST_PER_1M

        # Cumulative cost
        session_cost = (
            (self.total_prompt_tokens     / 1_000_000) * self.INPUT_COST_PER_1M
          + (self.total_completion_tokens / 1_000_000) * self.OUTPUT_COST_PER_1M
        )

        article_tag = f" | article_id={article_id}" if article_id else ""
        logger.info(
            f"[TOKEN USAGE]{article_tag} "
            f"prompt={pt:,} completion={ct:,} total={tot:,} "
            f"call_cost=${call_cost:.5f} | "
            f"SESSION: calls={self.total_calls} "
            f"tokens={self.total_prompt_tokens + self.total_completion_tokens:,} "
            f"cost=${session_cost:.4f}"
        )

    def record_429(self) -> None:
        self.total_429s += 1
        logger.warning(
            f"[TOKEN USAGE] 429 rate-limit hit #{self.total_429s} this session. "
            f"Calls so far: {self.total_calls} | "
            f"Tokens so far: {self.total_prompt_tokens + self.total_completion_tokens:,}"
        )

    def summary(self) -> None:
        """Log a final summary at end of pipeline run."""
        session_cost = (
            (self.total_prompt_tokens     / 1_000_000) * self.INPUT_COST_PER_1M
          + (self.total_completion_tokens / 1_000_000) * self.OUTPUT_COST_PER_1M
        )
        logger.info(
            "=" * 60 + "\n"
            f"[TOKEN USAGE SUMMARY]\n"
            f"  Total API calls      : {self.total_calls}\n"
            f"  Total 429 hit        : {self.total_429s}\n"
            f"  Prompt tokens        : {self.total_prompt_tokens:,}\n"
            f"  Completion tokens    : {self.total_completion_tokens:,}\n"
            f"  Grand total tokens   : {self.total_prompt_tokens + self.total_completion_tokens:,}\n"
            f"  Estimated session $  : ${session_cost:.4f}\n"
            + "=" * 60
        )


# Shared session-level tracker (single instance for the whole pipeline run)
_usage_tracker = TokenUsageTracker()


# ── UNIFIED LLM EXTRACTOR ─────────────────────────────────────

class UnifiedLLMExtractor:
    """
    Single API call that extracts BOTH technologies AND entities from an article.
    Uses Taxonomy Vector RAG to only inject relevant taxonomy entries.

    max_chars is read from settings.yaml (extraction.llm_max_chars) so it
    can be tuned without code changes.  Default: 3500 chars.
    """

    def __init__(self, config: Dict):
        rag_cfg = config.get('rag', {})
        ext_cfg = config.get('extraction', {})
        self.openai_key = os.getenv('OPENAI_API_KEY', '') or rag_cfg.get('openai_api_key', '')
        self.openai_model = rag_cfg.get('openai_model', 'gpt-4o-mini')
        self.temperature = rag_cfg.get('temperature', 0.1)
        # Max chars sent to LLM — 120,000 = effectively the full article for
        # all real-world articles. gpt-4o-mini supports 128k tokens (~500k chars).
        # Overridable in settings.yaml if you need a hard cap.
        self.default_max_chars: int = int(ext_cfg.get('llm_max_chars', 120000))
        # Max output tokens — 2500 gives comfortable room for long tech lists
        self.max_output_tokens: int = int(ext_cfg.get('llm_max_output_tokens', 2500))
        self.available = bool(self.openai_key)
        if not self.available:
            logger.error("UnifiedLLMExtractor: OPENAI_API_KEY not set.")

    def extract_all(self, text: str, taxonomy_subset: List[Dict],
                    max_chars: int = None) -> Dict:
        """
        Single API call to extract both technologies and entities.
        Returns: {"technologies": [...], "entities": [...]}

        Args:
            text: Article clean text (full or truncated)
            taxonomy_subset: Pre-filtered taxonomy entries from RAG
            max_chars: Override char limit (defaults to self.default_max_chars
                       which is set from settings.yaml extraction.llm_max_chars)
        """
        if max_chars is None:
            max_chars = self.default_max_chars

        if not self.available or not taxonomy_subset:
            return {"technologies": [], "entities": []}

        # Compact taxonomy format: id: canonical_name [category]
        tax_lines = [
            f"{t['id']}: {t['canonical_name']} [{t.get('level2', '')}]"
            for t in taxonomy_subset
        ]
        tax_str = "\n".join(tax_lines)

        # Send the FULL article — no truncation. gpt-4o-mini's 128k context
        # window easily handles even the longest real-world articles.
        # max_chars acts as a safety cap only (default 120,000).
        article_text = text if len(text) <= max_chars else text[:max_chars]

        prompt = f"""You are a senior technology intelligence analyst. Your job is to read the article below and extract a complete list of technologies mentioned.

══ STEP 1: EXTRACT ALL TECHNOLOGIES (do this first, before looking at any taxonomy) ══

Read the ENTIRE article and list EVERY technology, product, standard, material, chip, protocol,
framework, AI model, or manufacturing process mentioned — no matter how briefly.

Be thorough. Common things analysts miss:
• Semiconductor materials: GaN, SiC, Silicon Carbide, InP, GaAs, LPCVD, ALD
• Memory: HBM3, HBM3e, LPDDR5X, GDDR7, 3D NAND, NVM, CXL
• Chips / architecture: RISC-V, ARM Cortex, NPU, TPU, FPGA, ASIC, chiplet, CoWoS packaging
• Wireless: 5G NR, Wi-Fi 7, mmWave, Sub-6GHz, O-RAN, C-V2X, UWB, LoRaWAN
• AI / ML: LLM, RAG, diffusion model, transformer, RLHF, LoRA, fine-tuning, quantization
• Software: CUDA, ROCm, TensorFlow, PyTorch, OpenVINO, MLflow, Kubernetes, Docker
• Energy: solid-state battery, lithium-iron phosphate, perovskite solar, green hydrogen, electrolysis
• Specific named products: H100, B200, M4 Pro, Snapdragon 8 Gen 4, RTX 5090, iPhone 16
• Manufacturing: EUV lithography, 3nm node, GAA FET, FinFET, atomic layer deposition
• Standards: PCIe 6.0, USB4, CXL 3.0, JEDEC, IEEE 802.11be, 3GPP Release 18

If a company (NVIDIA, Apple, TSMC, etc.) is mentioned, ask: "what technology or product are they
building, buying, or using?" — extract that technology.

For EACH technology, set confidence:
  1.0 = the article is specifically about this technology
  0.8 = the technology is named and explained
  0.6 = the technology is named in passing
  0.4 = the technology is implied but not explicitly named

Include everything with confidence >= 0.4.

══ STEP 2: MAP TO TAXONOMY (do this after Step 1) ══

For each technology you found, check whether it matches one of the taxonomy entries below.
If yes → use that taxonomy_id.
If no match → use null. DO NOT skip or omit a technology just because it lacks a taxonomy match.
The taxonomy is a partial list; many real technologies will legitimately be null.

TAXONOMY REFERENCE:
{tax_str}

══ STEP 3: EXTRACT NAMED ENTITIES ══

Extract: ORG (companies/organizations), PERSON (people), PRODUCT (named products),
GPE (cities/countries/regions), LOC (other locations).

══ OUTPUT FORMAT (JSON only, no prose) ══

{{"technologies": [
  {{"technology": "GaN-on-SiC", "taxonomy_id": 47, "confidence": 0.9}},
  {{"technology": "diffusion model", "taxonomy_id": null, "confidence": 0.8}},
  {{"technology": "PCIe 5.0", "taxonomy_id": null, "confidence": 0.7}}
],
"entities": [
  {{"text": "TSMC", "type": "ORG"}},
  {{"text": "Jensen Huang", "type": "PERSON"}},
  {{"text": "Taiwan", "type": "GPE"}}
]}}

ARTICLE:
{article_text}"""

        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.openai_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,  # was hardcoded 800 — now config-driven
            "response_format": {"type": "json_object"}
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=45)

                if resp.status_code == 429:
                    wait = 30 * (attempt + 1)
                    _usage_tracker.record_429()
                    logger.warning(f"OpenAI rate limit (429). Waiting {wait}s... (retry {attempt+1}/{max_retries})")
                    time.sleep(wait)
                    continue

                if resp.status_code == 413:
                    current_chars = max_chars - (attempt * 400)
                    logger.warning(f"Request too large (413). Reducing to {current_chars} chars...")
                    prompt_short = prompt.replace(text[:max_chars], text[:max(current_chars, 500)])
                    payload['messages'][0]['content'] = prompt_short
                    time.sleep(2)
                    continue

                if not resp.ok:
                    logger.warning(f"OpenAI API Error {resp.status_code}: {resp.text[:200]}")
                    return {"technologies": [], "entities": []}

                resp_json = resp.json()

                # ── Log token usage ──────────────────────────────────
                usage = resp_json.get("usage", {})
                if usage:
                    _usage_tracker.record(usage)
                # ────────────────────────────────────────────────────

                raw = resp_json['choices'][0]['message']['content'].strip()
                data = json.loads(raw)
                return {
                    "technologies": data.get("technologies", data.get("extractions", [])),
                    "entities": data.get("entities", [])
                }

            except Exception as e:
                logger.error(f"Unified extraction error (attempt {attempt+1}): {e}")
                time.sleep(3)

        logger.error("All retry attempts exhausted.")
        return {"technologies": [], "entities": []}


# ── MAIN EXTRACTOR CLASS ──────────────────────────────────────

class TechnologyExtractor:
    """
    Primary extractor. Uses Taxonomy Vector RAG + Unified LLM extraction.

    Technologies that the LLM identifies but cannot map to an existing taxonomy
    entry (no valid taxonomy_id, or ID 0 / null) are saved under the
    'Others → Others → Others' taxonomy bucket so they are visible in the
    platform and can be reviewed / re-classified later.
    """

    def __init__(self):
        self.config = load_config()
        ext_cfg = self.config.get('extraction', {})
        emb_cfg = self.config.get('embeddings', {})

        # Embedding model read from settings.yaml
        self._embedding_model_name: str = emb_cfg.get(
            'model_name', 'BAAI/bge-small-en-v1.5'
        ).strip()

        # Confidence threshold — read from settings.yaml (default 0.3).
        # gpt-4o-mini assigns conservative scores; 0.55 (old value) was silently
        # dropping valid extractions. 0.3 captures all real technologies.
        self._confidence_threshold: float = float(
            ext_cfg.get('confidence_threshold', 0.3)
        )
        self._min_text_chars_for_llm: int = int(
            ext_cfg.get('min_text_chars_for_llm', 150)
        )

        # Others taxonomy config
        self._others_l1: str = ext_cfg.get('others_taxonomy_level1', 'Others')
        self._others_l2: str = ext_cfg.get('others_taxonomy_level2', 'Others')
        self._others_l3: str = ext_cfg.get('others_taxonomy_level3', 'Others')
        self._others_tax_id: Optional[int] = None  # lazily resolved on first use

        # ── Anti-hallucination / canonical normalization config ─────────
        self._require_body_match: bool = bool(
            ext_cfg.get('require_body_match', True)
        )
        self._keep_unverified_for_audit: bool = bool(
            ext_cfg.get('keep_unverified_for_audit', True)
        )
        self._canonical_fuzzy_threshold: int = int(
            ext_cfg.get('canonical_fuzzy_threshold', 90)
        )
        # Stoplist normalized to lowercase for O(1) set membership checks
        self._stoplist: set = {
            s.lower().strip()
            for s in (ext_cfg.get('extraction_stoplist') or [])
        }
        # In-memory cache of canonical terms seen so far, used by
        # _canonicalize_term() to fuzzy-merge new extractions into existing
        # canonical forms. Populated lazily on first use.
        self._canonical_cache: Optional[List[str]] = None

        # Ensure the new schema columns exist (idempotent migration for
        # existing databases that pre-date canonical_term / body_verified).
        self._bootstrap_schema_migrations()

        self.taxonomy = self._load_taxonomy()
        self.llm_extractor = UnifiedLLMExtractor(self.config)

        # Build/load taxonomy vector cache
        self.tax_cache = (
            TaxonomyVectorCache(self.taxonomy, model_name=self._embedding_model_name)
            if self.taxonomy else None
        )

    # ── Schema migrations (idempotent, safe on every startup) ────────

    def _bootstrap_schema_migrations(self) -> None:
        """
        Add canonical_term / body_verified / mention_count columns to existing
        installs.  All statements are idempotent (IF NOT EXISTS) so this is
        safe to run on every pipeline startup.

        Production note: in a multi-instance deployment, concurrent runs of
        ADD COLUMN IF NOT EXISTS are safe in Postgres (the second one is a
        no-op).  Index creation uses IF NOT EXISTS for the same reason.
        """
        migrations = [
            # extracted_technologies
            "ALTER TABLE extracted_technologies "
            "ADD COLUMN IF NOT EXISTS canonical_term VARCHAR(255)",
            "ALTER TABLE extracted_technologies "
            "ADD COLUMN IF NOT EXISTS body_verified BOOLEAN DEFAULT TRUE",
            "CREATE INDEX IF NOT EXISTS idx_extracted_tech_canonical "
            "ON extracted_technologies(canonical_term)",
            "CREATE INDEX IF NOT EXISTS idx_extracted_tech_body_verified "
            "ON extracted_technologies(body_verified)",
            # extracted_entities
            "ALTER TABLE extracted_entities "
            "ADD COLUMN IF NOT EXISTS body_verified BOOLEAN DEFAULT TRUE",
            "ALTER TABLE extracted_entities "
            "ADD COLUMN IF NOT EXISTS mention_count INTEGER DEFAULT 1",
            "CREATE INDEX IF NOT EXISTS idx_extracted_entities_body_verified "
            "ON extracted_entities(body_verified)",
        ]
        for ddl in migrations:
            try:
                execute_query(ddl)
            except Exception as e:
                # Don't crash the pipeline if a migration fails — log loudly so
                # the operator can investigate.  This typically only happens
                # if a column has a conflicting type from an old build.
                logger.warning(f"Schema migration failed (continuing): {ddl} — {e}")

    # ── Term normalization & canonicalization ────────────────────────

    @staticmethod
    def _normalize_term(term: str) -> str:
        """
        Basic normalization for canonical-form matching.

        Steps:
          1. Lowercase + strip
          2. Collapse internal whitespace
          3. Strip surrounding punctuation
          4. Strip simple English plural (s, es) but preserve common acronyms
             ending in 's' (e.g., 'CSS', 'TLS', 'AWS' stay intact)

        This is *not* full lemmatization — it's a cheap deterministic pass
        that handles 90% of LLM variations without bringing in spaCy.
        """
        if not term:
            return ""
        s = term.lower().strip()
        s = re.sub(r"\s+", " ", s)
        s = s.strip(".,;:!?\"'()[]{}<>")

        # Plural stripping — only when the term is multi-character and
        # doesn't look like an all-caps acronym (which we already lowercased,
        # so we approximate by checking that the un-pluralized form has a
        # vowel — acronyms like "css" → "cs" would lose meaning otherwise).
        if len(s) > 4 and s.endswith("ies"):
            candidate = s[:-3] + "y"
            if any(v in candidate for v in "aeiou"):
                s = candidate
        elif len(s) > 4 and s.endswith("es") and not s.endswith(("ses", "xes", "zes")):
            # "batteries" already handled above; this covers "boxes" -> "box"
            candidate = s[:-2]
            if any(v in candidate for v in "aeiou"):
                s = candidate
        elif len(s) > 4 and s.endswith("s") and not s.endswith(("ss", "us", "is")):
            candidate = s[:-1]
            if any(v in candidate for v in "aeiou"):
                s = candidate
        return s

    def _load_canonical_cache(self) -> None:
        """Lazy-load all existing canonical_term values into memory once."""
        if self._canonical_cache is not None:
            return
        try:
            rows = execute_query(
                "SELECT DISTINCT canonical_term FROM extracted_technologies "
                "WHERE canonical_term IS NOT NULL AND canonical_term != ''",
                fetch=True,
            )
            self._canonical_cache = [r['canonical_term'] for r in (rows or [])]
            logger.info(
                f"Loaded {len(self._canonical_cache)} canonical terms into cache."
            )
        except Exception as e:
            logger.warning(f"Failed to load canonical cache: {e}")
            self._canonical_cache = []

    def _canonicalize_term(self, term: str) -> str:
        """
        Return the canonical form for *term*, fuzzy-merging with any existing
        canonical term whose token_sort_ratio score ≥ threshold.

        Falls back to the normalized form when rapidfuzz is unavailable or
        no close match is found, and registers the new form in the cache.
        """
        normalized = self._normalize_term(term)
        if not normalized:
            return ""

        self._load_canonical_cache()

        # Empty cache — first extraction ever
        if not self._canonical_cache:
            self._canonical_cache.append(normalized)
            return normalized

        try:
            # rapidfuzz is already a hard dependency (in requirements.txt)
            from rapidfuzz import process, fuzz
            match = process.extractOne(
                normalized,
                self._canonical_cache,
                scorer=fuzz.token_sort_ratio,
            )
            if match and match[1] >= self._canonical_fuzzy_threshold:
                # Merge into existing canonical
                return match[0]
        except ImportError:
            logger.warning(
                "rapidfuzz not available — canonical dedup disabled. "
                "Run: pip install rapidfuzz"
            )

        # No close match — register as new canonical
        self._canonical_cache.append(normalized)
        return normalized

    @staticmethod
    def _term_appears_in_body(term: str, text: str) -> Tuple[bool, int]:
        """
        Check whether *term* appears as a whole word in *text*.
        Returns (found: bool, mention_count: int).

        Uses word-boundary regex so 'henkel' will NOT match 'henkelmann',
        and 'AI' will NOT match 'aid' or 'aim'.
        """
        if not term or not text:
            return False, 0
        try:
            pattern = r"\b" + re.escape(term.lower()) + r"\b"
            matches = re.findall(pattern, text.lower())
            return (len(matches) > 0, len(matches))
        except re.error:
            # Pathological term (e.g., empty after escape) — fall back to substring
            return (term.lower() in text.lower()), 1

    # ── Taxonomy loading ────────────────────────────────────────────

    def _load_taxonomy(self) -> List[Dict]:
        """Load the entire taxonomy from Postgres (excludes the Others bucket)."""
        query = (
            "SELECT id, level1, level2, level3, canonical_name "
            "FROM taxonomy "
            "WHERE LOWER(level1) != 'others' "
            "ORDER BY level1, level2"
        )
        try:
            return execute_query(query, fetch=True)
        except Exception as e:
            logger.error(f"Failed to load taxonomy from database: {e}")
            return []

    def _get_or_create_others_taxonomy_id(self) -> Optional[int]:
        """
        Return the id of the 'Others / Others / Others' taxonomy row,
        creating it if it doesn't exist yet.

        This bucket receives technologies that the LLM extracts but that
        don't map to any existing taxonomy entry.  It lets us surface
        novel / emerging technologies in the UI without discarding them,
        and makes them available for manual re-classification later.
        """
        if self._others_tax_id is not None:
            return self._others_tax_id

        select_q = (
            "SELECT id FROM taxonomy "
            "WHERE LOWER(level1)=%s AND LOWER(level2)=%s AND LOWER(level3)=%s"
        )
        rows = execute_query(
            select_q,
            (self._others_l1.lower(), self._others_l2.lower(), self._others_l3.lower()),
            fetch=True,
        )
        if rows:
            self._others_tax_id = rows[0]['id']
            logger.debug(f"Others taxonomy bucket id={self._others_tax_id}")
            return self._others_tax_id

        # Doesn't exist yet — create it
        insert_q = (
            "INSERT INTO taxonomy (level1, level2, level3) "
            "VALUES (%s, %s, %s) RETURNING id"
        )
        result = execute_query(
            insert_q,
            (self._others_l1, self._others_l2, self._others_l3),
            fetch=True,
        )
        if result:
            self._others_tax_id = result[0]['id']
            logger.info(
                f"Created 'Others' taxonomy bucket (level1={self._others_l1}, "
                f"level2={self._others_l2}, level3={self._others_l3}) "
                f"id={self._others_tax_id}"
            )
        else:
            logger.error("Failed to create 'Others' taxonomy bucket.")

        return self._others_tax_id

    # ── Helpers ─────────────────────────────────────────────────────

    def _get_context_sentence(self, text: str, term: str) -> str:
        """Extract the sentence containing the term for context storage."""
        sentences = re.split(r'[.!?]+', text)
        for sentence in sentences:
            if term.lower() in sentence.lower():
                return sentence.strip()
        return ""

    # ── Main extraction entry point ─────────────────────────────────

    def extract_technologies_from_text(self, text: str, article_id: int) -> Tuple[int, int]:
        """
        Single-call extraction of BOTH technologies and entities.

        Technologies are saved as follows:
        - Matched to a known taxonomy entry with confidence >= 0.55  → normal flow
        - Extracted by LLM but no valid taxonomy_id (novel/emerging tech)  → Others bucket
        - Confidence < 0.55  → discarded (noise reduction)

        Returns: (tech_count, entity_count)
        """
        if not self.taxonomy:
            logger.warning("No taxonomy loaded. Extraction skipped.")
            return 0, 0

        text = (text or "").strip()
        if len(text) < self._min_text_chars_for_llm:
            logger.info(
                f"Article {article_id}: skipping LLM extraction because clean text "
                f"is too short ({len(text)} chars < {self._min_text_chars_for_llm})."
            )
            return 0, 0

        # ── STEP 1: Taxonomy Vector RAG (pre-filter) ──
        if self.tax_cache:
            relevant_taxonomy = self.tax_cache.get_relevant_taxonomy(text)
        else:
            relevant_taxonomy = self.taxonomy  # fallback to full taxonomy

        # ── STEP 2: Single unified LLM API call ──
        result = self.llm_extractor.extract_all(text, relevant_taxonomy)
        tech_extractions = result.get("technologies", [])
        entity_extractions = result.get("entities", [])

        # ── STEP 3: Save technologies ──
        tech_count = 0
        others_count = 0
        unverified_count = 0
        stoplist_dropped = 0

        # ── DIAGNOSTIC: show exactly what LLM returned before any filtering ──
        logger.info(f"[DIAG] Article text sent to LLM: {len(text)} chars | LLM returned: {len(tech_extractions)} tech(s), {len(entity_extractions)} entity(ies)")
        for i, ext in enumerate(tech_extractions):
            logger.info(f"[DIAG]   tech[{i}]: name='{ext.get('technology')}' tax_id={ext.get('taxonomy_id')} conf={ext.get('confidence')}")
        # ─────────────────────────────────────────────────────────────────────

        # Per-article dedup set keyed by (taxonomy_id, canonical_term) so that
        # ("solar pv" in Others) and ("Solar PV" in Others) are treated as one.
        per_article_seen: set = set()

        for ext in tech_extractions:
            tech_name = ext.get('technology', '').strip()
            tax_id_raw = ext.get('taxonomy_id')
            # Default confidence to 0.75 — if LLM omits the field, trust the extraction.
            # Old default was 0.0 which meant any tech without confidence was dropped at gate.
            confidence = float(ext.get('confidence', 0.75))

            if not tech_name:
                logger.debug(f"[DIAG] DROPPED '{ext.get('technology')}': empty name")
                continue
            if confidence < self._confidence_threshold:
                logger.info(f"[DIAG] DROPPED '{tech_name}': confidence {confidence:.2f} < threshold {self._confidence_threshold}")
                continue  # discard noise

            # ── Canonicalize (fuzzy-merge w/ existing canonical forms) ──
            canonical = self._canonicalize_term(tech_name)

            # ── Stoplist check (against canonical form) ──
            if canonical in self._stoplist or canonical == "":
                stoplist_dropped += 1
                logger.info(f"[DIAG] DROPPED '{tech_name}' (canonical='{canonical}'): on stoplist")
                continue

            # ── Body-text validation (anti-hallucination) ──
            # Check both the original LLM term and the canonical form against
            # the cleaned article body.  A real technology will appear at
            # least once.  Multi-word terms are matched as a whole phrase.
            in_body_orig, count_orig = self._term_appears_in_body(tech_name, text)
            in_body_canon, count_canon = self._term_appears_in_body(canonical, text)
            body_verified = in_body_orig or in_body_canon

            if not body_verified:
                if self._require_body_match and not self._keep_unverified_for_audit:
                    logger.info(
                        f"[DIAG] DROPPED '{tech_name}' (canonical='{canonical}'): "
                        f"not found in article body (hallucination guard)"
                    )
                    continue
                unverified_count += 1
                logger.info(
                    f"[DIAG] UNVERIFIED '{tech_name}' (canonical='{canonical}'): "
                    f"not found in body — saving with body_verified=FALSE for audit"
                )

            # Resolve taxonomy ID — may be None/null/0 for novel technologies
            tax_id: Optional[int] = None
            try:
                candidate = int(tax_id_raw)
                tax_id = candidate if candidate > 0 else None
            except (TypeError, ValueError):
                tax_id = None

            # If no valid taxonomy match, route to the Others bucket
            if tax_id is None:
                tax_id = self._get_or_create_others_taxonomy_id()
                if tax_id is None:
                    logger.error(f"Could not resolve Others bucket for tech '{tech_name}'. Skipping.")
                    continue
                logger.debug(f"Routing unmapped technology '{tech_name}' to Others bucket.")
                others_count += 1

            # ── Per-article dedup keyed by (tax_id, canonical) ──
            # Prevents "Solar PV" and "solar photovoltaics" from creating two
            # rows on the same article when both map to the Others bucket.
            dedup_key = (tax_id, canonical)
            if dedup_key in per_article_seen:
                continue
            per_article_seen.add(dedup_key)

            # Cross-check with DB (covers the case of partial pipeline reruns)
            existing = execute_query(
                "SELECT id FROM extracted_technologies "
                "WHERE article_id=%s AND technology_id=%s "
                "AND (canonical_term = %s OR canonical_term IS NULL)",
                (article_id, tax_id, canonical),
                fetch=True,
            )
            if existing:
                continue

            context = self._get_context_sentence(text, tech_name)
            try:
                execute_query(
                    """
                    INSERT INTO extracted_technologies
                        (article_id, technology_id, original_term, canonical_term,
                         confidence_score, context_sentence, body_verified)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (article_id, tax_id, tech_name, canonical,
                     confidence, context[:500], body_verified),
                )
                tech_count += 1
            except Exception as e:
                logger.error(f"DB insert error for tech '{tech_name}': {e}")

        # ── STEP 4: Save entities ──
        entity_count = 0
        entity_unverified = 0
        target_labels = {"ORG", "PERSON", "PRODUCT", "GPE", "LOC"}
        seen_entities: set = set()

        # NOTE: extracted_entities.article_id references raw_articles.id, while
        # the technology loop above uses processed_articles.id. We need the
        # raw_article_id for entity inserts. Resolve once per call.
        raw_article_id: Optional[int] = None
        try:
            raw_rows = execute_query(
                "SELECT raw_article_id FROM processed_articles WHERE id=%s",
                (article_id,),
                fetch=True,
            )
            if raw_rows:
                raw_article_id = raw_rows[0]['raw_article_id']
        except Exception as e:
            logger.warning(f"Could not resolve raw_article_id for processed_id={article_id}: {e}")

        for ent in entity_extractions:
            ent_text = ent.get('text', '').strip()
            ent_type = ent.get('type', '').upper()

            if not ent_text or ent_type not in target_labels:
                continue
            if len(ent_text) < 2 or len(ent_text) > 100:
                continue

            key = (ent_text.lower(), ent_type)
            if key in seen_entities:
                continue
            seen_entities.add(key)

            # ── Stoplist check ──
            if ent_text.lower() in self._stoplist:
                logger.debug(f"[ENTITY DROPPED] '{ent_text}' on stoplist")
                continue

            # ── Body-text validation + mention count ──
            # This is the core anti-hallucination check for entities.
            # Eliminates NER false positives where the LLM/spaCy tags a word
            # from ads, footer, sidebar, or related-article noise that
            # trafilatura accidentally scraped.
            in_body, mention_count = self._term_appears_in_body(ent_text, text)

            if not in_body:
                if self._require_body_match and not self._keep_unverified_for_audit:
                    logger.info(
                        f"[ENTITY DROPPED] '{ent_text}' ({ent_type}): "
                        f"not found in article body (hallucination guard)"
                    )
                    continue
                entity_unverified += 1

            try:
                execute_query(
                    "INSERT INTO extracted_entities "
                    "(article_id, entity_text, entity_type, start_char, end_char, "
                    " body_verified, mention_count) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (article_id if raw_article_id is None else raw_article_id,
                     ent_text, ent_type, 0, len(ent_text),
                     in_body, max(mention_count, 1)),
                )
                entity_count += 1
            except Exception as e:
                logger.error(f"DB insert error for entity '{ent_text}': {e}")

        call_status = "SUCCESS" if (tech_count + entity_count) > 0 or len(tech_extractions) + len(entity_extractions) > 0 else "FAILED/EMPTY"
        logger.info(
            f"Article {article_id}: {tech_count} technologies saved "
            f"({others_count} in Others bucket, {unverified_count} body-unverified, "
            f"{stoplist_dropped} stoplist-dropped) + "
            f"{entity_count} entities ({entity_unverified} body-unverified) "
            f"[API call {call_status}]"
        )
        return tech_count, entity_count
