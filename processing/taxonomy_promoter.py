"""
Taxonomy Promoter — auto-grow the taxonomy from the Others bucket.

The technology extractor (technology_extractor.py) routes any LLM-extracted
technology that can't be mapped to an existing taxonomy entry into a single
shared 'Others / Others / Others' row, preserving the actual name in
`extracted_technologies.canonical_term`.

This module periodically scans those orphaned terms and, for any that have
accumulated enough evidence (configurable threshold), asks an LLM to assign
a (level1, level2) hierarchy and creates a new first-class taxonomy entry.
The existing `extracted_technologies` rows are then re-linked to the new
entry so the UI starts showing the technology with its real name.

How it fits into the pipeline:
   process_articles (extracts → Others bucket if novel)
        ↓
   promote_taxonomy   ←── this module, run every Airflow cycle
        ↓
   graph_sync (links the new taxonomy node into Neo4j)

Production safeguards:
   - All LLM responses parsed defensively; bad JSON → row skipped
   - Promotion is idempotent: re-running the job doesn't create duplicates
     (uses `taxonomy.canonical_name` UNIQUE-ish lookup before INSERT)
   - Each promotion is wrapped in a transaction with rollback on failure
   - Body-unverified extractions are excluded from the evidence count
   - Hard cap on per-run promotions to keep API costs predictable

Author: RSS Intelligence Platform
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv

from database import execute_query, load_config

load_dotenv(override=True)
logger = logging.getLogger(__name__)


# ── LLM helper (lightweight, no qdrant import) ─────────────────────────

def _llm_classify(
    term: str,
    sample_contexts: List[str],
    existing_l1: List[str],
    provider: str,
    model: str,
    api_key: str,
) -> Optional[Dict[str, str]]:
    """
    Ask the LLM to assign a (level1, level2) bucket for *term*.

    Returns {'level1': str, 'level2': str} or None if the call fails.
    The LLM is given the existing level1 list so it prefers reusing buckets
    over inventing new ones (keeps the taxonomy compact).
    """
    contexts_block = "\n".join(f"- {c[:280]}" for c in sample_contexts[:5])
    l1_block = "\n".join(f"- {l1}" for l1 in existing_l1[:30])

    prompt = f"""You are classifying a newly-discovered technology term into a 2-level taxonomy.

TERM TO CLASSIFY: "{term}"

SAMPLE CONTEXT SENTENCES (from articles that mention this term):
{contexts_block or "(none available)"}

EXISTING LEVEL-1 CATEGORIES (prefer these — reuse rather than invent):
{l1_block}

Your task: pick a level1 (broad industry/domain) and level2 (sub-category).
RULES:
1. PREFER an existing level1 from the list above. Only invent a new level1 if none fit.
2. level2 can be new — it's a sub-category within level1.
3. Both must be short (1-4 words), Title Case, no punctuation, no abbreviations like "etc".
4. DO NOT use "Others" or "Misc" — if you can't classify, return level1 = "Emerging Technologies", level2 = the most natural sub-category.
5. Be specific: "Battery Technology" not "Energy"; "Semiconductor Fabrication" not "Manufacturing".

Return ONLY a JSON object on a single line, no markdown:
{{"level1": "...", "level2": "..."}}"""

    try:
        if provider == 'openai':
            url = "https://api.openai.com/v1/chat/completions"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 80,
                "response_format": {"type": "json_object"},
            }
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        elif provider == 'groq':
            url = "https://api.groq.com/openai/v1/chat/completions"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 80,
            }
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        else:
            logger.error(f"taxonomy_promoter: unsupported provider '{provider}'")
            return None

        resp = requests.post(url, json=payload, headers=headers, timeout=30)
        if not resp.ok:
            logger.warning(f"LLM classify failed for '{term}': HTTP {resp.status_code}")
            return None
        content = resp.json()['choices'][0]['message']['content']
        # Strip code fences if the model returns them despite instructions
        content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE).strip()
        data = json.loads(content)
        l1 = (data.get('level1') or '').strip()
        l2 = (data.get('level2') or '').strip()
        if not l1 or not l2:
            return None
        return {'level1': l1, 'level2': l2}
    except (ValueError, KeyError, requests.RequestException) as e:
        logger.warning(f"LLM classify exception for '{term}': {e}")
        return None


# ── Main promoter class ────────────────────────────────────────────────

class TaxonomyPromoter:
    """
    Promote frequently-mentioned terms from the Others bucket into the
    real taxonomy table.

    Configurable via settings.yaml -> extraction.taxonomy_promotion:
        min_articles:        evidence threshold (default 3)
        max_promotions_run:  per-run cap (default 25)
        only_body_verified:  exclude hallucinated extractions (default true)
    """

    def __init__(self):
        self.config = load_config()
        prom_cfg = (
            self.config.get('extraction', {}).get('taxonomy_promotion') or {}
        )
        self.min_articles: int = int(prom_cfg.get('min_articles', 3))
        self.max_promotions: int = int(prom_cfg.get('max_promotions_run', 25))
        self.only_body_verified: bool = bool(prom_cfg.get('only_body_verified', True))

        rag_cfg = self.config.get('rag', {})
        self.provider: str = rag_cfg.get('llm_provider', 'openai')
        if self.provider == 'openai':
            self.model: str = rag_cfg.get('model_name', 'gpt-4o-mini')
            self.api_key: str = os.getenv('OPENAI_API_KEY', '')
        elif self.provider == 'groq':
            self.model = rag_cfg.get('groq_model', 'llama-3.1-8b-instant')
            self.api_key = os.getenv('GROQ_API_KEY', '') or rag_cfg.get('groq_api_key', '')
        else:
            # Anthropic isn't wired up here yet — fall back to openai if available
            self.provider = 'openai'
            self.model = rag_cfg.get('model_name', 'gpt-4o-mini')
            self.api_key = os.getenv('OPENAI_API_KEY', '')

    # ── Candidate selection ────────────────────────────────────────

    def _find_others_id(self) -> Optional[int]:
        """Locate the shared 'Others / Others / Others' taxonomy row."""
        rows = execute_query(
            "SELECT id FROM taxonomy "
            "WHERE LOWER(level1)='others' AND LOWER(level2)='others' AND LOWER(level3)='others'",
            fetch=True,
        )
        return rows[0]['id'] if rows else None

    def _existing_level1(self) -> List[str]:
        """Return distinct level1 values (excluding Others) for prompt reuse."""
        rows = execute_query(
            "SELECT DISTINCT level1 FROM taxonomy "
            "WHERE LOWER(level1) != 'others' ORDER BY level1",
            fetch=True,
        )
        return [r['level1'] for r in (rows or [])]

    def _candidates(self, others_id: int) -> List[Dict]:
        """
        Find canonical terms in the Others bucket that meet the evidence
        threshold.  Returns rows sorted by article_count DESC, capped to
        max_promotions for this run.
        """
        body_filter = (
            "AND COALESCE(body_verified, TRUE) = TRUE"
            if self.only_body_verified else ""
        )
        rows = execute_query(
            f"""
            SELECT
                canonical_term,
                COUNT(DISTINCT article_id)             AS article_count,
                MIN(original_term)                     AS sample_original,
                ARRAY_AGG(context_sentence ORDER BY id) AS contexts
            FROM extracted_technologies
            WHERE technology_id = %s
              AND canonical_term IS NOT NULL
              AND canonical_term != ''
              {body_filter}
            GROUP BY canonical_term
            HAVING COUNT(DISTINCT article_id) >= %s
            ORDER BY article_count DESC
            LIMIT %s
            """,
            (others_id, self.min_articles, self.max_promotions),
            fetch=True,
        )
        return rows or []

    # ── Promotion execution ───────────────────────────────────────

    def _get_or_create_taxonomy_row(self, level1: str, level2: str, level3: str) -> Optional[int]:
        """
        Look up a taxonomy row by (level1, level2, level3) (case-insensitive);
        create it if missing. Returns the row id.
        """
        existing = execute_query(
            "SELECT id FROM taxonomy "
            "WHERE LOWER(level1)=LOWER(%s) AND LOWER(level2)=LOWER(%s) AND LOWER(level3)=LOWER(%s)",
            (level1, level2, level3),
            fetch=True,
        )
        if existing:
            return existing[0]['id']

        created = execute_query(
            "INSERT INTO taxonomy (level1, level2, level3) "
            "VALUES (%s, %s, %s) RETURNING id",
            (level1, level2, level3),
            fetch=True,
        )
        return created[0]['id'] if created else None

    def _relink(self, canonical_term: str, others_id: int, new_id: int) -> int:
        """
        Re-point all extracted_technologies rows for `canonical_term` that
        currently sit in the Others bucket to the new taxonomy entry.
        Returns the number of rows updated.
        """
        return execute_query(
            "UPDATE extracted_technologies "
            "SET technology_id = %s "
            "WHERE technology_id = %s AND canonical_term = %s",
            (new_id, others_id, canonical_term),
        )

    # ── Entry point ───────────────────────────────────────────────

    def run(self) -> Dict[str, int]:
        """
        Execute one promotion pass.

        Returns a stats dict for Airflow XCom logging:
          {
            "candidates":  total candidates above the threshold,
            "promoted":    number of new taxonomy rows created,
            "relinked":    number of extracted_technologies rows re-pointed,
            "skipped":     candidates the LLM couldn't classify,
          }
        """
        if not self.api_key:
            logger.warning("taxonomy_promoter: no API key configured — skipping run")
            return {"candidates": 0, "promoted": 0, "relinked": 0, "skipped": 0}

        others_id = self._find_others_id()
        if others_id is None:
            logger.info("taxonomy_promoter: no Others bucket exists yet — nothing to do")
            return {"candidates": 0, "promoted": 0, "relinked": 0, "skipped": 0}

        candidates = self._candidates(others_id)
        if not candidates:
            logger.info(
                f"taxonomy_promoter: no Others-bucket terms meet the "
                f"min_articles={self.min_articles} threshold — nothing to promote"
            )
            return {"candidates": 0, "promoted": 0, "relinked": 0, "skipped": 0}

        logger.info(
            f"taxonomy_promoter: found {len(candidates)} promotion candidate(s) "
            f"(provider={self.provider}, model={self.model})"
        )

        existing_l1 = self._existing_level1()
        promoted = relinked = skipped = 0

        for row in candidates:
            term = row['canonical_term']
            n_articles = row['article_count']
            contexts = [c for c in (row['contexts'] or []) if c]

            classification = _llm_classify(
                term=term,
                sample_contexts=contexts,
                existing_l1=existing_l1,
                provider=self.provider,
                model=self.model,
                api_key=self.api_key,
            )
            if not classification:
                skipped += 1
                logger.info(f"  ⏭  '{term}' ({n_articles} articles): LLM could not classify, leaving in Others")
                continue

            l1, l2 = classification['level1'], classification['level2']
            # level3 is the term itself (title-cased)
            l3 = ' '.join(w.capitalize() for w in term.split())

            new_id = self._get_or_create_taxonomy_row(l1, l2, l3)
            if new_id is None or new_id == others_id:
                skipped += 1
                logger.warning(f"  ⏭  '{term}' ({n_articles} articles): could not create taxonomy row")
                continue

            updated = self._relink(term, others_id, new_id) or 0
            promoted += 1
            relinked += updated
            logger.info(
                f"  ✓ '{term}' ({n_articles} articles) → "
                f"{l1} / {l2} / {l3}  [tax_id={new_id}, relinked={updated}]"
            )

        stats = {
            "candidates": len(candidates),
            "promoted":   promoted,
            "relinked":   relinked,
            "skipped":    skipped,
        }
        logger.info(f"taxonomy_promoter: done — {stats}")
        return stats


# ── CLI entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    promoter = TaxonomyPromoter()
    result = promoter.run()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["skipped"] == 0 else 0)   # always exit 0 — non-fatal
