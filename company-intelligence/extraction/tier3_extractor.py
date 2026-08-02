"""
Company Intelligence Platform — Tier 3 LLM Extractor.

Uses OpenAI GPT-4o mini to extract structured company information
from raw crawl data for companies that scored below threshold in Tier 1+2.

Features:
  - Exact prompt from the platform spec (never simplified)
  - JSON extraction with one auto-retry on invalid response
  - Confidence score gating: < 60 → marked low_quality
  - Rate limiting and cost tracking

Usage:
    from extraction.tier3_extractor import Tier3LLMExtractor
    extractor = Tier3LLMExtractor()
    result = extractor.extract(raw_crawl_dict)
"""

import json
import time
import re
from typing import Optional

import structlog
from openai import OpenAI, RateLimitError, APIError

from config.settings import settings

log = structlog.get_logger()

# ──────────────────────────────────────────────
# The exact extraction prompt — do not modify
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are a B2B company data extraction expert. You extract structured company information from webpage text with high precision. You NEVER invent or hallucinate information not present in the provided text. You always return factual, conservative descriptions."""

USER_PROMPT_TEMPLATE = """Read the company webpage text below and return ONLY a valid JSON object.
Return ONLY the JSON. No explanation. No markdown code blocks. No preamble.
Start your response with {{ and end with }}.

JSON SCHEMA (all fields required):
{{
  "name": "exact company legal or trading name",
  "description": "2-3 clear factual sentences: what they do, who their customers are, and their specific niche. Do NOT use marketing language like innovative or leading.",
  "macro_industry": "one of exactly: Technology, Healthcare, Finance, Manufacturing, Construction, Logistics, Retail, Education, Energy, Agriculture, Media, Professional Services, Real Estate, Other",
  "sub_industry": "specific 3-6 word niche description. BAD: IT services or technology company. GOOD: ERP software for food manufacturers or commercial solar panel installation",
  "employee_range": "one of exactly: 1-10, 10-50, 50-200, 200-500, 500-1000, 1000+. Use null if truly unknown.",
  "founded_year": "integer year or null",
  "hq_city": "city name or null",
  "hq_country": "full country name or null",
  "is_b2b": "true or false",
  "products_services": ["array", "of", "specific", "product or service names"],
  "niche_keywords": [
    "6 to 10 specific 3-5 word phrases that a procurement manager or investor would type to find this exact company.",
    "Each phrase should be unique and specific. BAD: technology solutions provider. GOOD: cloud ERP for SME manufacturers"
  ],
  "confidence_score": "integer 0-100 representing how confident you are given the quality and quantity of text available"
}}

Company URL: {url}
Page title: {title}
Meta description: {meta_description}
Body text (first 4000 chars):
{body_text}"""

RETRY_PROMPT = """Your response was not valid JSON. Return ONLY the JSON object starting with { and ending with }. Nothing else. No explanation, no markdown, no code fences."""

# ──────────────────────────────────────────────
# Valid field values
# ──────────────────────────────────────────────
VALID_MACRO_INDUSTRIES = {
    "Technology", "Healthcare", "Finance", "Manufacturing", "Construction",
    "Logistics", "Retail", "Education", "Energy", "Agriculture", "Media",
    "Professional Services", "Real Estate", "Other",
}

VALID_EMPLOYEE_RANGES = {"1-10", "10-50", "50-200", "200-500", "500-1000", "1000+"}


# ──────────────────────────────────────────────
# Tier 3 Extractor
# ──────────────────────────────────────────────
class Tier3LLMExtractor:
    """
    Extracts structured company data using OpenAI GPT-4o mini.

    Instantiate once; call extract() for each company.
    Tracks token usage and cost across the session.
    """

    def __init__(self) -> None:
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model  = settings.openai_model_tier3

        # Session-level token tracking
        self._total_input_tokens  = 0
        self._total_output_tokens = 0
        self._total_requests      = 0
        self._failed_requests     = 0

        # Per-call token tracking (reset each call, readable by caller)
        self._last_input_tokens:  int = 0
        self._last_output_tokens: int = 0

        # Rate limiting
        self._last_call_time: float = 0.0
        self._min_interval: float = 0.5

    # ── Main extraction method ───────────────
    def extract(self, raw_crawl: dict) -> Optional[dict]:
        """
        Extract company data from a raw_crawl record using GPT-4o mini.

        Args:
            raw_crawl: Dict containing title, meta_description, body_text, final_url.

        Returns:
            Validated dict with all schema fields, or None on double failure.
        """
        url            = raw_crawl.get("final_url") or raw_crawl.get("website_url") or ""
        title          = (raw_crawl.get("title") or "")[:300]
        meta_desc      = (raw_crawl.get("meta_description") or "")[:500]
        body_text      = (raw_crawl.get("body_text") or "")[:4000]

        if not body_text and not title:
            log.warning("tier3_skip_no_content", url=url)
            return None

        prompt = USER_PROMPT_TEMPLATE.format(
            url=url,
            title=title,
            meta_description=meta_desc,
            body_text=body_text,
        )

        # ── First attempt ────────────────────
        t_start = time.monotonic()
        raw_response = self._call_api(prompt)

        if raw_response is None:
            self._failed_requests += 1
            return None

        result = self._parse_json(raw_response)

        # ── Retry on invalid JSON ────────────
        if result is None:
            log.info("tier3_json_retry", url=url)
            raw_response2 = self._call_api(
                prompt,
                assistant_message=raw_response,
                retry_message=RETRY_PROMPT,
            )
            if raw_response2:
                result = self._parse_json(raw_response2)

        if result is None:
            self._failed_requests += 1
            log.warning("tier3_extraction_failed", url=url,
                        msg="Double JSON parse failure")
            return None

        # ── Validate and clean fields ────────
        result = self._validate_fields(result, url)

        duration_ms = int((time.monotonic() - t_start) * 1000)
        log.info(
            "tier3_extracted",
            url=url,
            confidence=result.get("confidence_score", 0),
            input_tokens=self._last_input_tokens,
            output_tokens=self._last_output_tokens,
            cost_usd=round(
                self._last_input_tokens  / 1_000_000 * 0.150 +
                self._last_output_tokens / 1_000_000 * 0.600,
                6,
            ),
            duration_ms=duration_ms,
        )

        return result

    # ── API call ─────────────────────────────
    def _call_api(
        self,
        user_prompt: str,
        assistant_message: Optional[str] = None,
        retry_message: Optional[str] = None,
    ) -> Optional[str]:
        """
        Call the OpenAI chat completion API with rate limiting.

        Returns the raw text response or None on error.
        """
        # Enforce minimum interval between calls
        elapsed = time.monotonic() - self._last_call_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)

        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ]

        if assistant_message and retry_message:
            messages.append({"role": "assistant", "content": assistant_message})
            messages.append({"role": "user",      "content": retry_message})

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0.1,
                max_tokens=1200,
                response_format={"type": "text"},
            )

            self._last_call_time = time.monotonic()
            self._total_requests += 1

            # Reset per-call counters before accumulating
            self._last_input_tokens  = 0
            self._last_output_tokens = 0

            usage = response.usage
            if usage:
                self._last_input_tokens   = usage.prompt_tokens
                self._last_output_tokens  = usage.completion_tokens
                self._total_input_tokens  += usage.prompt_tokens
                self._total_output_tokens += usage.completion_tokens

            content = response.choices[0].message.content
            return content.strip() if content else None

        except RateLimitError as e:
            log.warning("openai_rate_limit", error=str(e), msg="Sleeping 60s...")
            time.sleep(60)
            return None

        except APIError as e:
            log.error("openai_api_error", error=str(e))
            return None

        except Exception as e:
            log.error("openai_unexpected_error", error=str(e))
            return None

    # ── JSON parsing ─────────────────────────
    def _parse_json(self, raw: str) -> Optional[dict]:
        """
        Parse raw LLM response into a Python dict.

        Strips markdown fences and finds the first valid JSON object.
        """
        # Strip markdown code fences
        text = re.sub(r"```(?:json)?", "", raw).strip()
        text = text.strip("`").strip()

        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Extract first JSON object {…}
        start = text.find("{")
        end   = text.rfind("}") + 1
        if 0 <= start < end:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass

        return None

    # ── Field validation ─────────────────────
    def _validate_fields(self, data: dict, url: str) -> dict:
        """
        Validate and normalise extracted fields.

        Coerces types, validates enum values, caps string lengths.
        Returns a clean dict always containing all required fields.
        """
        clean: dict = {}

        # name
        name = data.get("name")
        clean["name"] = str(name).strip()[:500] if name else None

        # description
        desc = data.get("description")
        clean["description"] = str(desc).strip()[:2000] if desc else None

        # macro_industry
        macro = str(data.get("macro_industry") or "").strip()
        clean["macro_industry"] = macro if macro in VALID_MACRO_INDUSTRIES else "Other"

        # sub_industry
        sub = data.get("sub_industry")
        clean["sub_industry"] = str(sub).strip()[:300] if sub else None

        # employee_range
        emp = str(data.get("employee_range") or "").strip()
        clean["employee_range"] = emp if emp in VALID_EMPLOYEE_RANGES else None

        # founded_year
        year = data.get("founded_year")
        try:
            y = int(str(year).strip())
            # Reject current year and future years — same rule as tier12 sanitizer.
            # LLMs commonly return the crawl year (e.g. 2026) when no date is found.
            from datetime import datetime, timezone as tz
            max_year = datetime.now(tz.utc).year - 1
            clean["founded_year"] = y if 1800 < y <= max_year else None
        except (TypeError, ValueError):
            clean["founded_year"] = None

        # hq_city
        city = data.get("hq_city")
        clean["hq_city"] = str(city).strip()[:200] if city else None

        # hq_country
        country = data.get("hq_country")
        clean["hq_country"] = str(country).strip()[:100] if country else None

        # is_b2b
        is_b2b = data.get("is_b2b")
        if isinstance(is_b2b, bool):
            clean["is_b2b"] = is_b2b
        elif isinstance(is_b2b, str):
            clean["is_b2b"] = is_b2b.lower().strip() == "true"
        else:
            clean["is_b2b"] = None

        # products_services
        products = data.get("products_services")
        if isinstance(products, list):
            clean["products_services"] = [str(p).strip()[:200] for p in products if p][:20]
        else:
            clean["products_services"] = []

        # niche_keywords
        keywords = data.get("niche_keywords")
        if isinstance(keywords, list):
            clean["niche_keywords"] = [
                str(k).strip()[:200] for k in keywords
                if k and len(str(k).split()) >= 2     # at least 2 words
                and len(str(k)) > 5
            ][:15]
        else:
            clean["niche_keywords"] = []

        # confidence_score
        conf = data.get("confidence_score")
        try:
            c = int(str(conf).strip())
            clean["confidence_score"] = max(0, min(100, c))
        except (TypeError, ValueError):
            clean["confidence_score"] = 50     # default if missing

        return clean

    # ── Session stats ─────────────────────────
    @property
    def session_stats(self) -> dict:
        """Return token usage and estimated cost for this session."""
        # GPT-4o mini pricing (as of 2024):
        #   Input:  $0.150 per 1M tokens
        #   Output: $0.600 per 1M tokens
        input_cost  = self._total_input_tokens  / 1_000_000 * 0.150
        output_cost = self._total_output_tokens / 1_000_000 * 0.600
        return {
            "total_requests":      self._total_requests,
            "failed_requests":     self._failed_requests,
            "total_input_tokens":  self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "total_tokens":        self._total_input_tokens + self._total_output_tokens,
            "estimated_cost_usd":  round(input_cost + output_cost, 6),
        }

    @property
    def last_call_tokens(self) -> dict:
        """Token counts for the most recent API call only."""
        in_cost  = self._last_input_tokens  / 1_000_000 * 0.150
        out_cost = self._last_output_tokens / 1_000_000 * 0.600
        return {
            "input_tokens":  self._last_input_tokens,
            "output_tokens": self._last_output_tokens,
            "cost_usd":      round(in_cost + out_cost, 6),
        }
