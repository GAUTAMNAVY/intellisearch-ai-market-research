"""
Company Intelligence Platform — Tier 1 Rule-Based Extractor.

Extracts structured company fields from raw crawl data using:
  1. JSON-LD (Organization / LocalBusiness schema)
  2. Open Graph tags
  3. Meta tags
  4. SIC code mapper
  5. Regex patterns on body text

No AI or NLP — pure rules. Handles 40-50% of companies.
"""

import re
import json
from typing import Optional, TypedDict, Any

from extraction.sic_mapper import sic_to_industries

# ──────────────────────────────────────────────
# Shared TypedDict for intermediate extraction results
# (imported by tier2_extractor and extract_tier12)
# ──────────────────────────────────────────────
class ExtractedFields(TypedDict, total=False):
    name: Optional[str]
    description: Optional[str]
    macro_industry: Optional[str]
    sub_industry: Optional[str]
    employee_range: Optional[str]
    founded_year: Optional[int]
    hq_city: Optional[str]
    hq_country: Optional[str]
    hq_country_code: Optional[str]
    is_b2b: Optional[bool]
    products_services: list[str]
    sic_code: Optional[str]
    emails: list[str]
    phone_numbers: list[str]


# Fields that can be merged by priority
MERGEABLE_FIELDS = [
    "name", "description", "macro_industry", "sub_industry",
    "employee_range", "founded_year", "hq_city", "hq_country",
    "hq_country_code", "is_b2b", "products_services", "sic_code",
]

# ──────────────────────────────────────────────
# Regex patterns
# ──────────────────────────────────────────────
FOUNDED_PATTERNS = [
    re.compile(
        r'(?:founded|established|est\.?|since|incorporated)\s+(?:in\s+)?(\d{4})',
        re.IGNORECASE,
    ),
    re.compile(r'since\s+(\d{4})', re.IGNORECASE),
    re.compile(r'©\s*(\d{4})\b', re.IGNORECASE),
    re.compile(r'\bfounded\s*:?\s*(\d{4})\b', re.IGNORECASE),
]

EMPLOYEE_PATTERNS = [
    re.compile(
        r'(\d[\d,]+)\+?\s*(?:employees|staff|people|team\s+members|professionals)',
        re.IGNORECASE,
    ),
    re.compile(r'team\s+of\s+(\d[\d,]+)', re.IGNORECASE),
    re.compile(r'more\s+than\s+(\d[\d,]+)\s+(?:employees|staff|people)', re.IGNORECASE),
    re.compile(r'over\s+(\d[\d,]+)\s+(?:employees|staff|people)', re.IGNORECASE),
    re.compile(r'(\d[\d,]+)\s*\+\s*(?:employees|staff)', re.IGNORECASE),
]

B2B_POSITIVE_SIGNALS = [
    "enterprise", "b2b", "business to business", "business-to-business",
    "corporate", "clients", "partners", "procurement", "vendor", "wholesale",
    "supply chain", "saas", "software as a service", "erp", "crm", "api",
    "integration", "automation", "industrial", "manufacturing", "distribution",
    "fleet", "logistics provider", "white label", "reseller", "trade",
]
B2B_NEGATIVE_SIGNALS = [
    "shop now", "buy now", "add to cart", "retail customers", "consumer",
    "checkout", "wishlist", "my account", "fashion", "lifestyle",
    "free shipping", "order online", "home delivery",
]

# JSON-LD schema types that indicate a company/organization
ORG_SCHEMA_TYPES = {
    "organization", "localBusiness", "corporation", "company",
    "professionalService", "employer", "legalService",
}

COUNTRY_CODE_MAP = {
    "IN": "India", "US": "United States", "GB": "United Kingdom",
    "DE": "Germany", "FR": "France", "CA": "Canada", "AU": "Australia",
    "SG": "Singapore", "AE": "United Arab Emirates", "CN": "China",
    "JP": "Japan", "BR": "Brazil", "NL": "Netherlands", "SE": "Sweden",
    "NO": "Norway", "FI": "Finland", "DK": "Denmark", "IT": "Italy",
    "ES": "Spain", "PL": "Poland", "CH": "Switzerland", "IL": "Israel",
    "MY": "Malaysia", "PH": "Philippines", "ID": "Indonesia", "TH": "Thailand",
    "ZA": "South Africa", "NG": "Nigeria", "KE": "Kenya", "EG": "Egypt",
}


# ──────────────────────────────────────────────
# Tier 1 Extractor
# ──────────────────────────────────────────────
class Tier1Extractor:
    """
    Rule-based extractor: JSON-LD → OG → Meta → SIC → Regex.

    All methods return partial ExtractedFields dicts.
    merge_fields() combines them in priority order.
    """

    # ── JSON-LD ─────────────────────────────────
    def extract_json_ld(self, raw_crawl: dict) -> ExtractedFields:
        """
        Extract company fields from JSON-LD blocks.

        Prioritises Organization and LocalBusiness schema types.
        """
        result: ExtractedFields = {}
        blocks: list[dict] = []

        # json_ld_blocks may be stored as JSON string or list already
        raw = raw_crawl.get("json_ld_blocks") or []
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception:
                raw = []
        if isinstance(raw, list):
            blocks = raw

        # Find the most relevant schema block
        org_block: Optional[dict] = None
        for block in blocks:
            if not isinstance(block, dict):
                continue
            schema_type = block.get("@type", "")
            if isinstance(schema_type, list):
                schema_type = schema_type[0] if schema_type else ""
            type_lower = str(schema_type).lower()
            if any(ot in type_lower for ot in ORG_SCHEMA_TYPES):
                org_block = block
                break

        if not org_block:
            return result

        # Name
        name = org_block.get("name") or org_block.get("legalName")
        if name and isinstance(name, str) and len(name.strip()) > 1:
            result["name"] = name.strip()[:500]

        # Description
        desc = org_block.get("description")
        if desc and isinstance(desc, str) and len(desc.strip()) > 5:
            result["description"] = desc.strip()[:2000]

        # Address
        address = org_block.get("address") or {}
        if isinstance(address, dict):
            city = address.get("addressLocality") or address.get("addressRegion")
            if city and isinstance(city, str):
                result["hq_city"] = city.strip()[:200]

            country_code = address.get("addressCountry")
            if country_code and isinstance(country_code, str):
                code = country_code.strip().upper()[:5]
                result["hq_country_code"] = code
                result["hq_country"] = COUNTRY_CODE_MAP.get(code, code)

        # Founded year
        founding = org_block.get("foundingDate") or org_block.get("founding")
        if founding:
            year = self._parse_year(str(founding))
            if year:
                result["founded_year"] = year

        # Number of employees
        employees = org_block.get("numberOfEmployees")
        if isinstance(employees, dict):
            count = employees.get("value") or employees.get("minValue")
            if count:
                emp_range = map_employee_count(_to_int(count))
                if emp_range:
                    result["employee_range"] = emp_range
        elif employees:
            emp_range = map_employee_count(_to_int(str(employees)))
            if emp_range:
                result["employee_range"] = emp_range

        # Products / services
        has_offer = org_block.get("hasOfferCatalog") or org_block.get("makesOffer")
        if has_offer and isinstance(has_offer, (list, dict)):
            if isinstance(has_offer, dict):
                has_offer = [has_offer]
            products = []
            for offer in has_offer[:10]:
                if isinstance(offer, dict):
                    item_name = offer.get("name") or offer.get("itemOffered", {}).get("name")
                    if item_name:
                        products.append(str(item_name).strip())
            if products:
                result["products_services"] = products

        return result

    # ── Open Graph ──────────────────────────────
    def extract_open_graph(self, raw_crawl: dict) -> ExtractedFields:
        """Extract company fields from Open Graph meta tags."""
        result: ExtractedFields = {}

        og_raw = raw_crawl.get("open_graph_data") or {}
        if isinstance(og_raw, str):
            try:
                og = json.loads(og_raw)
            except Exception:
                og = {}
        else:
            og = og_raw

        # Name: prefer og:site_name over og:title
        name = og.get("site_name") or og.get("title")
        if name and isinstance(name, str) and len(name.strip()) > 1:
            result["name"] = name.strip()[:500]

        # Description
        desc = og.get("description")
        if desc and isinstance(desc, str) and len(desc.strip()) > 10:
            result["description"] = desc.strip()[:2000]

        # Country hint from og:locale (e.g. "en_IN" → India)
        locale = og.get("locale", "")
        if "_" in locale:
            country_code = locale.split("_")[-1].upper()
            if country_code in COUNTRY_CODE_MAP:
                result["hq_country_code"] = country_code
                result["hq_country"] = COUNTRY_CODE_MAP[country_code]

        return result

    # ── Meta tags ────────────────────────────────
    def extract_meta(self, raw_crawl: dict) -> ExtractedFields:
        """Extract company fields from standard meta tags."""
        result: ExtractedFields = {}

        title = raw_crawl.get("title") or ""
        meta_desc = raw_crawl.get("meta_description") or ""

        if title and len(title.strip()) > 1:
            result["name"] = title.strip()[:500]

        if meta_desc and len(meta_desc.strip()) > 10:
            result["description"] = meta_desc.strip()[:2000]

        return result

    # ── SIC code mapping ─────────────────────────
    def extract_sic(self, sic_code: Optional[str]) -> ExtractedFields:
        """Map SIC code to (macro_industry, sub_industry) if available."""
        result: ExtractedFields = {}
        if not sic_code:
            return result
        mapped = sic_to_industries(sic_code)
        if mapped:
            result["macro_industry"] = mapped[0]
            result["sub_industry"] = mapped[1]
            result["sic_code"] = sic_code
        return result

    # ── Regex patterns ───────────────────────────
    def extract_patterns(self, body_text: str) -> ExtractedFields:
        """Apply regex patterns to extract founded_year, employee_range, is_b2b."""
        result: ExtractedFields = {}
        if not body_text:
            return result

        # Founded year
        for pattern in FOUNDED_PATTERNS:
            match = pattern.search(body_text)
            if match:
                year = _to_int(match.group(1).replace(",", ""))
                if year and 1800 < year <= 2026:
                    result["founded_year"] = year
                    break

        # Employee range
        for pattern in EMPLOYEE_PATTERNS:
            match = pattern.search(body_text)
            if match:
                n = _to_int(match.group(1).replace(",", ""))
                emp_range = map_employee_count(n)
                if emp_range:
                    result["employee_range"] = emp_range
                    break

        # is_b2b scoring
        text_lower = body_text.lower()
        score = 0
        for signal in B2B_POSITIVE_SIGNALS:
            if signal in text_lower:
                score += 1
        for signal in B2B_NEGATIVE_SIGNALS:
            if signal in text_lower:
                score -= 1
        if score != 0:
            result["is_b2b"] = score > 0

        return result

    # ── Merge ────────────────────────────────────
    def merge_fields(self, *sources: ExtractedFields) -> ExtractedFields:
        """
        Merge multiple ExtractedFields dicts in priority order.

        First non-None value for each field wins.
        sources should be ordered from highest to lowest priority.
        """
        merged: ExtractedFields = {}
        for field in MERGEABLE_FIELDS:
            for source in sources:
                val = source.get(field)
                if val is not None and val != "" and val != []:
                    merged[field] = val  # type: ignore[literal-required]
                    break
        return merged

    # ── Completeness score ───────────────────────
    def compute_completeness(self, fields: ExtractedFields, raw_crawl: dict) -> int:
        """
        Score how complete the extracted company record is (0–100).

        Used to decide whether to pass to Tier 2.
        """
        score = 0

        name = fields.get("name") or ""
        if name and len(name) > 2:
            score += 20

        desc = fields.get("description") or ""
        if len(desc) >= 50:
            score += 25

        if fields.get("sub_industry"):
            score += 15

        if fields.get("hq_city") or fields.get("hq_country"):
            score += 15

        if fields.get("founded_year"):
            score += 10

        if fields.get("employee_range"):
            score += 10

        emails = raw_crawl.get("emails") or []
        phones = raw_crawl.get("phone_numbers") or []
        if emails or phones:
            score += 5

        return min(score, 100)

    # ── Full extraction ──────────────────────────
    def extract(self, raw_crawl: dict) -> tuple[ExtractedFields, int]:
        """
        Run full Tier 1 extraction pipeline.

        Returns (merged_fields, completeness_score).
        """
        jld   = self.extract_json_ld(raw_crawl)
        og    = self.extract_open_graph(raw_crawl)
        meta  = self.extract_meta(raw_crawl)
        sic   = self.extract_sic(raw_crawl.get("sic_code"))
        body  = raw_crawl.get("body_text") or ""
        regex = self.extract_patterns(body)

        # Priority: JSON-LD > OG > Meta > SIC > Regex
        merged = self.merge_fields(jld, og, meta, sic, regex)

        # Pull emails/phones from raw_crawl
        merged["emails"] = raw_crawl.get("emails") or []
        merged["phone_numbers"] = raw_crawl.get("phone_numbers") or []

        score = self.compute_completeness(merged, raw_crawl)
        return merged, score

    # ── Helpers ──────────────────────────────────
    def _parse_year(self, value: str) -> Optional[int]:
        """Extract a 4-digit year from a date string like '1981-07-02'."""
        match = re.search(r"\b(1[89]\d{2}|20[0-2]\d)\b", value)
        if match:
            y = int(match.group(1))
            if 1800 < y <= 2026:
                return y
        return None


# ──────────────────────────────────────────────
# Shared utilities
# ──────────────────────────────────────────────
def _to_int(value: Any) -> Optional[int]:
    """Safely convert a value to int."""
    try:
        return int(str(value).replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def map_employee_count(n: Optional[int]) -> Optional[str]:
    """Map a raw employee count integer to the standard range enum."""
    if n is None:
        return None
    if n < 10:   return "1-10"
    if n < 50:   return "10-50"
    if n < 200:  return "50-200"
    if n < 500:  return "200-500"
    if n < 1000: return "500-1000"
    return "1000+"
