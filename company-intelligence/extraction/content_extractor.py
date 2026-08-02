"""
Company Intelligence Platform — Content Extractor.

Parses raw HTML into a structured ExtractedContent object.
Used by the crawler and extraction pipeline.

Usage:
    from extraction.content_extractor import ContentExtractor, ExtractedContent

    extractor = ContentExtractor()
    result = extractor.extract(html_string, url)
"""

import json
import re
import logging
from typing import Optional
from urllib.parse import urlparse, urljoin

import structlog
from bs4 import BeautifulSoup, Tag

log = structlog.get_logger()

# ──────────────────────────────────────────────
# TypedDict — structured return type
# ──────────────────────────────────────────────
from typing import TypedDict


class ExtractedContent(TypedDict):
    title: str
    meta_description: str
    json_ld_blocks: list[dict]      # ALL script[type=application/ld+json]
    open_graph: dict                 # ALL og: meta tags
    meta_keywords: str
    headings: list[str]              # All h1 + h2 text
    body_text: str                   # First 5000 chars of <p> text
    emails: list[str]                # Unique, filtered
    phone_numbers: list[str]
    linkedin_url: Optional[str]      # /company/ URLs only
    page_language: str               # from <html lang="">
    word_count: int
    has_schema_org: bool             # any itemtype attribute found


# ──────────────────────────────────────────────
# Regex patterns
# ──────────────────────────────────────────────
EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)

PHONE_RE = re.compile(
    r"(?:"
    r"(?:\+?\d{1,3}[\s\-\.]?)?"      # Optional country code
    r"(?:\(?\d{2,4}\)?[\s\-\.]?)"    # Area code
    r"(?:\d{3,4}[\s\-\.]?)"          # First group
    r"(?:\d{3,4})"                    # Second group
    r"(?:[\s\-\.]?\d{1,4})?"         # Extension
    r")",
    re.VERBOSE,
)

LINKEDIN_COMPANY_RE = re.compile(
    r"https?://(?:www\.)?linkedin\.com/company/[a-zA-Z0-9\-_/%]+",
    re.IGNORECASE,
)

TITLE_SUFFIX_RE = re.compile(
    r"\s*[|\-–—]\s*(?:Home|Welcome|Official|Website|Online).*$",
    re.IGNORECASE,
)

# Email addresses to filter out
EMAIL_BLOCKLIST = {
    "noreply", "no-reply", "donotreply", "do-not-reply",
    "info", "example", "test", "admin", "support",
    "webmaster", "postmaster", "bounce", "mailer",
}


# ──────────────────────────────────────────────
# ContentExtractor class
# ──────────────────────────────────────────────
class ContentExtractor:
    """
    Extracts structured information from raw HTML.

    All methods handle malformed input gracefully — nothing raises.
    """

    def extract(self, html: str, url: str) -> ExtractedContent:
        """
        Parse raw HTML into a structured ExtractedContent dict.

        Args:
            html: Raw HTML string from crawled page.
            url:  URL the HTML was fetched from (used for link resolution).

        Returns:
            Fully populated ExtractedContent TypedDict.
        """
        try:
            soup = BeautifulSoup(html, "lxml")
        except Exception:
            try:
                soup = BeautifulSoup(html, "html.parser")
            except Exception:
                log.warning("html_parse_failed", url=url)
                return self._empty_result()

        return ExtractedContent(
            title=self._extract_title(soup),
            meta_description=self._extract_meta_description(soup),
            json_ld_blocks=self._extract_json_ld(soup),
            open_graph=self._extract_open_graph(soup),
            meta_keywords=self._extract_meta_keywords(soup),
            headings=self._extract_headings(soup),
            body_text=self._extract_body_text(soup),
            emails=self._extract_emails(soup, html),
            phone_numbers=self._extract_phone_numbers(html),
            linkedin_url=self._extract_linkedin(soup, url),
            page_language=self._extract_language(soup),
            word_count=self._count_words(self._extract_body_text(soup)),
            has_schema_org=self._has_schema_org(soup),
        )

    # ── Title ──────────────────────────────────
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract and clean page title."""
        try:
            tag = soup.find("title")
            if tag and tag.get_text(strip=True):
                title = tag.get_text(strip=True)
                # Remove common suffixes like "| Home" or "- Welcome"
                title = TITLE_SUFFIX_RE.sub("", title).strip()
                return title[:500]
        except Exception:
            pass
        return ""

    # ── Meta description ────────────────────────
    def _extract_meta_description(self, soup: BeautifulSoup) -> str:
        """Extract meta description tag."""
        try:
            tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
            if tag and tag.get("content"):
                return str(tag["content"]).strip()[:1000]
        except Exception:
            pass
        return ""

    # ── JSON-LD ─────────────────────────────────
    def _extract_json_ld(self, soup: BeautifulSoup) -> list[dict]:
        """
        Extract all JSON-LD script blocks.

        Malformed JSON is silently skipped — never raises.
        """
        blocks: list[dict] = []
        try:
            scripts = soup.find_all("script", type="application/ld+json")
            for script in scripts:
                raw = script.get_text(strip=True)
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        blocks.extend([b for b in parsed if isinstance(b, dict)])
                    elif isinstance(parsed, dict):
                        blocks.append(parsed)
                except (json.JSONDecodeError, ValueError):
                    # Try to salvage by extracting first valid JSON object
                    try:
                        start = raw.find("{")
                        end = raw.rfind("}") + 1
                        if start >= 0 and end > start:
                            parsed = json.loads(raw[start:end])
                            if isinstance(parsed, dict):
                                blocks.append(parsed)
                    except Exception:
                        pass
        except Exception:
            pass
        return blocks

    # ── Open Graph ──────────────────────────────
    def _extract_open_graph(self, soup: BeautifulSoup) -> dict:
        """Extract all og: meta tags."""
        og: dict[str, str] = {}
        try:
            for tag in soup.find_all("meta"):
                prop = tag.get("property", "") or tag.get("name", "")
                if isinstance(prop, str) and prop.lower().startswith("og:"):
                    key = prop.lower()[3:]  # strip "og:"
                    content = tag.get("content", "")
                    if content and key not in og:
                        og[key] = str(content).strip()
        except Exception:
            pass
        return og

    # ── Meta keywords ────────────────────────────
    def _extract_meta_keywords(self, soup: BeautifulSoup) -> str:
        """Extract meta keywords tag."""
        try:
            tag = soup.find("meta", attrs={"name": re.compile(r"^keywords$", re.I)})
            if tag and tag.get("content"):
                return str(tag["content"]).strip()[:500]
        except Exception:
            pass
        return ""

    # ── Headings ────────────────────────────────
    def _extract_headings(self, soup: BeautifulSoup) -> list[str]:
        """Extract all h1 and h2 text (max 20)."""
        headings: list[str] = []
        try:
            for tag in soup.find_all(["h1", "h2"])[:20]:
                text = tag.get_text(separator=" ", strip=True)
                if text and len(text) > 2:
                    headings.append(text[:300])
        except Exception:
            pass
        return headings

    # ── Body text ────────────────────────────────
    def _extract_body_text(self, soup: BeautifulSoup) -> str:
        """
        Concatenate <p> tag text in document order.

        Strips HTML, limits to first 5000 characters.
        """
        try:
            # Remove script, style, nav, footer, header noise
            for tag in soup.find_all(["script", "style", "nav", "footer",
                                       "header", "noscript", "aside"]):
                tag.decompose()

            paragraphs: list[str] = []
            total = 0
            for p in soup.find_all("p"):
                text = p.get_text(separator=" ", strip=True)
                text = re.sub(r"\s+", " ", text).strip()
                if len(text) < 10:      # skip very short fragments
                    continue
                paragraphs.append(text)
                total += len(text)
                if total >= 5000:
                    break

            body = " ".join(paragraphs)
            return body[:5000]
        except Exception:
            return ""

    # ── Emails ──────────────────────────────────
    def _extract_emails(self, soup: BeautifulSoup, raw_html: str) -> list[str]:
        """
        Extract unique, filtered email addresses.

        Filters: noreply@, info@, example.com domains.
        """
        raw_emails: set[str] = set()

        # From mailto: links (most reliable)
        try:
            for a in soup.find_all("a", href=True):
                href = str(a["href"])
                if href.lower().startswith("mailto:"):
                    addr = href[7:].split("?")[0].strip().lower()
                    if addr:
                        raw_emails.add(addr)
        except Exception:
            pass

        # From plain text via regex
        try:
            for match in EMAIL_RE.finditer(raw_html):
                raw_emails.add(match.group(0).lower())
        except Exception:
            pass

        # Filter
        clean: list[str] = []
        for email in sorted(raw_emails):
            local = email.split("@")[0]
            domain = email.split("@")[1] if "@" in email else ""
            if local in EMAIL_BLOCKLIST:
                continue
            if "example" in domain or "test" in domain:
                continue
            clean.append(email)

        return clean[:10]  # cap at 10

    # ── Phone numbers ────────────────────────────
    def _extract_phone_numbers(self, raw_html: str) -> list[str]:
        """Extract phone numbers via regex (best-effort)."""
        phones: set[str] = set()
        try:
            # Look for tel: links first (most reliable)
            tel_re = re.compile(r'href=["\']tel:([^"\']+)["\']', re.IGNORECASE)
            for match in tel_re.finditer(raw_html):
                phones.add(match.group(1).strip())

            # General phone regex (conservative — min 7 digits)
            for match in PHONE_RE.finditer(raw_html):
                phone = match.group(0).strip()
                digits = re.sub(r"\D", "", phone)
                if 7 <= len(digits) <= 15:
                    phones.add(phone)
        except Exception:
            pass
        return list(phones)[:5]

    # ── LinkedIn ─────────────────────────────────
    def _extract_linkedin(self, soup: BeautifulSoup, base_url: str) -> Optional[str]:
        """
        Extract LinkedIn company profile URL.

        Only returns /company/ URLs — skips personal profiles.
        """
        try:
            for a in soup.find_all("a", href=True):
                href = str(a["href"]).strip()
                if "linkedin.com/company/" in href.lower():
                    match = LINKEDIN_COMPANY_RE.search(href)
                    if match:
                        url = match.group(0).rstrip("/")
                        return url
        except Exception:
            pass
        return None

    # ── Page language ────────────────────────────
    def _extract_language(self, soup: BeautifulSoup) -> str:
        """Extract language from <html lang='...'> attribute."""
        try:
            html_tag = soup.find("html")
            if html_tag and isinstance(html_tag, Tag):
                lang = html_tag.get("lang", "")
                if lang:
                    return str(lang).strip()[:10]
        except Exception:
            pass
        return ""

    # ── Schema.org ───────────────────────────────
    def _has_schema_org(self, soup: BeautifulSoup) -> bool:
        """Check if any element has a schema.org itemtype attribute."""
        try:
            return bool(soup.find(attrs={"itemtype": re.compile(r"schema\.org", re.I)}))
        except Exception:
            return False

    # ── Word count ───────────────────────────────
    def _count_words(self, text: str) -> int:
        """Count whitespace-separated words in text."""
        if not text:
            return 0
        return len(text.split())

    # ── Empty result ─────────────────────────────
    def _empty_result(self) -> ExtractedContent:
        """Return a safe empty result when parsing fails completely."""
        return ExtractedContent(
            title="",
            meta_description="",
            json_ld_blocks=[],
            open_graph={},
            meta_keywords="",
            headings=[],
            body_text="",
            emails=[],
            phone_numbers=[],
            linkedin_url=None,
            page_language="",
            word_count=0,
            has_schema_org=False,
        )
