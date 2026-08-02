# processing/content_cleaner.py
import re
import html
import html2text
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class ContentCleaner:
    def __init__(self):
        self.html2text_converter = html2text.HTML2Text()
        self.html2text_converter.ignore_links = False
        self.html2text_converter.ignore_images = True
        self.html2text_converter.body_width = 0  # No wrapping
        
    def clean_content(self, raw_content: str, title: str = "") -> Tuple[str, str]:
        """
        Clean raw HTML/content and extract clean text.
        Returns: (clean_text, summary)
        """
        if not raw_content:
            return "", ""
        
        try:
            # Decode HTML entities
            decoded = html.unescape(raw_content)
            
            # Convert HTML to plain text if it looks like HTML
            if self._looks_like_html(decoded):
                text = self.html2text_converter.handle(decoded)
            else:
                text = decoded
            
            # Remove excessive whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            
            # Remove URLs (optional - keep for context)
            text = re.sub(r'https?://\S+', '', text)
            
            # Generate summary (first 200 chars)
            summary = text[:200].strip()
            if len(text) > 200:
                summary += "..."
            
            return text, summary
            
        except Exception as e:
            logger.error(f"Error cleaning content: {e}")
            return raw_content[:1000], raw_content[:100]
    
    def _looks_like_html(self, text: str) -> bool:
        """Check if text contains HTML tags."""
        html_pattern = re.compile(r'<[^>]+>')
        return bool(html_pattern.search(text))
    
    def calculate_word_count(self, text: str) -> int:
        """Calculate word count of cleaned text."""
        if not text:
            return 0
        return len(text.split())