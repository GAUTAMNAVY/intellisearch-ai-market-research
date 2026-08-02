"""
Query Understanding Module
Analyzes user queries to determine intent, extract entities, detect temporal
context, and expand queries with synonyms. Adapted to the RSS Intelligence
Platform schema (extracted_technologies, extracted_entities, taxonomy).
"""
import re
import logging
from typing import Dict, List, Tuple, Optional
from enum import Enum

logger = logging.getLogger(__name__)

# Lazy-loaded — heavy imports only when needed
_nlp = None
_encoder = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
        except ImportError:
            raise RuntimeError("spacy is not installed. Please run: pip install spacy")
        
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            import spacy.cli
            logger.info("Downloading spacy model 'en_core_web_sm'...")
            spacy.cli.download("en_core_web_sm")
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


class QueryIntent(Enum):
    """Types of query intents the system can handle."""
    FACTUAL = "factual"           # "What is additive manufacturing?"
    TREND = "trend"               # "What are trends in AI?"
    COMPARISON = "comparison"     # "Compare 6G vs 5G"
    RELATIONSHIP = "relationship" # "What's the connection between X and Y?"
    SEARCH = "search"             # Generic search / fallback


# ── Intent detection patterns ──────────────────────────────────────

INTENT_PATTERNS = {
    QueryIntent.FACTUAL: [
        r'\b(who is|what is|where is|when was|define|tell me about)\b',
        r'\b(information on|details about|explain)\b',
    ],
    QueryIntent.TREND: [
        r'\b(trend|trending|emerging|latest|recent developments)\b',
        r'\b(what\'s new|what\'s happening|developments in)\b',
        r'\b(growth|rising|increasing|decline|forecast)\b',
        r'\b(momentum|signals?|spike|surge)\b',
    ],
    QueryIntent.COMPARISON: [
        r'\b(compare|versus|vs\.?|difference between|similarities)\b',
        r'\b(better|worse|superior|inferior|how does .+ stack up)\b',
    ],
    QueryIntent.RELATIONSHIP: [
        r'\b(connection|relationship|link|association)\b',
        r'\b(how .* related|related to|connected to|path between)\b',
    ],
}

TEMPORAL_PATTERNS = {
    'recent': r'\b(recent|latest|new|current|today|this week|this month|last \d+ days)\b',
    'past':   r'\b(historical|past|previous|last year|ago|earlier)\b',
    'future': r'\b(future|upcoming|next|will|forecast|predict|outlook)\b',
}

# Technology synonyms for query expansion
TECH_SYNONYMS = {
    'ai':  ['artificial intelligence', 'machine learning', 'deep learning'],
    'ml':  ['machine learning', 'ai', 'artificial intelligence'],
    'llm': ['large language model', 'language model', 'generative ai'],
    '6g':  ['sixth generation', '6G wireless', '6G network'],
    '5g':  ['fifth generation', '5G wireless', '5G NR'],
    'iot': ['internet of things', 'connected devices', 'smart devices'],
    'ev':  ['electric vehicle', 'electric car', 'battery vehicle'],
    'ar':  ['augmented reality', 'mixed reality'],
    'vr':  ['virtual reality', 'immersive technology'],
    'am':  ['additive manufacturing', '3d printing'],
    '3d printing': ['additive manufacturing', 'AM'],
}


class QueryUnderstanding:
    """Analyzes and understands user queries for intent-aware RAG retrieval."""

    def analyze(self, query: str) -> Dict:
        """
        Comprehensive query analysis.

        Returns:
            {
                'original_query': str,
                'intent': str,           # QueryIntent value
                'entities': {...},        # companies, people, technologies, locations
                'temporal': {...},        # recent, past, future, time_sensitive
                'key_terms': [...],       # extracted nouns/verbs
                'needs_graph': bool,
                'needs_trend': bool,
                'expansions': [...],      # expanded query variants
                'comparison_pair': (a,b) or None,
            }
        """
        query_lower = query.lower().strip()

        intent = self._detect_intent(query_lower)
        entities = self._extract_entities(query)
        temporal = self._detect_temporal(query_lower)
        key_terms = self._extract_key_terms(query)
        needs_graph = self._needs_graph(intent, entities)
        needs_trend = self._needs_trend(intent, temporal)
        expansions = self._expand_query(query, entities)
        comparison_pair = self._extract_comparison_pair(query) if intent == QueryIntent.COMPARISON else None

        analysis = {
            'original_query': query,
            'intent': intent.value,
            'entities': entities,
            'temporal': temporal,
            'key_terms': key_terms,
            'needs_graph': needs_graph,
            'needs_trend': needs_trend,
            'expansions': expansions,
            'comparison_pair': comparison_pair,
        }

        logger.info(f"Query analysis: intent={intent.value}, entities={entities}, "
                     f"graph={needs_graph}, trend={needs_trend}")
        return analysis

    # ── Intent ─────────────────────────────────────────────────

    def _detect_intent(self, query: str) -> QueryIntent:
        for intent, patterns in INTENT_PATTERNS.items():
            for p in patterns:
                if re.search(p, query, re.IGNORECASE):
                    return intent
        return QueryIntent.FACTUAL if '?' in query else QueryIntent.SEARCH

    # ── Entities ───────────────────────────────────────────────

    def _extract_entities(self, query: str) -> Dict[str, List[str]]:
        nlp = _get_nlp()
        doc = nlp(query)

        entities = {
            'companies': [],
            'people': [],
            'technologies': [],
            'locations': [],
        }

        for ent in doc.ents:
            if ent.label_ == 'ORG':
                entities['companies'].append(ent.text)
            elif ent.label_ == 'PERSON':
                entities['people'].append(ent.text)
            elif ent.label_ in ('PRODUCT', 'WORK_OF_ART'):
                entities['technologies'].append(ent.text)
            elif ent.label_ in ('GPE', 'LOC'):
                entities['locations'].append(ent.text)

        # Deduplicate
        for k in entities:
            entities[k] = list(set(entities[k]))

        return entities

    # ── Temporal ───────────────────────────────────────────────

    def _detect_temporal(self, query: str) -> Dict[str, bool]:
        ctx = {'recent': False, 'past': False, 'future': False, 'time_sensitive': False}
        for key, pattern in TEMPORAL_PATTERNS.items():
            if re.search(pattern, query, re.IGNORECASE):
                ctx[key] = True
                ctx['time_sensitive'] = True
        return ctx

    # ── Key Terms ──────────────────────────────────────────────

    def _extract_key_terms(self, query: str) -> List[str]:
        nlp = _get_nlp()
        doc = nlp(query)
        terms = set()
        important_verbs = {'develop', 'build', 'create', 'invest', 'deploy',
                           'adopt', 'integrate', 'manufacture', 'research'}
        for token in doc:
            if token.pos_ in ('NOUN', 'PROPN') and not token.is_stop:
                terms.add(token.text.lower())
            elif token.pos_ == 'VERB' and token.lemma_.lower() in important_verbs:
                terms.add(token.lemma_.lower())
        return list(terms)

    # ── Routing ────────────────────────────────────────────────

    def _needs_graph(self, intent: QueryIntent, entities: Dict) -> bool:
        if intent in (QueryIntent.RELATIONSHIP, QueryIntent.COMPARISON):
            return True
        total = sum(len(v) for v in entities.values())
        return total >= 1

    def _needs_trend(self, intent: QueryIntent, temporal: Dict) -> bool:
        if intent == QueryIntent.TREND:
            return True
        return temporal.get('time_sensitive', False) and temporal.get('recent', False)

    # ── Query Expansion ────────────────────────────────────────

    def _expand_query(self, query: str, entities: Dict) -> List[str]:
        expansions = {query}
        query_lower = query.lower()

        for term, synonyms in TECH_SYNONYMS.items():
            if term in query_lower:
                for syn in synonyms:
                    expansions.add(query_lower.replace(term, syn))

        # Add entity names as standalone search strings
        for entity_list in entities.values():
            for ent in entity_list:
                expansions.add(ent)

        return list(expansions)[:6]

    # ── Comparison Pair ────────────────────────────────────────

    def _extract_comparison_pair(self, query: str) -> Optional[Tuple[str, str]]:
        patterns = [
            r'compare\s+(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:\?|$)',
            r'(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:\?|$)',
            r'difference between\s+(.+?)\s+and\s+(.+?)(?:\?|$)',
        ]
        q = query.strip().rstrip('?').strip()
        for p in patterns:
            m = re.search(p, q, re.IGNORECASE)
            if m:
                return (m.group(1).strip(), m.group(2).strip())

        # Fallback: first two NER entities
        all_ents = []
        for v in self._extract_entities(query).values():
            all_ents.extend(v)
        if len(all_ents) >= 2:
            return (all_ents[0], all_ents[1])
        return None


# ── Quick self-test ────────────────────────────────────────────────

if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="query_understanding")
    qu = QueryUnderstanding()

    tests = [
        "What are the latest trends in 6G technology?",
        "Compare Tesla vs Rivian in battery technology",
        "Who is the CEO of OpenAI?",
        "What's the connection between quantum computing and AI?",
        "What companies are working on additive manufacturing?",
        "Tell me about recent developments in robotics",
    ]

    for q in tests:
        a = qu.analyze(q)
        print(f"\nQ: {q}")
        print(f"  Intent: {a['intent']}")
        print(f"  Entities: {a['entities']}")
        print(f"  Temporal: {a['temporal']}")
        print(f"  Graph: {a['needs_graph']} | Trend: {a['needs_trend']}")
        if a['comparison_pair']:
            print(f"  Compare: {a['comparison_pair']}")
        print(f"  Expansions: {a['expansions'][:3]}")
