"""
Chat Engine - Multi-LLM RAG Pipeline
Supports Groq, OpenAI, and Anthropic backends.
Uses intent-specific prompts and provides comparison/trend analysis methods.
"""
import logging
import json
import os
import re
import requests
from typing import Dict, Optional, Generator, List
from dotenv import load_dotenv
load_dotenv(override=True)  # override=True ensures .env always wins over stale system env vars
from rag_retriever import RAGRetriever
from query_understanding import QueryUnderstanding, QueryIntent
from trend_analyzer import TrendAnalyzer
from database import load_config

logger = logging.getLogger(__name__)


# ── Off-topic / out-of-scope detection ─────────────────────────
# These regex patterns identify queries that are clearly outside the
# scope of a technology intelligence assistant.  When matched, the
# pipeline skips Qdrant + Neo4j entirely and returns a short direct
# answer with a polite scope reminder — saving ~80% of the per-query
# cost and keeping the product identity sharp.
#
# Anything that doesn't match here falls through to the full RAG path,
# so false negatives are safe (worst case = current behaviour).

OFF_TOPIC_PATTERNS = [
    # Math (calculations, equations)
    (re.compile(r'^\s*[\d\s().+\-*/^%]+=?\s*\??\s*$'),                 'math'),
    (re.compile(r'\bwhat\s+is\s+\d+\s*[+\-*/]\s*\d+', re.I),          'math'),
    (re.compile(r'\b(calculate|compute|solve|evaluate)\b.{0,40}\d',    re.I), 'math'),

    # Weather / time / date
    (re.compile(r'\b(weather|temperature|forecast|raining|humidity)\b', re.I), 'weather'),
    (re.compile(r'\bwhat\s+(time|date|day)\s+is\s+it\b',                re.I), 'time'),
    (re.compile(r'\bcurrent\s+(time|date)\b',                            re.I), 'time'),

    # Conversational / chit-chat / personal
    (re.compile(r'^\s*(hi|hello|hey|yo|sup|hola)[\s!?.]*$',              re.I), 'greeting'),
    (re.compile(r'\b(how\s+are\s+you|what\'?s\s+up|who\s+are\s+you)\b',   re.I), 'chitchat'),
    (re.compile(r'\b(tell\s+me\s+a\s+joke|sing\s+a\s+song|write\s+a\s+poem)\b', re.I), 'creative'),

    # Code generation
    (re.compile(r'\bwrite\s+(a\s+)?(python|javascript|java|c\+\+|rust|go|sql)\b', re.I), 'code'),
    (re.compile(r'\b(function|script|program)\s+(to|that)\b',            re.I), 'code'),

    # General trivia clearly unrelated to tech industry
    (re.compile(r'\b(capital\s+of|prime\s+minister\s+of|president\s+of)\b', re.I), 'trivia'),
    (re.compile(r'\b(who\s+won|world\s+cup|cricket|football\s+match)\b',     re.I), 'sports'),
    (re.compile(r'\b(recipe|cook|ingredient)\b',                              re.I), 'cooking'),
    (re.compile(r'\b(translate|translation)\b.{0,50}(to|into)\s+\w+',         re.I), 'translation'),
]

# Tech-domain keywords — if any appear, override off-topic detection
# (handles cases like "calculate the market cap of Apple")
ON_TOPIC_KEYWORDS = re.compile(
    r'\b(ai|ml|llm|gpt|claude|chatgpt|openai|anthropic|google|microsoft|apple|'
    r'nvidia|meta|amazon|tesla|samsung|intel|tsmc|amd|qualcomm|'
    r'technology|tech|software|hardware|chip|semiconductor|cloud|saas|paas|'
    r'startup|funding|ipo|acquisition|merger|investment|valuation|'
    r'blockchain|crypto|web3|defi|nft|'
    r'5g|6g|iot|edge|quantum|robotics|drone|autonomous|ev|electric vehicle|'
    r'cybersecurity|hack|breach|vulnerability|ransomware|'
    r'market|industry|sector|adoption|growth|trend|forecast|signal|'
    r'company|companies|enterprise|patent|product|launch|release|'
    r'battery|solar|hydrogen|biotech|pharma|gene|crispr|'
    r'manufacturing|additive|3d print)\b',
    re.I,
)


def _detect_off_topic(question: str) -> Optional[str]:
    """
    Return a category string if the question is clearly off-topic,
    or None to proceed with full RAG.

    Logic:
      1. If the question contains any tech-domain keyword → on-topic (proceed).
         This catches cases like "calculate Apple's market cap".
      2. Otherwise, scan off-topic patterns; return first match's category.
      3. No match → on-topic (full RAG, default behaviour).
    """
    q = question.strip()
    if not q:
        return None
    if ON_TOPIC_KEYWORDS.search(q):
        return None
    for pattern, category in OFF_TOPIC_PATTERNS:
        if pattern.search(q):
            return category
    return None


# ── Intent-specific system prompts ─────────────────────────────

# ══════════════════════════════════════════════════════════════════════
# System prompts — STRICT article-grounded mode
# ══════════════════════════════════════════════════════════════════════
# Core philosophy:
#   • Every factual claim MUST cite a specific article: [Article N]
#   • General knowledge is ALLOWED but only in a clearly-labelled tail
#     section, and only AFTER the model exhausts the retrieved context.
#   • If retrieved articles are truly empty/irrelevant, the model must
#     SAY SO EXPLICITLY rather than blending invented facts with real ones.
#
# Why this matters: the previous prompts told the LLM "never refuse" and
# "supplement with general knowledge" — which the model used as a license
# to drift into Wikipedia-style answers even when the context was rich.
# ══════════════════════════════════════════════════════════════════════

_CORE_RULES = """
GROUNDING RULES (these override any conflicting instructions):
1. Every factual claim must cite the source article using the format [Article N], referring to the numbered articles in the RETRIEVED CONTEXT block. Example: "Nvidia's H200 GPU ships with 141GB of HBM3e memory [Article 2]."
2. Do NOT introduce facts, numbers, dates, product names, or quotes that are not present in the retrieved articles.
3. If the retrieved articles fully address the question → answer from them, with citations on every claim.
4. If the retrieved articles only partially address the question → answer the parts they cover (cited), then add a clearly-separated section titled "**Beyond the database (general knowledge):**" and answer the rest. The general-knowledge section must contain NO fake citations.
5. If the retrieved articles do NOT address the question at all → start your reply with exactly:
   "**No articles in your database cover this directly.** Here's what I know from general background:"
   Then answer from general knowledge without any [Article N] citations.
6. Quote titles or short snippets when they meaningfully reinforce a claim. Do not paraphrase numbers — copy them exactly.
7. If the user asks for an opinion/recommendation, ground the reasoning in the cited articles and then state the inference.
"""

_OUTPUT_STYLE = """
OUTPUT STYLE:
- Lead with the direct answer in one short sentence.
- Follow with 3-6 supporting bullets, each ending with one or more [Article N] citations.
- Use bold for company names and technology names on first mention.
- Be specific: include numbers, dates, products, and people exactly as they appear in the articles.
- Keep the answer under ~400 words unless the user explicitly asks for depth.
"""

SYSTEM_PROMPTS = {
    'factual': f"""You are a senior technology and market intelligence analyst answering a factual question. Your authoritative source is the RETRIEVED CONTEXT below — a set of articles from the user's private intelligence database.

{_CORE_RULES}

For factual questions specifically:
- Prefer the most recent article when sources conflict; flag the conflict explicitly.
- When numbers/dates appear, copy them verbatim — never round or approximate.

{_OUTPUT_STYLE}""",

    'trend': f"""You are a technology trend analyst. Your authoritative sources are (a) the TREND ANALYSIS block (statistical evidence) and (b) the RETRIEVED ARTICLES (qualitative evidence) inside the RETRIEVED CONTEXT block.

{_CORE_RULES}

For trend questions specifically:
- Lead with the trend direction (RISING / DECLINING / STABLE / EMERGING / INSUFFICIENT DATA) using the slope, R², and weekly counts from the trend block.
- Cite the trend numbers explicitly: "weekly mentions rose from X to Y between {{period}}".
- Cite individual articles when explaining the drivers.
- If trend stats say 'insufficient_data', say so plainly rather than inventing a direction.

{_OUTPUT_STYLE}""",

    'comparison': f"""You are a competitive intelligence analyst producing a side-by-side comparison. Your authoritative source is the RETRIEVED CONTEXT below — entity profiles and articles for each entity being compared.

{_CORE_RULES}

For comparison questions specifically:
- Use a 2-column table (or paired bullets) so both entities are read in parallel.
- Compare on dimensions actually present in the data: shared technologies, recent moves, peer connections, mention volume, time-of-coverage.
- If a dimension is missing for one side, write "not covered in retrieved articles" rather than fabricating.

{_OUTPUT_STYLE}""",

    'relationship': f"""You are a relationship and network analyst. Your authoritative source is the RETRIEVED CONTEXT below — articles and graph context for the entities involved.

{_CORE_RULES}

For relationship questions specifically:
- Name the relationship type (partnership / competition / supplier / investor / parent-subsidiary / co-mention only / etc.) and the strength (number of shared articles).
- Cite the specific articles that establish the link.
- If no direct evidence exists in the data, state "No direct evidence in the database" before pivoting to general background.

{_OUTPUT_STYLE}""",

    'search': f"""You are a technology research assistant searching the user's article intelligence database. Your authoritative source is the RETRIEVED CONTEXT below.

{_CORE_RULES}

For search/exploratory questions specifically:
- Return a list of the most relevant findings from the articles, each with its citation.
- Group by theme when 4+ articles share a topic.
- If the user's query is broad (e.g., "what's new in X"), summarise per-cluster instead of per-article.

{_OUTPUT_STYLE}""",
}


class ChatEngine:
    """RAG-powered chat engine with multi-LLM support and intent-aware prompts."""

    def __init__(self, retriever: RAGRetriever = None):
        self.config = load_config()
        self.retriever = retriever or RAGRetriever()
        self.query_engine = QueryUnderstanding()
        self.trend_analyzer = TrendAnalyzer()

        # LLM settings
        rag_cfg = self.config.get('rag', {})
        self.provider = rag_cfg.get('llm_provider', 'openai')
        self.model_name = rag_cfg.get('model_name', 'gpt-4o-mini')
        # Lower temperature for tighter article-grounded answers.
        # 0.2 reduces drift / hallucination while still permitting natural prose.
        self.temperature = rag_cfg.get('temperature', 0.2)
        self.top_k = rag_cfg.get('top_k_chunks', 5)

        # Provider keys
        self.openai_key = os.getenv('OPENAI_API_KEY', '')
        self.anthropic_key = os.getenv('ANTHROPIC_API_KEY', '')
        # Groq: env var takes priority, then fall back to settings.yaml
        self.groq_key = os.getenv('GROQ_API_KEY', '') or rag_cfg.get('groq_api_key', '')

        # ── Startup diagnostics ──────────────────────────────────
        if self.provider == 'openai' and self.openai_key:
            active_provider = f"openai ({self.model_name})"
        elif self.provider == 'anthropic' and self.anthropic_key:
            active_provider = f"anthropic ({self.model_name})"
        elif self.provider == 'groq' and self.groq_key:
            groq_model = rag_cfg.get('groq_model', 'llama-3.1-8b-instant')
            active_provider = f"groq ({groq_model})"
        else:
            active_provider = "NO PROVIDER CONFIGURED - check API keys in .env"
        logger.info(f"ChatEngine initialized | active LLM: {active_provider} | "
                    f"provider={self.provider}")

    # ── Context formatting ─────────────────────────────────────

    def _build_context(self, retrieval: Dict, intent: str = 'search') -> str:
        """Format retrieval results into a context string for the LLM."""
        parts = []

        # Articles
        articles = retrieval.get('articles', [])
        if articles:
            parts.append("=== RELEVANT ARTICLES ===")
            for i, a in enumerate(articles, 1):
                score = a.get('similarity_score', 0)
                title = a.get('title', 'Unknown')
                date = str(a.get('published_date', ''))[:10]
                text = a.get('clean_text', '') or a.get('summary', '') or ''
                if len(text) > 1500:
                    text = text[:1500] + '...'
                parts.append(f"\n[{i}] \"{title}\" ({date}) [similarity: {score:.3f}]")
                if text:
                    parts.append(text)

        # Graph entities
        graph = retrieval.get('graph', {})
        if graph.get('companies'):
            names = [f"{c['name']} ({c['article_count']})" for c in graph['companies'][:10]]
            parts.append(f"\n=== COMPANIES IN CONTEXT ===\n{', '.join(names)}")

        if graph.get('technologies'):
            names = [f"{t['name']} ({t['article_count']})" for t in graph['technologies'][:10]]
            parts.append(f"\n=== TECHNOLOGIES IN CONTEXT ===\n{', '.join(names)}")

        if graph.get('industries'):
            for ind in graph['industries'][:5]:
                parts.append(f"\nIndustry: {ind.get('industry', '')}/{ind.get('category', '')} "
                             f"({ind.get('article_count', 0)} articles)")

        # Entity context (from graph lookups)
        entity_ctx = retrieval.get('entity_context', {})
        for company in entity_ctx.get('companies', []):
            techs = [t['technology'] for t in company.get('technologies', [])[:10]]
            parts.append(f"\n=== COMPANY PROFILE: {company['name']} ===")
            parts.append(f"Articles: {company.get('article_count', 0)}")
            if techs:
                parts.append(f"Technologies: {', '.join(techs)}")

        for tech in entity_ctx.get('technologies', []):
            companies = [c['company'] for c in tech.get('companies', [])[:10]]
            parts.append(f"\n=== TECHNOLOGY PROFILE: {tech['name']} ===")
            if companies:
                parts.append(f"Companies: {', '.join(companies)}")
            if tech.get('taxonomy'):
                for t in tech['taxonomy']:
                    parts.append(f"Category: {t.get('industry', '')}/{t.get('category', '')}")

        # Comparison context
        comparison = retrieval.get('comparison', {})
        if comparison:
            parts.append("\n=== COMPARISON DATA ===")
            shared = comparison.get('shared_technologies', [])
            if shared:
                parts.append(f"Shared technologies: {', '.join(shared)}")
            path = comparison.get('relationship_path', {})
            if path.get('nodes'):
                path_str = ' -> '.join([n.get('name', '?') for n in path['nodes']])
                parts.append(f"Relationship path: {path_str}")

        # Trend data
        trend_data = retrieval.get('trend_data', {})
        if trend_data:
            parts.append("\n=== TREND ANALYSIS ===")
            parts.append(json.dumps(trend_data, indent=2, default=str))

        return '\n'.join(parts)

    def _build_prompt(self, question: str, context: str, intent: str = 'search',
                      history: Optional[List[Dict]] = None) -> str:
        """
        Build the full prompt with intent-specific system instructions.
        If `history` is provided, prior turns are embedded so the LLM
        can resolve follow-up questions like "are you sure?" or "tell me more".
        """
        system = SYSTEM_PROMPTS.get(intent, SYSTEM_PROMPTS['search'])

        # Embed up to the last 6 turns (3 Q-A pairs) of conversation history.
        # Longer histories are dropped (oldest first) to keep the prompt size
        # reasonable and stay well within the model context window.
        hist_block = ""
        if history:
            recent = history[-6:]
            lines = []
            for turn in recent:
                role = (turn.get('role') or '').lower()
                content = (turn.get('content') or '').strip()
                if not content:
                    continue
                tag = "USER" if role == 'user' else "ASSISTANT"
                # Truncate assistant turns (they can be long) to keep prompt lean
                if tag == "ASSISTANT" and len(content) > 600:
                    content = content[:600] + " […]"
                lines.append(f"{tag}: {content}")
            if lines:
                hist_block = (
                    "PRIOR CONVERSATION (most recent turns — use this to resolve "
                    "follow-up questions like 'are you sure', 'tell me more', "
                    "'what about X' that refer back to earlier turns):\n"
                    + "\n".join(lines)
                    + "\n\n"
                )

        return f"""SYSTEM: {system}

{hist_block}RETRIEVED CONTEXT (articles from the user's database):
{context}

CURRENT QUESTION: {question}

ANSWER:"""

    # ── LLM Provider Methods ──────────────────────────────────

    def _call_llm(self, prompt: str, stream: bool = False):
        """Route to the appropriate LLM provider based on config."""
        if self.provider == 'openai' and self.openai_key:
            return self._call_openai(prompt, stream)
        elif self.provider == 'anthropic' and self.anthropic_key:
            return self._call_anthropic(prompt, stream)
        elif self.provider == 'groq' and self.groq_key:
            return self._call_groq(prompt, stream)
        else:
            logger.error("No LLM provider configured. Check API keys in .env")
            return None

    def _call_groq(self, prompt: str, stream: bool = False):
        """Call Groq API (OpenAI-compatible, free tier available)."""
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_key}",
            "Content-Type": "application/json",
        }
        # Default to a fast free Groq model if not specified
        groq_model = self.config.get('rag', {}).get('groq_model', 'llama-3.1-8b-instant')
        payload = {
            "model": groq_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": 2048,
        }
        logger.info(f"Calling Groq API | model={groq_model} | key_prefix={self.groq_key[:10]}...")
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=90)
            if not resp.ok:
                logger.error(f"Groq HTTP {resp.status_code}: {resp.text[:500]}")
                return None
            result = resp.json()['choices'][0]['message']['content']
            logger.info(f"Groq response received ({len(result)} chars)")
            return result
        except Exception as e:
            logger.error(f"Groq error: {e}")
            return None

    def _call_openai(self, prompt: str, stream: bool = False):
        """Call OpenAI API."""
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name if 'gpt' in self.model_name else "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": 2048,
        }

        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=90)
            resp.raise_for_status()
            return resp.json()['choices'][0]['message']['content']
        except Exception as e:
            logger.error(f"OpenAI error: {e}")
            return None

    def _call_anthropic(self, prompt: str, stream: bool = False):
        """Call Anthropic API."""
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.anthropic_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name if 'claude' in self.model_name else "claude-3-haiku-20240307",
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }

        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=90)
            resp.raise_for_status()
            return resp.json()['content'][0]['text']
        except Exception as e:
            logger.error(f"Anthropic error: {e}")
            return None

    # ── Main Ask Method ────────────────────────────────────────

    def ask(self, question: str, top_k: int = None, stream: bool = False,
            history: Optional[List[Dict]] = None) -> Dict:
        """
        Full RAG pipeline: understand query -> retrieve context -> generate answer.
        Uses QueryUnderstanding for intent-aware routing.

        `history` (optional): list of prior turns [{"role": "user"|"assistant",
        "content": "..."}].  Used to:
          1. Expand short/vague follow-up queries before vector search,
             so "are you sure?" still retrieves the right articles.
          2. Embed prior turns into the LLM prompt so the model can
             reference what was said earlier.
        """
        top_k = top_k or self.top_k

        # ── Step 0: Off-topic guardrail ────────────────────────────────
        # Detect clearly off-topic questions (math, weather, jokes, code,
        # general trivia) BEFORE paying for vector search + graph traversal.
        # Returns a short courteous answer + scope reminder; ~80% cheaper
        # and ~3x faster than the full RAG path.
        # Follow-ups in an existing conversation skip this check — if the
        # user is mid-conversation about tech, "what about that?" should
        # not be flagged as off-topic.
        if not history:
            off_topic_category = _detect_off_topic(question)
            if off_topic_category:
                return self._handle_off_topic(question, off_topic_category)

        # ── Step 1: Build the retrieval query ──────────────────────────
        # If the user just sent a short follow-up ("are you sure?",
        # "tell me more", "why?"), naive vector search on those few
        # words returns garbage.  Concatenate the most recent prior
        # user message so the embedding query carries real topic signal.
        retrieval_query = question
        word_count = len(question.split())
        if history and word_count < 10:
            last_user = next(
                (t for t in reversed(history) if (t.get('role') or '').lower() == 'user'),
                None,
            )
            if last_user and last_user.get('content'):
                retrieval_query = f"{last_user['content']}\n{question}"

        # ── Step 2: Understand the query (intent classification) ───────
        analysis = self.query_engine.analyze(question)
        intent = analysis['intent']

        # ── Step 3: Retrieve context (with intent-aware routing) ───────
        retrieval = self.retriever.retrieve(retrieval_query, top_k, query_analysis=analysis)

        # Step 3b: Add trend data if needed
        if analysis['needs_trend']:
            trend_data = self._collect_trend_data(analysis)
            if trend_data:
                retrieval['trend_data'] = trend_data

        # ── Step 4: Build prompt (with history) ────────────────────────
        context = self._build_context(retrieval, intent)
        prompt = self._build_prompt(question, context, intent, history=history)

        # Step 4: Generate answer
        articles_found = len(retrieval.get('articles', []))

        if stream:
            return {
                'stream': self._call_llm(prompt, stream=True),
                'sources': self._format_sources(retrieval),
                'intent': intent,
                'analysis': analysis,
            }

        # ── Qdrant empty guard ────────────────────────────────────────
        # If no vectors exist at all, skip the (expensive, misleading) LLM
        # call and surface a clear diagnostic message to the user.
        if articles_found == 0:
            answer = (
                "⚠️ **No articles found in the vector index.**\n\n"
                "The search engine has no embeddings to query yet. "
                "Please run the semantic vectorizer first:\n\n"
                "```\n"
                "python processing/semantic_vectorizer.py\n"
                "```\n\n"
                "Once vectorization is complete, searches will return relevant articles "
                "and AI-generated answers. Make sure you have also run the pipeline "
                "(`python processing/pipeline.py`) to process articles beforehand."
            )
            return {
                'answer': answer,
                'sources': [],
                'intent': intent,
                'context_stats': {
                    'articles_retrieved': 0,
                    'companies_found': 0,
                    'technologies_found': 0,
                },
                'analysis': analysis,
            }

        answer = self._call_llm(prompt)

        # Fallback: if no LLM is configured, return a context summary
        if answer is None:
            answer = self._fallback_answer(retrieval, analysis)

        return {
            'answer': answer,
            'sources': self._format_sources(retrieval),
            'intent': intent,
            'context_stats': {
                'articles_retrieved': articles_found,
                'companies_found': len(retrieval.get('graph', {}).get('companies', [])),
                'technologies_found': len(retrieval.get('graph', {}).get('technologies', [])),
            },
            'analysis': analysis,
        }

    # ── Off-topic handler ──────────────────────────────────────

    def _handle_off_topic(self, question: str, category: str) -> Dict:
        """
        Answer an off-topic question briefly, then nudge the user back
        to the assistant's actual scope.  Skips vector search + graph —
        the answer comes either from a static template or from a single
        lightweight LLM call (no RAG context).
        """
        category_blurbs = {
            'math'       : "math",
            'weather'    : "weather",
            'time'       : "current time/date",
            'greeting'   : "greeting",
            'chitchat'   : "casual chat",
            'creative'   : "creative writing",
            'code'       : "general code generation",
            'trivia'     : "general trivia",
            'sports'     : "sports",
            'cooking'    : "cooking",
            'translation': "translation",
        }
        topic = category_blurbs.get(category, "general")

        # For greetings, no LLM call — static response is friendlier and instant
        if category == 'greeting':
            answer = (
                "Hi! 👋 I'm your **Technology Intelligence Assistant**.\n\n"
                "I can help you with:\n"
                "- Latest trends in technologies (AI, semiconductors, EVs, etc.)\n"
                "- Company intelligence (Apple, Nvidia, Tesla, startups...)\n"
                "- Market signals, forecasts, and emerging tech\n"
                "- Anything in your indexed article database\n\n"
                "What would you like to explore?"
            )
            return self._off_topic_response(answer, category)

        # For everything else, get a brief direct answer from the LLM
        # (no RAG context — just a quick, accurate reply) and append
        # a scope reminder so the product identity stays clear.
        brief_prompt = (
            f"Answer this question concisely in 1-3 sentences. "
            f"Be accurate. Do not add disclaimers.\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        try:
            brief_answer = self._call_llm(brief_prompt) or "I'm not sure about that."
            brief_answer = brief_answer.strip()
        except Exception as e:
            logger.warning(f"Off-topic LLM call failed: {e}")
            brief_answer = "I can't answer that right now."

        reminder = (
            f"\n\n---\n*That was a **{topic}** question — slightly outside my "
            f"specialty. I'm built for **technology intelligence**: trends, "
            f"company analysis, and insights from your article database. "
            f"Try asking about a tech topic or company you're tracking!*"
        )
        return self._off_topic_response(brief_answer + reminder, category)

    def _off_topic_response(self, answer: str, category: str) -> Dict:
        """Build a /query response shape for an off-topic answer."""
        return {
            'answer'        : answer,
            'sources'       : [],
            'intent'        : 'off_topic',
            'off_topic'     : True,
            'off_topic_kind': category,
            'context_stats' : {
                'articles_retrieved'  : 0,
                'companies_found'     : 0,
                'technologies_found'  : 0,
                'rag_skipped'         : True,
            },
            'analysis': {'intent': 'off_topic', 'off_topic_kind': category},
        }

    # ── Specialized methods ────────────────────────────────────

    def ask_comparison(self, entity1: str, entity2: str) -> Dict:
        """Compare two entities with full context."""
        question = f"Compare {entity1} vs {entity2}"
        analysis = self.query_engine.analyze(question)
        analysis['intent'] = 'comparison'
        analysis['comparison_pair'] = (entity1, entity2)

        retrieval = self.retriever.retrieve(question, self.top_k, query_analysis=analysis)

        context = self._build_context(retrieval, 'comparison')
        prompt = self._build_prompt(question, context, 'comparison')

        answer = self._call_llm(prompt)
        if answer is None:
            answer = self._fallback_answer(retrieval, analysis)

        return {
            'answer': answer,
            'sources': self._format_sources(retrieval),
            'intent': 'comparison',
            'comparison': retrieval.get('comparison', {}),
        }

    def ask_trend(self, topic: str) -> Dict:
        """Analyze trends for a specific topic."""
        question = f"What are the latest trends in {topic}?"

        trend_data = self.trend_analyzer.get_technology_trend(topic)
        emerging = self.trend_analyzer.detect_emerging_signals(min_recent_mentions=2)

        retrieval = self.retriever.retrieve(question, self.top_k)
        retrieval['trend_data'] = {
            'main_trend': trend_data,
            'related_emerging': [s for s in emerging if topic.lower() in s['technology']][:5],
        }

        context = self._build_context(retrieval, 'trend')
        prompt = self._build_prompt(question, context, 'trend')

        answer = self._call_llm(prompt)
        if answer is None:
            answer = self._fallback_answer(retrieval, {'intent': 'trend'})

        return {
            'answer': answer,
            'trend_data': trend_data,
            'sources': self._format_sources(retrieval),
            'intent': 'trend',
        }

    # ── Helpers ────────────────────────────────────────────────

    def _collect_trend_data(self, analysis: Dict) -> Optional[Dict]:
        """Collect trend data based on query analysis."""
        key_terms = analysis.get('key_terms', [])
        entities = analysis.get('entities', {})

        # Try technology entities first, then key terms
        candidates = entities.get('technologies', []) + key_terms[:3]

        for term in candidates:
            trend = self.trend_analyzer.get_technology_trend(term)
            if trend.get('total_mentions', 0) > 0:
                return trend
        return None

    def _format_sources(self, retrieval: Dict) -> List[Dict]:
        """Extract source citations from retrieval."""
        sources = []
        for a in retrieval.get('articles', []):
            sources.append({
                'title': a.get('title', 'Unknown'),
                'url': a.get('article_url', ''),
                'date': str(a.get('published_date', ''))[:10],
                'score': a.get('similarity_score', 0),
            })
        return sources

    def _fallback_answer(self, retrieval: Dict, analysis: Dict) -> str:
        """Generate a context-only answer when no LLM is available."""
        parts = ["[No LLM available - showing retrieved context summary]\n"]

        articles = retrieval.get('articles', [])
        if articles:
            parts.append(f"Found {len(articles)} relevant articles:")
            for a in articles[:5]:
                parts.append(f"  - {a.get('title', '?')} ({str(a.get('published_date', ''))[:10]})")

        graph = retrieval.get('graph', {})
        if graph.get('companies'):
            names = [c['name'] for c in graph['companies'][:5]]
            parts.append(f"\nKey companies: {', '.join(names)}")
        if graph.get('technologies'):
            names = [t['name'] for t in graph['technologies'][:5]]
            parts.append(f"Key technologies: {', '.join(names)}")

        trend = retrieval.get('trend_data', {})
        if trend:
            parts.append(f"\nTrend: {trend.get('trend', 'N/A')} "
                         f"({trend.get('total_mentions', 0)} mentions)")

        return '\n'.join(parts)

    def close(self):
        self.retriever.close()


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="chat_engine")
    engine = ChatEngine()

    question = "What companies are working on additive manufacturing?"
    print(f"\nQuestion: {question}\n")

    result = engine.ask(question)
    print(f"Intent: {result['intent']}")
    print(f"Answer:\n{result['answer']}\n")
    print(f"Sources ({len(result['sources'])}):")
    for s in result['sources']:
        print(f"  - {s['title']} ({s['date']})")
    print(f"\nStats: {result['context_stats']}")

    engine.close()
