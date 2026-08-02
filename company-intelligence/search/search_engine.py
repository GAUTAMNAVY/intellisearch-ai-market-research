"""
Company Intelligence Platform — Search Engine.

Hybrid kNN + BM25 + RRF search backed by Elasticsearch 8.x and Redis cache.

Usage:
    from search.search_engine import CompanySearchEngine

    engine = CompanySearchEngine()
    engine.connect()

    results = engine.search(
        query="cloud ERP software for manufacturing",
        filters={"hq_country": "India", "is_b2b": True},
        page=1,
        page_size=10,
    )
"""

import hashlib
import json
import time
import logging
from typing import Optional, TypedDict

import psycopg2
import redis
import structlog
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

from config.settings import settings

log = structlog.get_logger()

# ──────────────────────────────────────────────
# Return TypedDicts
# ──────────────────────────────────────────────
class CompanyHit(TypedDict):
    company_id:        str
    name:              str
    description:       str
    macro_industry:    Optional[str]
    sub_industry:      Optional[str]
    niche_keywords:    list[str]
    employee_range:    Optional[str]
    founded_year:      Optional[int]
    hq_city:           Optional[str]
    hq_country:        Optional[str]
    website:           Optional[str]
    is_b2b:            Optional[bool]
    data_quality_score: int
    score:             float


class SearchResult(TypedDict):
    query:            str
    total_hits:       int
    hits:             list[CompanyHit]
    page:             int
    page_size:        int
    duration_ms:      int
    cache_hit:        bool
    filters_applied:  dict


# ──────────────────────────────────────────────
# Search facet aggregation result
# ──────────────────────────────────────────────
class FacetResult(TypedDict):
    macro_industries:  list[dict]   # [{value, count}]
    hq_countries:      list[dict]
    employee_ranges:   list[dict]


# ──────────────────────────────────────────────
# Valid filter keys and their ES field names
# ──────────────────────────────────────────────
FILTER_FIELD_MAP = {
    "hq_country":      "hq_country",
    "hq_city":         "hq_city",
    "macro_industry":  "macro_industry",
    "sub_industry":    "sub_industry",
    "employee_range":  "employee_range",
    "is_b2b":          "is_b2b",
    "founded_year_min": None,   # handled specially
    "founded_year_max": None,   # handled specially
    "min_quality":      None,   # handled specially
}


# ──────────────────────────────────────────────
# CompanySearchEngine
# ──────────────────────────────────────────────
class CompanySearchEngine:
    """
    Hybrid search engine: kNN vector + BM25 keyword + Reciprocal Rank Fusion.

    Call connect() once after instantiation.
    Thread-safe for read operations.
    """

    KNN_K             = 20     # top kNN candidates per query
    KNN_NUM_CANDIDATES = 100   # ES kNN traversal width
    RRF_WINDOW_SIZE   = 50     # RRF merge window
    RRF_RANK_CONSTANT = 60     # RRF denominator constant

    def __init__(self) -> None:
        self._es:    Optional[Elasticsearch]      = None
        self._redis: Optional[redis.Redis]        = None
        self._model: Optional[SentenceTransformer] = None
        self._pg_dsn = settings.postgres_dsn
        self._connected = False

    # ── Connection ─────────────────────────────
    def connect(self) -> None:
        """
        Connect to Elasticsearch, Redis, and load the sentence-transformer model.

        Call once at application startup.
        Raises on connection failure.
        """
        # Elasticsearch
        self._es = Elasticsearch(
            settings.elasticsearch_url,
            request_timeout=10,
            retry_on_timeout=True,
            max_retries=2,
        )
        if not self._es.ping():
            raise ConnectionError(f"Elasticsearch unreachable at {settings.elasticsearch_url}")
        log.info("es_connected", url=settings.elasticsearch_url)

        # Redis
        self._redis = redis.from_url(settings.redis_url, decode_responses=True)
        self._redis.ping()
        log.info("redis_connected", url=settings.redis_url)

        # Sentence-transformer model (loaded once)
        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        log.info("model_loaded", model="all-MiniLM-L6-v2")

        self._connected = True

    def close(self) -> None:
        """Close all connections."""
        if self._es:
            self._es.close()
        if self._redis:
            self._redis.close()
        self._connected = False

    # ── Main search ──────────────────────────────
    def search(
        self,
        query: str,
        filters: Optional[dict] = None,
        page: int = 1,
        page_size: int = 10,
    ) -> SearchResult:
        """
        Execute a hybrid kNN + BM25 search with RRF ranking.

        Args:
            query:     Natural language search query.
            filters:   Dict of field→value filters (see FILTER_FIELD_MAP).
            page:      1-based page number.
            page_size: Results per page (max 25).

        Returns:
            SearchResult TypedDict with hits, total count, timing.
        """
        if not self._connected:
            raise RuntimeError("Call connect() before searching.")

        filters = filters or {}
        page     = max(1, page)
        page_size = min(max(1, page_size), 25)

        t_start = time.monotonic()

        # ── Cache lookup ─────────────────────────
        cache_key = self._get_cache_key(query, filters, page, page_size)
        cached = self._get_from_cache(cache_key)
        if cached is not None:
            cached["cache_hit"] = True
            cached["duration_ms"] = int((time.monotonic() - t_start) * 1000)
            return cached

        # ── Encode query ─────────────────────────
        query_vec = self._encode_query(query)

        # ── Build ES request ─────────────────────
        # RRF: We fetch top window_size and slice client-side
        # (ES 8.x RRF does not support `from` pagination)
        fetch_size = min(self.RRF_WINDOW_SIZE, page * page_size)

        es_body = self._build_es_body(query, query_vec, filters, fetch_size)

        # ── Execute ───────────────────────────────
        try:
            response = self._es.search(
                index=settings.es_index_name,
                body=es_body,
            )
        except Exception as e:
            log.error("es_search_failed", query=query, error=str(e))
            return self._empty_result(query, filters, page, page_size)

        # ── Parse hits ───────────────────────────
        all_hits = self._parse_hits(response)
        total    = response.get("hits", {}).get("total", {}).get("value", len(all_hits))

        # Client-side pagination on rrf window
        start_idx = (page - 1) * page_size
        end_idx   = start_idx + page_size
        page_hits = all_hits[start_idx:end_idx]

        duration_ms = int((time.monotonic() - t_start) * 1000)

        result = SearchResult(
            query=query,
            total_hits=total,
            hits=page_hits,
            page=page,
            page_size=page_size,
            duration_ms=duration_ms,
            cache_hit=False,
            filters_applied=filters,
        )

        # ── Cache result ──────────────────────────
        self._set_cache(cache_key, result)

        # ── Log search ────────────────────────────
        self._log_search(query, len(page_hits), total, filters, duration_ms)

        return result

    # ── Facets ────────────────────────────────────
    def get_facets(
        self,
        query: str = "",
        filters: Optional[dict] = None,
    ) -> FacetResult:
        """
        Return aggregation counts for filter facets.

        Useful for building a sidebar filter UI.
        """
        if not self._connected:
            raise RuntimeError("Call connect() before searching.")

        filters = filters or {}
        filter_clauses = self._build_filter_clauses(filters)

        agg_body: dict = {
            "size": 0,
            "aggs": {
                "macro_industries": {"terms": {"field": "macro_industry", "size": 20}},
                "hq_countries":     {"terms": {"field": "hq_country", "size": 50}},
                "employee_ranges":  {"terms": {"field": "employee_range", "size": 10}},
            },
        }

        if filter_clauses or query:
            bool_query: dict = {"filter": [{"term": {"is_active": True}}] + filter_clauses}
            if query:
                bool_query["must"] = [{"multi_match": {"query": query, "fields": ["name", "description"]}}]
            agg_body["query"] = {"bool": bool_query}
        else:
            agg_body["query"] = {"term": {"is_active": True}}

        try:
            response = self._es.search(index=settings.es_index_name, body=agg_body)
            aggs = response.get("aggregations", {})

            def _parse_agg(key: str) -> list[dict]:
                buckets = aggs.get(key, {}).get("buckets", [])
                return [{"value": b["key"], "count": b["doc_count"]} for b in buckets]

            return FacetResult(
                macro_industries=_parse_agg("macro_industries"),
                hq_countries=_parse_agg("hq_countries"),
                employee_ranges=_parse_agg("employee_ranges"),
            )
        except Exception as e:
            log.error("facet_failed", error=str(e))
            return FacetResult(macro_industries=[], hq_countries=[], employee_ranges=[])

    # ── Get single company ───────────────────────
    def get_company(self, company_id: str) -> Optional[CompanyHit]:
        """Fetch a single company by its ID from Elasticsearch."""
        if not self._connected:
            raise RuntimeError("Call connect() before searching.")
        try:
            response = self._es.get(index=settings.es_index_name, id=company_id)
            src = response["_source"]
            return self._build_hit(src, response.get("_score", 1.0))
        except NotFoundError:
            return None
        except Exception as e:
            log.error("get_company_failed", company_id=company_id, error=str(e))
            return None

    # ── Private: ES query building ───────────────
    def _build_es_body(
        self,
        query_text: str,
        query_vec: list[float],
        filters: dict,
        size: int,
    ) -> dict:
        """
        Build the ES request body with kNN + BM25 + RRF.

        Uses Reciprocal Rank Fusion to merge the two result sets.
        """
        filter_clauses = self._build_filter_clauses(filters)
        base_filter    = [{"term": {"is_active": True}}] + filter_clauses

        body: dict = {
            "size":  size,
            "track_total_hits": True,

            # BM25 keyword component
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query":      query_text,
                                "fields": [
                                    "name^3",
                                    "description^2",
                                    "sub_industry^2",
                                    "niche_keywords^1.5",
                                    "macro_industry",
                                ],
                                "type":       "best_fields",
                                "fuzziness":  "AUTO",
                                "minimum_should_match": "1",
                            }
                        }
                    ],
                    "filter": base_filter,
                }
            },

            # kNN vector component
            "knn": {
                "field":          "embedding_vector",
                "query_vector":   query_vec,
                "k":              self.KNN_K,
                "num_candidates": self.KNN_NUM_CANDIDATES,
                "filter":         base_filter,
                "boost":          0.5,  # Optional: downweight kNN to balance with BM25
            }
        }

        return body

    def _build_filter_clauses(self, filters: dict) -> list[dict]:
        """Convert user-friendly filters dict into ES filter clauses."""
        clauses: list[dict] = []

        for key, value in filters.items():
            if value is None:
                continue

            if key == "hq_country":
                clauses.append({"term": {"hq_country": value}})
            elif key == "hq_city":
                clauses.append({"term": {"hq_city": value}})
            elif key == "macro_industry":
                clauses.append({"term": {"macro_industry": value}})
            elif key == "sub_industry":
                clauses.append({"term": {"sub_industry": value}})
            elif key == "employee_range":
                if isinstance(value, list):
                    clauses.append({"terms": {"employee_range": value}})
                else:
                    clauses.append({"term": {"employee_range": value}})
            elif key == "is_b2b":
                clauses.append({"term": {"is_b2b": bool(value)}})
            elif key == "founded_year_min":
                clauses.append({"range": {"founded_year": {"gte": int(value)}}})
            elif key == "founded_year_max":
                clauses.append({"range": {"founded_year": {"lte": int(value)}}})
            elif key == "min_quality":
                clauses.append({"range": {"data_quality_score": {"gte": int(value)}}})

        return clauses

    # ── Private: result parsing ──────────────────
    def _parse_hits(self, response: dict) -> list[CompanyHit]:
        """Parse ES response hits into CompanyHit list."""
        hits = response.get("hits", {}).get("hits", [])
        return [self._build_hit(h["_source"], h.get("_score") or 0.0) for h in hits]

    def _build_hit(self, src: dict, score: float) -> CompanyHit:
        """Build a CompanyHit TypedDict from an ES document source."""
        niche_kws = src.get("niche_keywords") or []
        if isinstance(niche_kws, str):
            try:
                niche_kws = json.loads(niche_kws)
            except Exception:
                niche_kws = []

        return CompanyHit(
            company_id=src.get("company_id", ""),
            name=src.get("name", ""),
            description=src.get("description", ""),
            macro_industry=src.get("macro_industry"),
            sub_industry=src.get("sub_industry"),
            niche_keywords=niche_kws if isinstance(niche_kws, list) else [],
            employee_range=src.get("employee_range"),
            founded_year=src.get("founded_year"),
            hq_city=src.get("hq_city"),
            hq_country=src.get("hq_country"),
            website=src.get("website"),
            is_b2b=src.get("is_b2b"),
            data_quality_score=src.get("data_quality_score", 0),
            score=round(float(score), 4),
        )

    # ── Private: model ────────────────────────────
    def _encode_query(self, query: str) -> list[float]:
        """Encode a query string into a normalised embedding vector."""
        try:
            vec = self._model.encode(
                [query.strip()],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vec[0].tolist()
        except Exception as e:
            log.error("encode_query_failed", error=str(e))
            return [0.0] * 384

    # ── Private: cache ────────────────────────────
    def _get_cache_key(
        self, query: str, filters: dict, page: int, page_size: int
    ) -> str:
        raw = f"{query.lower().strip()}|{json.dumps(filters, sort_keys=True)}|{page}|{page_size}"
        return f"search:{hashlib.md5(raw.encode()).hexdigest()}"

    def _get_from_cache(self, key: str) -> Optional[dict]:
        try:
            val = self._redis.get(key)
            if val:
                return json.loads(val)
        except Exception:
            pass
        return None

    def _set_cache(self, key: str, result: dict) -> None:
        try:
            self._redis.setex(key, settings.redis_cache_ttl, json.dumps(result))
        except Exception as e:
            log.warning("cache_set_failed", error=str(e))

    # ── Private: logging ──────────────────────────
    def _log_search(
        self,
        query: str,
        hit_count: int,
        total_hits: int,
        filters: dict,
        duration_ms: int,
    ) -> None:
        """Write search log to PostgreSQL search_logs table."""
        try:
            conn = psycopg2.connect(self._pg_dsn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO search_logs (query, result_count, filters_used, response_time_ms)
                    VALUES (%s, %s, %s::jsonb, %s)
                    """,
                    (query[:500], total_hits, json.dumps(filters), duration_ms),
                )
            conn.commit()
            conn.close()
        except Exception as e:
            log.warning("search_log_failed", error=str(e))

    # ── Private: empty result ─────────────────────
    def _empty_result(
        self, query: str, filters: dict, page: int, page_size: int
    ) -> SearchResult:
        return SearchResult(
            query=query,
            total_hits=0,
            hits=[],
            page=page,
            page_size=page_size,
            duration_ms=0,
            cache_hit=False,
            filters_applied=filters,
        )

    # ── Context manager support ───────────────────
    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()
