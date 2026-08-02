"""
Elasticsearch hybrid-search service for the UI backend.

Provides:
  * Hybrid kNN (semantic) + BM25 (keyword) search with Reciprocal Rank Fusion
  * Redis result caching (md5 query key, TTL from settings)
  * Aggregation-based facets (industry, country, employee range, sub-industry)
  * get_company_by_id and similar-companies (kNN by stored vector)

Designed to fail-open: if ES is unreachable, the caller can fall back to
Postgres ILIKE search instead of crashing.

This module is intentionally self-contained — it does not import from the
pipeline's `search/` package so the UI backend stays deployable on its own.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Optional

import structlog
from elasticsearch import Elasticsearch, NotFoundError
import redis

from app.config import settings
from app.schemas.company import (
    CompanyResponse,
    FacetItem,
    FacetsResponse,
    SearchFilters,
    SearchResponse,
)

log = structlog.get_logger()


# ──────────────────────────────────────────────
# Singleton holder — initialised once at startup
# ──────────────────────────────────────────────
class SearchEngine:
    """Thread-safe singleton wrapping Elasticsearch + Redis + the embedding model."""

    KNN_K = 30
    KNN_NUM_CANDIDATES = 150
    RRF_WINDOW = 100   # internal merge window — large enough to support paging up to ~page 8
    RRF_RANK_CONSTANT = 60

    _instance: Optional["SearchEngine"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.es: Optional[Elasticsearch] = None
        self.redis: Optional[redis.Redis] = None
        self._model = None
        self._ready = False
        self._es_ok = False
        self._redis_ok = False
        self._model_ok = False

    # ── Lifecycle ─────────────────────────────────
    def connect(self) -> None:
        """Connect to ES + Redis + lazy-load the sentence-transformer.

        Each component is tried independently — missing pieces only degrade
        functionality, they don't prevent startup. Repeat calls are no-ops.
        """
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return

            # Elasticsearch
            if settings.ENABLE_ES_SEARCH:
                try:
                    self.es = Elasticsearch(
                        settings.ELASTICSEARCH_URL,
                        request_timeout=10,
                        retry_on_timeout=True,
                        max_retries=2,
                    )
                    if self.es.ping():
                        self._es_ok = True
                        log.info("es_connected", url=settings.ELASTICSEARCH_URL)
                    else:
                        log.warning("es_ping_failed", url=settings.ELASTICSEARCH_URL)
                except Exception as e:
                    log.warning("es_connect_failed", error=str(e))

            # Redis (optional — search works without cache)
            try:
                self.redis = redis.from_url(
                    settings.REDIS_URL, decode_responses=True, socket_timeout=2
                )
                self.redis.ping()
                self._redis_ok = True
                log.info("redis_connected", url=settings.REDIS_URL)
            except Exception as e:
                log.warning("redis_connect_failed", error=str(e))

            # Sentence-transformer (only if kNN enabled)
            if settings.ENABLE_KNN_SEARCH and self._es_ok:
                try:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(settings.SENTENCE_MODEL)
                    self._model_ok = True
                    log.info("embedding_model_loaded", model=settings.SENTENCE_MODEL)
                except Exception as e:
                    log.warning("embedding_model_load_failed", error=str(e))

            self._ready = True

    @property
    def is_available(self) -> bool:
        """True if ES is reachable and we can serve at least BM25 search."""
        return self._es_ok

    @property
    def supports_knn(self) -> bool:
        return self._es_ok and self._model_ok

    # ── Public API ────────────────────────────────
    def search(
        self,
        query: str,
        filters: SearchFilters,
        page: int,
        page_size: int,
        sort_by: str,
    ) -> SearchResponse:
        """Execute hybrid search. Raises if ES is unavailable — callers should catch."""
        if not self._es_ok:
            raise RuntimeError("Elasticsearch is not available")

        page = max(1, page)
        page_size = max(1, min(page_size, 50))
        t_start = time.monotonic()

        filters_dict = filters.model_dump(exclude_none=True)

        # Try cache
        cache_key = self._cache_key(query, filters_dict, page, page_size, sort_by)
        cached = self._cache_get(cache_key)
        if cached is not None:
            cached["duration_ms"] = int((time.monotonic() - t_start) * 1000)
            return SearchResponse(**cached)

        # Build + execute ES query
        body = self._build_body(query, filters_dict, sort_by, fetch_size=self.RRF_WINDOW)
        try:
            response = self.es.search(index=settings.ES_INDEX_NAME, body=body)
        except Exception as e:
            log.error("es_search_failed", error=str(e), query=query)
            raise

        all_hits = self._parse_hits(response)
        total = response.get("hits", {}).get("total", {}).get("value", len(all_hits))

        # Client-side pagination over the RRF window
        start = (page - 1) * page_size
        end = start + page_size
        page_hits = all_hits[start:end]

        duration_ms = int((time.monotonic() - t_start) * 1000)
        result = SearchResponse(
            query=query,
            total_hits=total,
            hits=page_hits,
            page=page,
            page_size=page_size,
            duration_ms=duration_ms,
            filters_applied=filters_dict,
        )

        # Cache (best-effort)
        self._cache_set(cache_key, result.model_dump(mode="json"))
        return result

    def get_facets(self, query: str = "") -> FacetsResponse:
        """Aggregate counts for sidebar filters."""
        if not self._es_ok:
            raise RuntimeError("Elasticsearch is not available")

        agg_body: dict[str, Any] = {
            "size": 0,
            "aggs": {
                "macro_industries": {"terms": {"field": "macro_industry", "size": 25}},
                "hq_countries": {"terms": {"field": "hq_country", "size": 50}},
                "employee_ranges": {"terms": {"field": "employee_range", "size": 10}},
                "sub_industries": {"terms": {"field": "sub_industry", "size": 30}},
            },
        }

        bool_q: dict[str, Any] = {"filter": [{"term": {"is_active": True}}]}
        if query:
            bool_q["must"] = [
                {
                    "multi_match": {
                        "query": query,
                        "fields": ["name^2", "description", "sub_industry"],
                        "fuzziness": "AUTO",
                    }
                }
            ]
        agg_body["query"] = {"bool": bool_q}

        try:
            response = self.es.search(index=settings.ES_INDEX_NAME, body=agg_body)
        except Exception as e:
            log.error("es_facets_failed", error=str(e))
            raise

        aggs = response.get("aggregations", {})

        def _to_facets(key: str) -> list[FacetItem]:
            buckets = aggs.get(key, {}).get("buckets", [])
            return [FacetItem(value=b["key"], count=b["doc_count"]) for b in buckets]

        return FacetsResponse(
            macro_industries=_to_facets("macro_industries"),
            hq_countries=_to_facets("hq_countries"),
            employee_ranges=_to_facets("employee_ranges"),
            sub_industries=_to_facets("sub_industries"),
        )

    def get_company(self, company_id: str) -> Optional[CompanyResponse]:
        if not self._es_ok:
            raise RuntimeError("Elasticsearch is not available")
        try:
            doc = self.es.get(index=settings.ES_INDEX_NAME, id=company_id)
            return self._hit_to_response(doc["_source"])
        except NotFoundError:
            return None

    def get_similar(self, company_id: str, limit: int = 4) -> list[CompanyResponse]:
        """kNN similarity by the stored embedding_vector of the source document."""
        if not self._es_ok:
            raise RuntimeError("Elasticsearch is not available")
        try:
            doc = self.es.get(
                index=settings.ES_INDEX_NAME, id=company_id, _source=["embedding_vector"]
            )
        except NotFoundError:
            return []

        vec = doc.get("_source", {}).get("embedding_vector")
        if not vec:
            # No vector stored — fall back to same-industry by getting the doc
            return []

        body = {
            "size": limit + 1,  # +1 because the source doc itself will match
            "knn": {
                "field": "embedding_vector",
                "query_vector": vec,
                "k": limit + 1,
                "num_candidates": 50,
                "filter": [{"term": {"is_active": True}}],
            },
            "_source": {"excludes": ["embedding_vector"]},
        }
        try:
            response = self.es.search(index=settings.ES_INDEX_NAME, body=body)
        except Exception as e:
            log.error("es_similar_failed", error=str(e))
            return []

        out: list[CompanyResponse] = []
        for hit in response.get("hits", {}).get("hits", []):
            src = hit["_source"]
            if src.get("company_id") == company_id or hit.get("_id") == company_id:
                continue
            out.append(self._hit_to_response(src))
            if len(out) >= limit:
                break
        return out

    # ── Private: query building ───────────────────
    def _build_body(
        self,
        query: str,
        filters: dict,
        sort_by: str,
        fetch_size: int,
    ) -> dict:
        filter_clauses = self._build_filters(filters)
        base_filter = [{"term": {"is_active": True}}] + filter_clauses

        if not query:
            # No query → straight filter + sort
            body: dict[str, Any] = {
                "size": fetch_size,
                "track_total_hits": True,
                "query": {"bool": {"filter": base_filter}},
                "_source": {"excludes": ["embedding_vector"]},
            }
            body["sort"] = self._sort_clause(sort_by)
            return body

        # Hybrid: BM25 must + optional kNN
        body = {
            "size": fetch_size,
            "track_total_hits": True,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": [
                                    "name^3",
                                    "description^2",
                                    "sub_industry^2",
                                    "niche_keywords^1.5",
                                    "macro_industry",
                                ],
                                "type": "best_fields",
                                "fuzziness": "AUTO",
                                "minimum_should_match": "1",
                            }
                        }
                    ],
                    "filter": base_filter,
                }
            },
            "_source": {"excludes": ["embedding_vector"]},
        }

        # Add kNN if model loaded
        if self.supports_knn:
            try:
                vec = self._model.encode(
                    [query.strip()],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )[0].tolist()
                body["knn"] = {
                    "field": "embedding_vector",
                    "query_vector": vec,
                    "k": self.KNN_K,
                    "num_candidates": self.KNN_NUM_CANDIDATES,
                    "filter": base_filter,
                    "boost": 0.5,
                }
            except Exception as e:
                log.warning("query_encode_failed", error=str(e))

        # Sort overrides relevance only if explicitly requested
        if sort_by in {"quality", "founded", "name"}:
            body["sort"] = self._sort_clause(sort_by)

        return body

    def _build_filters(self, filters: dict) -> list[dict]:
        clauses: list[dict] = []
        for key, value in filters.items():
            if value is None or value == "":
                continue
            if key in {"hq_country", "hq_city", "macro_industry",
                       "sub_industry", "employee_range"}:
                clauses.append({"term": {key: value}})
            elif key == "is_b2b":
                clauses.append({"term": {"is_b2b": bool(value)}})
            elif key == "founded_year_min":
                clauses.append({"range": {"founded_year": {"gte": int(value)}}})
            elif key == "founded_year_max":
                clauses.append({"range": {"founded_year": {"lte": int(value)}}})
            elif key == "min_quality":
                clauses.append({"range": {"data_quality_score": {"gte": int(value)}}})
        return clauses

    def _sort_clause(self, sort_by: str) -> list[dict]:
        if sort_by == "quality":
            return [{"data_quality_score": "desc"}, {"name.keyword": "asc"}]
        if sort_by == "founded":
            return [{"founded_year": {"order": "asc", "missing": "_last"}}]
        if sort_by == "name":
            return [{"name.keyword": "asc"}]
        return [{"_score": "desc"}, {"data_quality_score": "desc"}]

    # ── Private: result parsing ───────────────────
    def _parse_hits(self, response: dict) -> list[CompanyResponse]:
        hits = response.get("hits", {}).get("hits", [])
        return [self._hit_to_response(h["_source"]) for h in hits]

    def _hit_to_response(self, src: dict) -> CompanyResponse:
        kws = src.get("niche_keywords") or []
        if isinstance(kws, str):
            try:
                kws = json.loads(kws)
            except Exception:
                kws = []

        return CompanyResponse(
            id=src.get("company_id") or src.get("id", ""),
            name=src.get("name", ""),
            description=src.get("description"),
            macro_industry=src.get("macro_industry"),
            sub_industry=src.get("sub_industry"),
            taxonomy_score=src.get("taxonomy_score"),
            niche_keywords=kws if isinstance(kws, list) else [],
            employee_range=src.get("employee_range"),
            founded_year=src.get("founded_year"),
            hq_city=src.get("hq_city"),
            hq_country=src.get("hq_country"),
            website=src.get("website"),
            is_b2b=src.get("is_b2b"),
            data_quality_score=src.get("data_quality_score", 0),
            is_active=src.get("is_active", True),
            indexed_in_es=True,
            created_at=src.get("created_at"),
            updated_at=src.get("updated_at"),
        )

    # ── Private: cache ────────────────────────────
    def _cache_key(self, query: str, filters: dict, page: int, page_size: int, sort_by: str) -> str:
        raw = f"{query.lower().strip()}|{json.dumps(filters, sort_keys=True)}|{page}|{page_size}|{sort_by}"
        return f"ui:search:{hashlib.md5(raw.encode()).hexdigest()}"

    def _cache_get(self, key: str) -> Optional[dict]:
        if not self._redis_ok:
            return None
        try:
            val = self.redis.get(key)
            return json.loads(val) if val else None
        except Exception:
            return None

    def _cache_set(self, key: str, value: dict) -> None:
        if not self._redis_ok:
            return
        try:
            self.redis.setex(key, settings.REDIS_CACHE_TTL, json.dumps(value, default=str))
        except Exception as e:
            log.warning("cache_set_failed", error=str(e))


# Module-level singleton
search_engine = SearchEngine()
