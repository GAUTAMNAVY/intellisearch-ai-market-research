"""
Company search service.

Strategy:
    1. Try Elasticsearch (BM25 + kNN hybrid via `es_search_service.search_engine`).
    2. On any failure, fall back to a Postgres ILIKE query — this is slow at
       scale but guarantees the UI never goes blank if ES is down.

The fallback path runs the same SearchFilters logic against companies_final
so the response contract is identical.
"""

from __future__ import annotations

import uuid
import time
from typing import Optional

import structlog
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.models.company import Company
from app.models.search_log import SearchLog
from app.schemas.company import (
    CompanyResponse,
    FacetItem,
    FacetsResponse,
    SearchFilters,
    SearchResponse,
)
from app.services.es_search_service import search_engine

log = structlog.get_logger()


# ──────────────────────────────────────────────
# Public API — preferred entrypoint for the route layer
# ──────────────────────────────────────────────
def search_companies(
    db: Session,
    query: str = "",
    filters: Optional[SearchFilters] = None,
    page: int = 1,
    page_size: int = 12,
    sort_by: str = "relevance",
) -> SearchResponse:
    """Search via Elasticsearch with Postgres fallback."""
    filters = filters or SearchFilters()
    t_start = time.monotonic()

    # ── Try ES first ──────────────────────────────
    if search_engine.is_available:
        try:
            result = search_engine.search(query, filters, page, page_size, sort_by)
            _log_search(db, query, result.total_hits, filters, result.duration_ms, backend="es")
            return result
        except Exception as e:
            log.warning("es_search_failed_falling_back", error=str(e))
            # fall through to Postgres

    # ── Postgres fallback ─────────────────────────
    result = _search_postgres(db, query, filters, page, page_size, sort_by)
    duration_ms = int((time.monotonic() - t_start) * 1000)
    result.duration_ms = duration_ms
    _log_search(db, query, result.total_hits, filters, duration_ms, backend="postgres")
    return result


def get_facets(db: Session, query: str = "") -> FacetsResponse:
    """ES facets with Postgres fallback."""
    if search_engine.is_available:
        try:
            return search_engine.get_facets(query)
        except Exception as e:
            log.warning("es_facets_failed_falling_back", error=str(e))
    return _facets_postgres(db, query)


def get_company_by_id(db: Session, company_id: str) -> Optional[CompanyResponse]:
    """ES get_by_id with Postgres fallback. Postgres is the source of truth, so
    use it directly when ES is unavailable."""
    company = db.query(Company).filter(
        Company.id == company_id, Company.is_active == True
    ).first()
    if not company:
        return None
    return _to_response(company)


def get_similar_companies(
    db: Session, company_id: str, limit: int = 4
) -> list[CompanyResponse]:
    """Semantic similarity via ES kNN, Postgres same-industry fallback."""
    if search_engine.is_available and search_engine.supports_knn:
        try:
            similar = search_engine.get_similar(company_id, limit)
            if similar:
                return similar
        except Exception as e:
            log.warning("es_similar_failed_falling_back", error=str(e))

    # Fallback: same macro_industry sorted by quality
    source = db.query(Company).filter(Company.id == company_id).first()
    if not source:
        return []
    q = db.query(Company).filter(
        Company.id != company_id, Company.is_active == True
    )
    if source.macro_industry:
        q = q.filter(Company.macro_industry == source.macro_industry)
    rows = q.order_by(Company.data_quality_score.desc()).limit(limit).all()
    return [_to_response(c) for c in rows]


# ──────────────────────────────────────────────
# Internal: Postgres fallback implementations
# ──────────────────────────────────────────────
def _to_response(company: Company) -> CompanyResponse:
    keywords = company.niche_keywords or []
    if not isinstance(keywords, list):
        try:
            keywords = list(keywords)
        except Exception:
            keywords = []
    return CompanyResponse(
        id=company.id,
        name=company.name,
        description=company.description,
        macro_industry=company.macro_industry,
        sub_industry=company.sub_industry,
        taxonomy_score=company.taxonomy_score,
        niche_keywords=keywords,
        employee_range=company.employee_range,
        founded_year=company.founded_year,
        hq_city=company.hq_city,
        hq_country=company.hq_country,
        website=company.website,
        is_b2b=company.is_b2b,
        data_quality_score=company.data_quality_score,
        is_active=company.is_active,
        indexed_in_es=company.indexed_in_es,
        created_at=company.created_at,
        updated_at=company.updated_at,
    )


def _search_postgres(
    db: Session,
    query: str,
    filters: SearchFilters,
    page: int,
    page_size: int,
    sort_by: str,
) -> SearchResponse:
    page = max(1, page)
    page_size = min(max(1, page_size), 50)

    q = db.query(Company).filter(
        Company.is_active == True,
        Company.duplicate_of == None,   # exclude entity-resolution duplicates
    )

    if query:
        term = f"%{query}%"
        q = q.filter(
            or_(
                Company.name.ilike(term),
                Company.description.ilike(term),
                Company.sub_industry.ilike(term),
                Company.macro_industry.ilike(term),
                Company.hq_city.ilike(term),
            )
        )

    if filters.hq_country:
        q = q.filter(Company.hq_country == filters.hq_country)
    if filters.macro_industry:
        q = q.filter(Company.macro_industry == filters.macro_industry)
    if filters.sub_industry:
        q = q.filter(Company.sub_industry == filters.sub_industry)
    if filters.employee_range:
        q = q.filter(Company.employee_range == filters.employee_range)
    if filters.is_b2b is not None:
        q = q.filter(Company.is_b2b == filters.is_b2b)
    if filters.founded_year_min:
        q = q.filter(Company.founded_year >= filters.founded_year_min)
    if filters.founded_year_max:
        q = q.filter(Company.founded_year <= filters.founded_year_max)
    if filters.min_quality:
        q = q.filter(Company.data_quality_score >= filters.min_quality)

    if sort_by == "quality":
        q = q.order_by(Company.data_quality_score.desc())
    elif sort_by == "founded":
        q = q.order_by(Company.founded_year.asc())
    elif sort_by == "name":
        q = q.order_by(Company.name.asc())
    else:
        q = q.order_by(Company.data_quality_score.desc(), Company.name.asc())

    total = q.count()
    offset = (page - 1) * page_size
    rows = q.offset(offset).limit(page_size).all()

    return SearchResponse(
        query=query,
        total_hits=total,
        hits=[_to_response(c) for c in rows],
        page=page,
        page_size=page_size,
        duration_ms=0,
        filters_applied=filters.model_dump(exclude_none=True),
    )


def _facets_postgres(db: Session, query: str = "") -> FacetsResponse:
    base_q = db.query(Company).filter(
        Company.is_active == True,
        Company.duplicate_of == None,
    )
    if query:
        term = f"%{query}%"
        base_q = base_q.filter(
            or_(
                Company.name.ilike(term),
                Company.description.ilike(term),
                Company.sub_industry.ilike(term),
            )
        )

    def _facet(col):
        rows = (
            base_q.with_entities(col, func.count(Company.id).label("cnt"))
            .filter(col != None)
            .group_by(col)
            .order_by(func.count(Company.id).desc())
            .limit(25)
            .all()
        )
        return [FacetItem(value=r[0], count=r[1]) for r in rows]

    return FacetsResponse(
        macro_industries=_facet(Company.macro_industry),
        hq_countries=_facet(Company.hq_country),
        employee_ranges=_facet(Company.employee_range),
        sub_industries=_facet(Company.sub_industry),
    )


# ──────────────────────────────────────────────
# Search logging (works against both backends)
# ──────────────────────────────────────────────
def _log_search(
    db: Session,
    query: str,
    total: int,
    filters: SearchFilters,
    duration_ms: int,
    backend: str,
) -> None:
    try:
        filters_used = filters.model_dump(exclude_none=True)
        filters_used["_backend"] = backend
        entry = SearchLog(
            id=str(uuid.uuid4()),
            query=(query or "")[:500],
            result_count=total,
            filters_used=filters_used,
            response_time_ms=duration_ms,
        )
        db.add(entry)
        db.commit()
    except Exception as e:
        log.warning("search_log_failed", error=str(e))
        db.rollback()
