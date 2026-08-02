from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class CompanyResponse(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    macro_industry: Optional[str] = None
    sub_industry: Optional[str] = None
    taxonomy_score: Optional[float] = None
    niche_keywords: list = []
    employee_range: Optional[str] = None
    founded_year: Optional[int] = None
    hq_city: Optional[str] = None
    hq_country: Optional[str] = None
    website: Optional[str] = None
    is_b2b: Optional[bool] = None
    data_quality_score: int = 0
    is_active: bool = True
    indexed_in_es: bool = False
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class SearchFilters(BaseModel):
    hq_country: Optional[str] = None
    macro_industry: Optional[str] = None
    sub_industry: Optional[str] = None
    employee_range: Optional[str] = None
    is_b2b: Optional[bool] = None
    founded_year_min: Optional[int] = None
    founded_year_max: Optional[int] = None
    min_quality: Optional[int] = None


class SearchResponse(BaseModel):
    query: str
    total_hits: int
    hits: list[CompanyResponse]
    page: int
    page_size: int
    duration_ms: int
    filters_applied: dict


class FacetItem(BaseModel):
    value: str
    count: int


class FacetsResponse(BaseModel):
    macro_industries: list[FacetItem]
    hq_countries: list[FacetItem]
    employee_ranges: list[FacetItem]
    sub_industries: list[FacetItem]
