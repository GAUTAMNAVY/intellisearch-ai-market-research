from pydantic import BaseModel
from typing import Optional


class OverviewStats(BaseModel):
    total_companies: int
    total_industries: int
    total_countries: int
    avg_quality_score: float
    b2b_percentage: float
    companies_with_website: int
    indexed_in_es: int


class IndustryCount(BaseModel):
    industry: str
    count: int
    percentage: float


class CountryCount(BaseModel):
    country: str
    country_code: Optional[str] = None
    count: int


class EmployeeRangeCount(BaseModel):
    range: str
    count: int


class QualityBucket(BaseModel):
    bucket: str
    min_score: int
    max_score: int
    count: int


class RecentSearch(BaseModel):
    query: str
    result_count: int
    response_time_ms: Optional[int] = None
    created_at: str


class PipelinePhase(BaseModel):
    phase: int
    name: str
    status: str
    count: int
    description: str


class AnalyticsDashboard(BaseModel):
    overview: OverviewStats
    by_macro_industry: list[IndustryCount]
    by_sub_industry: list[IndustryCount]
    by_country: list[CountryCount]
    by_employee_range: list[EmployeeRangeCount]
    quality_distribution: list[QualityBucket]
    recent_searches: list[RecentSearch]
    pipeline_phases: list[PipelinePhase]
