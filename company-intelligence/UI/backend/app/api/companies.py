from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from app.database import get_db
from app.schemas.company import CompanyResponse, SearchResponse, FacetsResponse, SearchFilters
from app.services import company_service
from app.core.dependencies import get_optional_user
from app.models.user import User

router = APIRouter(prefix="/companies", tags=["companies"])


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(default="", description="Search query"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=12, ge=1, le=50),
    sort_by: str = Query(default="relevance"),
    hq_country: Optional[str] = Query(default=None),
    macro_industry: Optional[str] = Query(default=None),
    sub_industry: Optional[str] = Query(default=None),
    employee_range: Optional[str] = Query(default=None),
    is_b2b: Optional[bool] = Query(default=None),
    founded_year_min: Optional[int] = Query(default=None),
    founded_year_max: Optional[int] = Query(default=None),
    min_quality: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    filters = SearchFilters(
        hq_country=hq_country,
        macro_industry=macro_industry,
        sub_industry=sub_industry,
        employee_range=employee_range,
        is_b2b=is_b2b,
        founded_year_min=founded_year_min,
        founded_year_max=founded_year_max,
        min_quality=min_quality,
    )
    return company_service.search_companies(db, q, filters, page, page_size, sort_by)


@router.get("/facets", response_model=FacetsResponse)
def facets(q: str = Query(default=""), db: Session = Depends(get_db)):
    return company_service.get_facets(db, q)


@router.get("/{company_id}", response_model=CompanyResponse)
def get_company(company_id: str, db: Session = Depends(get_db)):
    company = company_service.get_company_by_id(db, company_id)
    if not company:
        raise HTTPException(status_code=404, detail="Company not found")
    return company


@router.get("/{company_id}/similar", response_model=list[CompanyResponse])
def similar_companies(company_id: str, limit: int = Query(default=4, ge=1, le=10), db: Session = Depends(get_db)):
    return company_service.get_similar_companies(db, company_id, limit)
