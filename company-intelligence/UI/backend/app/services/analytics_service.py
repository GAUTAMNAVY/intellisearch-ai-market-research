from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from app.models.company import Company
from app.models.search_log import SearchLog
from app.schemas.analytics import (
    AnalyticsDashboard, OverviewStats, IndustryCount, CountryCount,
    EmployeeRangeCount, QualityBucket, RecentSearch, PipelinePhase,
)


EMPLOYEE_ORDER = ["1-10", "10-50", "50-200", "200-500", "500-1000", "1000+"]


def get_dashboard(db: Session) -> AnalyticsDashboard:
    total = db.query(func.count(Company.id)).filter(Company.is_active == True).scalar() or 0

    industries_count = db.query(func.count(func.distinct(Company.macro_industry))).filter(
        Company.is_active == True, Company.macro_industry != None
    ).scalar() or 0

    countries_count = db.query(func.count(func.distinct(Company.hq_country))).filter(
        Company.is_active == True, Company.hq_country != None
    ).scalar() or 0

    avg_quality = db.query(func.avg(Company.data_quality_score)).filter(
        Company.is_active == True
    ).scalar() or 0.0

    b2b_count = db.query(func.count(Company.id)).filter(
        Company.is_active == True, Company.is_b2b == True
    ).scalar() or 0
    b2b_pct = round((b2b_count / total * 100) if total > 0 else 0, 1)

    with_website = db.query(func.count(Company.id)).filter(
        Company.is_active == True, Company.website != None
    ).scalar() or 0

    indexed_in_es = db.query(func.count(Company.id)).filter(
        Company.is_active == True, Company.indexed_in_es == True
    ).scalar() or 0

    overview = OverviewStats(
        total_companies=total,
        total_industries=industries_count,
        total_countries=countries_count,
        avg_quality_score=round(float(avg_quality), 1),
        b2b_percentage=b2b_pct,
        companies_with_website=with_website,
        indexed_in_es=indexed_in_es,
    )

    macro_rows = (
        db.query(Company.macro_industry, func.count(Company.id).label("cnt"))
        .filter(Company.is_active == True, Company.macro_industry != None)
        .group_by(Company.macro_industry)
        .order_by(desc("cnt"))
        .all()
    )
    by_macro = [
        IndustryCount(
            industry=r[0],
            count=r[1],
            percentage=round(r[1] / total * 100, 1) if total > 0 else 0,
        )
        for r in macro_rows
    ]

    sub_rows = (
        db.query(Company.sub_industry, func.count(Company.id).label("cnt"))
        .filter(Company.is_active == True, Company.sub_industry != None)
        .group_by(Company.sub_industry)
        .order_by(desc("cnt"))
        .limit(15)
        .all()
    )
    by_sub = [
        IndustryCount(
            industry=r[0],
            count=r[1],
            percentage=round(r[1] / total * 100, 1) if total > 0 else 0,
        )
        for r in sub_rows
    ]

    country_rows = (
        db.query(Company.hq_country, func.count(Company.id).label("cnt"))
        .filter(Company.is_active == True, Company.hq_country != None)
        .group_by(Company.hq_country)
        .order_by(desc("cnt"))
        .limit(15)
        .all()
    )
    by_country = [CountryCount(country=r[0], count=r[1]) for r in country_rows]

    emp_rows = (
        db.query(Company.employee_range, func.count(Company.id).label("cnt"))
        .filter(Company.is_active == True, Company.employee_range != None)
        .group_by(Company.employee_range)
        .all()
    )
    emp_map = {r[0]: r[1] for r in emp_rows}
    by_employee = [
        EmployeeRangeCount(range=r, count=emp_map.get(r, 0))
        for r in EMPLOYEE_ORDER
        if emp_map.get(r, 0) > 0
    ]

    quality_buckets = [
        ("Poor (0-50)", 0, 50),
        ("Fair (51-70)", 51, 70),
        ("Good (71-85)", 71, 85),
        ("Excellent (86-100)", 86, 100),
    ]
    quality_dist = []
    for label, lo, hi in quality_buckets:
        cnt = db.query(func.count(Company.id)).filter(
            Company.is_active == True,
            Company.data_quality_score >= lo,
            Company.data_quality_score <= hi,
        ).scalar() or 0
        quality_dist.append(QualityBucket(bucket=label, min_score=lo, max_score=hi, count=cnt))

    recent_logs = (
        db.query(SearchLog)
        .filter(SearchLog.query != "")
        .order_by(desc(SearchLog.created_at))
        .limit(10)
        .all()
    )
    recent_searches = [
        RecentSearch(
            query=log.query,
            result_count=log.result_count or 0,
            response_time_ms=log.response_time_ms,
            created_at=log.created_at.isoformat() if log.created_at else "",
        )
        for log in recent_logs
    ]

    pipeline_phases = [
        PipelinePhase(phase=1, name="Data Pipeline", status="complete", count=total, description="Companies ingested from pipeline"),
        PipelinePhase(phase=2, name="Taxonomy Classification", status="complete", count=total, description=f"{total} companies classified"),
        PipelinePhase(phase=3, name="Quality Scoring", status="complete", count=total, description=f"Avg quality: {round(float(avg_quality), 1)}"),
        PipelinePhase(phase=4, name="Elasticsearch Indexing", status="active", count=indexed_in_es, description=f"{indexed_in_es} companies indexed"),
        PipelinePhase(phase=5, name="B2B Classification", status="complete", count=b2b_count, description=f"{b2b_count} B2B companies identified"),
        PipelinePhase(phase=6, name="Search API", status="active", count=total, description="Full-text search active"),
    ]

    return AnalyticsDashboard(
        overview=overview,
        by_macro_industry=by_macro,
        by_sub_industry=by_sub,
        by_country=by_country,
        by_employee_range=by_employee,
        quality_distribution=quality_dist,
        recent_searches=recent_searches,
        pipeline_phases=pipeline_phases,
    )
