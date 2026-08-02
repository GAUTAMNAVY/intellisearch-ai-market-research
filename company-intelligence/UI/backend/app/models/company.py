"""Maps to the existing `companies_final` table created by the pipeline schema."""
from datetime import datetime
from sqlalchemy import String, Boolean, DateTime, Integer, Float, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base


class Company(Base):
    __tablename__ = "companies_final"
    # Tell SQLAlchemy not to try to recreate this table
    __table_args__ = {"extend_existing": True}

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True)
    name: Mapped[str] = mapped_column(String(500), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    macro_industry: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    sub_industry: Mapped[str | None] = mapped_column(String(300), nullable=True, index=True)
    taxonomy_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # JSONB column — SQLAlchemy deserializes to Python list automatically
    niche_keywords: Mapped[list | None] = mapped_column(JSONB, nullable=True, default=list)
    employee_range: Mapped[str | None] = mapped_column(String(50), nullable=True, index=True)
    founded_year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    hq_city: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    hq_country: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    website: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    is_b2b: Mapped[bool | None] = mapped_column(Boolean, nullable=True, index=True)
    data_quality_score: Mapped[int] = mapped_column(Integer, default=0, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    indexed_in_es: Mapped[bool] = mapped_column(Boolean, default=False)
    # Entity-resolution: NULL = canonical row; otherwise points to the canonical id.
    duplicate_of: Mapped[str | None] = mapped_column(UUID(as_uuid=False), nullable=True, index=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # embedding_vector intentionally omitted — not needed for search UI
