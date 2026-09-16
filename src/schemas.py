from __future__ import annotations

from pydantic import BaseModel, Field


class FinancialMetric(BaseModel):
    """One financial figure with its period and primary-document provenance."""

    metric_name: str = Field(description="E.g. Revenue from operations or EBITDA margin")
    value: float = Field(description="Numeric amount or calculated percentage")
    unit: str = Field(default="INR million", description="Currency/scale or percentage")
    financial_year: str = Field(description="Reported period, e.g. FY 2024")
    source_page: int | None = Field(default=None, ge=1)
    calculation: str | None = Field(default=None, description="Formula if derived")


class DRHPAnalysis(BaseModel):
    """Validated output shape used when a caller requests structured extraction."""

    company_name: str | None = None
    metrics: list[FinancialMetric] = Field(default_factory=list)
    summary: str
    risks: list[str] = Field(default_factory=list)
    source_pages: list[int] = Field(default_factory=list)
