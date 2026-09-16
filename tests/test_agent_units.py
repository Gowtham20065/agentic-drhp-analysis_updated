from __future__ import annotations

import pytest
from src.agent import _safe_arithmetic, calculate_financial_metrics
from src.schemas import FinancialMetric, DRHPAnalysis
from src.config import PROJECT_ROOT, CHROMA_DIR, PARSED_DIR


def test_safe_arithmetic_basic():
    assert _safe_arithmetic("1 + 1") == 2.0
    assert _safe_arithmetic("10 - 4") == 6.0
    assert _safe_arithmetic("3 * 5") == 15.0
    assert _safe_arithmetic("20 / 4") == 5.0
    assert _safe_arithmetic("2 ** 3") == 8.0
    assert _safe_arithmetic("-5 + 10") == 5.0


def test_safe_arithmetic_financial_growth():
    # ((12450 - 10200) / 10200) * 100 = 22.0588235...%
    result = _safe_arithmetic("((12450 - 10200) / 10200) * 100")
    assert round(result, 4) == 22.0588


def test_safe_arithmetic_security_rejections():
    # Block arbitrary code execution, function calls, imports, variables
    with pytest.raises((ValueError, SyntaxError)):
        _safe_arithmetic("__import__('os').system('dir')")

    with pytest.raises((ValueError, SyntaxError)):
        _safe_arithmetic("eval('2+2')")

    with pytest.raises((ValueError, SyntaxError)):
        _safe_arithmetic("x + 5")

    with pytest.raises((ValueError, SyntaxError)):
        _safe_arithmetic("open('test.txt', 'w')")


def test_calculate_financial_metrics_tool():
    res = calculate_financial_metrics.invoke({"expression": "((12450 - 10200) / 10200) * 100"})
    assert "Result: 22.058824" in res

    # Division by zero
    err_zero = calculate_financial_metrics.invoke({"expression": "10 / 0"})
    assert "Calculation error" in err_zero

    # Invalid expression
    err_syntax = calculate_financial_metrics.invoke({"expression": "bad_var * 2"})
    assert "Calculation error" in err_syntax


def test_financial_metric_schema():
    metric = FinancialMetric(
        metric_name="Revenue from operations",
        value=12450.5,
        unit="INR million",
        financial_year="FY 2024",
        source_page=142,
        calculation=None,
    )
    assert metric.value == 12450.5
    assert metric.source_page == 142

    analysis = DRHPAnalysis(
        company_name="Sample IPO Ltd",
        metrics=[metric],
        summary="Company demonstrated 22% growth in revenue.",
        risks=["High debt leverage", "Customer concentration"],
        source_pages=[142, 145],
    )
    assert len(analysis.metrics) == 1
    assert "Sample IPO" in analysis.company_name


def test_config_paths():
    assert PROJECT_ROOT.exists()
    assert CHROMA_DIR.name == "chroma"
    assert PARSED_DIR.name == "parsed"


if __name__ == "__main__":
    pytest.main([__file__])
