"""
TDD tests for the eval harness (eval/run_eval.py).

These tests verify the eval harness logic in isolation using mocked HTTP
responses, so they run without a live server.
"""

from unittest.mock import MagicMock, patch

import pytest

from eval.run_eval import (
    EVAL_CASES,
    EvalCase,
    EvalResult,
    score_result,
    compute_report,
)


# ---------------------------------------------------------------------------
# EvalCase / EvalResult shape
# ---------------------------------------------------------------------------


class TestEvalCaseShape:
    def test_eval_case_has_required_fields(self) -> None:
        case = EvalCase(
            query="How do I rotate a deploy key?",
            expected_agent="knowledge",
        )
        assert case.query
        assert case.expected_agent in {"knowledge", "account", "smalltalk"}

    def test_eval_cases_list_is_non_empty(self) -> None:
        assert len(EVAL_CASES) >= 6, "Need at least 6 eval cases for a meaningful report"

    def test_eval_cases_cover_all_agents(self) -> None:
        agents = {c.expected_agent for c in EVAL_CASES}
        assert "knowledge" in agents
        assert "account" in agents


# ---------------------------------------------------------------------------
# score_result
# ---------------------------------------------------------------------------


class TestScoreResult:
    def test_correct_routing_is_pass(self) -> None:
        result = score_result(
            case=EvalCase(query="q", expected_agent="knowledge"),
            actual_agent="knowledge",
            reply="here is info",
        )
        assert result.passed is True

    def test_wrong_routing_is_fail(self) -> None:
        result = score_result(
            case=EvalCase(query="q", expected_agent="account"),
            actual_agent="knowledge",
            reply="here is info",
        )
        assert result.passed is False

    def test_result_stores_actual_and_expected(self) -> None:
        result = score_result(
            case=EvalCase(query="what plan am I on?", expected_agent="account"),
            actual_agent="account",
            reply="You are on the pro plan.",
        )
        assert result.expected_agent == "account"
        assert result.actual_agent == "account"
        assert result.query == "what plan am I on?"

    def test_empty_reply_does_not_crash(self) -> None:
        result = score_result(
            case=EvalCase(query="q", expected_agent="knowledge"),
            actual_agent="smalltalk",
            reply="",
        )
        assert result.passed is False


# ---------------------------------------------------------------------------
# compute_report
# ---------------------------------------------------------------------------


class TestComputeReport:
    def _make_results(self, passed_flags: list[bool]) -> list[EvalResult]:
        return [
            EvalResult(
                query=f"query_{i}",
                expected_agent="knowledge",
                actual_agent="knowledge" if p else "account",
                reply="r",
                passed=p,
            )
            for i, p in enumerate(passed_flags)
        ]

    def test_perfect_accuracy(self) -> None:
        results = self._make_results([True, True, True, True])
        report = compute_report(results)
        assert report["accuracy"] == 1.0
        assert report["passed"] == 4
        assert report["total"] == 4

    def test_partial_accuracy(self) -> None:
        results = self._make_results([True, True, False, False])
        report = compute_report(results)
        assert report["accuracy"] == 0.5
        assert report["passed"] == 2
        assert report["failed"] == 2

    def test_zero_accuracy(self) -> None:
        results = self._make_results([False, False])
        report = compute_report(results)
        assert report["accuracy"] == 0.0

    def test_report_has_all_keys(self) -> None:
        results = self._make_results([True])
        report = compute_report(results)
        for key in ("accuracy", "passed", "failed", "total"):
            assert key in report
