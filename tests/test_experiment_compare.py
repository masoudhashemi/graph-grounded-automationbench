"""Tests for paired experiment comparison."""

import pytest

from automationbench.experiments.compare import compare_runs


def _run(tasks):
    return {"tasks": tasks}


def test_compare_runs_reports_paired_outcomes_and_efficiency():
    baseline = _run(
        [
            {
                "name": "sales.a",
                "passed": True,
                "score": 1.0,
                "input_tokens": 100,
                "output_tokens": 10,
                "num_tool_calls": 3,
                "num_model_calls": 4,
                "model_time_s": 2,
            },
            {
                "name": "hr.b",
                "passed": False,
                "score": 0.5,
                "input_tokens": 200,
                "output_tokens": 20,
                "num_tool_calls": 4,
                "num_model_calls": 5,
                "model_time_s": 3,
            },
        ]
    )
    treatment = _run(
        [
            {
                "name": "sales.a",
                "passed": True,
                "score": 1.0,
                "input_tokens": 80,
                "output_tokens": 8,
                "num_tool_calls": 2,
                "num_model_calls": 3,
                "model_time_s": 1,
            },
            {
                "name": "hr.b",
                "passed": True,
                "score": 1.0,
                "input_tokens": 120,
                "output_tokens": 12,
                "num_tool_calls": 3,
                "num_model_calls": 4,
                "model_time_s": 2,
            },
        ]
    )
    result = compare_runs(baseline, treatment)
    assert result["difference"]["pass_rate"] == 0.5
    assert result["difference"]["input_tokens"] == -100
    assert result["paired_outcomes"]["treatment_only_passes"] == ["hr.b"]


def test_compare_runs_rejects_unpaired_tasks():
    with pytest.raises(ValueError, match="different tasks"):
        compare_runs(
            _run([{"name": "sales.a"}]),
            _run([{"name": "sales.b"}]),
        )


def test_compare_runs_can_filter_domains_before_pairing():
    baseline = _run(
        [
            {"name": "sales.a", "passed": False, "score": 0},
            {"name": "hr.b", "passed": False, "score": 0},
        ]
    )
    treatment = _run([{"name": "hr.b", "passed": True, "score": 1}])
    result = compare_runs(baseline, treatment, domains={"hr"})
    assert result["task_count"] == 1
    assert result["difference"]["pass_rate"] == 1
