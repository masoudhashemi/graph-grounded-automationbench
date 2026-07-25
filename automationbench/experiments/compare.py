"""Compare two AutomationBench result files over the same tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def compare_runs(
    baseline: dict[str, Any],
    treatment: dict[str, Any],
    *,
    domains: set[str] | None = None,
) -> dict[str, Any]:
    baseline_tasks = {task["name"]: task for task in baseline["tasks"]}
    treatment_tasks = {task["name"]: task for task in treatment["tasks"]}
    if domains:
        baseline_tasks = {
            name: task
            for name, task in baseline_tasks.items()
            if name.split(".", 1)[0] in domains
        }
        treatment_tasks = {
            name: task
            for name, task in treatment_tasks.items()
            if name.split(".", 1)[0] in domains
        }
    if baseline_tasks.keys() != treatment_tasks.keys():
        missing_treatment = sorted(baseline_tasks.keys() - treatment_tasks.keys())
        missing_baseline = sorted(treatment_tasks.keys() - baseline_tasks.keys())
        raise ValueError(
            "Runs contain different tasks. "
            f"Missing from treatment={missing_treatment}; "
            f"missing from baseline={missing_baseline}"
        )

    names = sorted(baseline_tasks)
    pairs = [(baseline_tasks[name], treatment_tasks[name]) for name in names]
    baseline_only = [b["name"] for b, t in pairs if b["passed"] and not t["passed"]]
    treatment_only = [b["name"] for b, t in pairs if not b["passed"] and t["passed"]]

    def aggregate(tasks: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pass_rate": mean(float(task["passed"]) for task in tasks),
            "mean_score": mean(float(task["score"]) for task in tasks),
            "total_input_tokens": sum(int(task.get("input_tokens", 0)) for task in tasks),
            "median_input_tokens": median(int(task.get("input_tokens", 0)) for task in tasks),
            "total_output_tokens": sum(int(task.get("output_tokens", 0)) for task in tasks),
            "total_tool_calls": sum(int(task.get("num_tool_calls", 0)) for task in tasks),
            "total_model_calls": sum(int(task.get("num_model_calls", 0)) for task in tasks),
            "total_model_time_s": round(
                sum(float(task.get("model_time_s", 0)) for task in tasks),
                3,
            ),
        }

    baseline_aggregate = aggregate([pair[0] for pair in pairs])
    treatment_aggregate = aggregate([pair[1] for pair in pairs])
    baseline_input = baseline_aggregate["total_input_tokens"]
    treatment_input = treatment_aggregate["total_input_tokens"]

    return {
        "task_count": len(names),
        "baseline": baseline_aggregate,
        "treatment": treatment_aggregate,
        "difference": {
            "pass_rate": treatment_aggregate["pass_rate"]
            - baseline_aggregate["pass_rate"],
            "mean_score": treatment_aggregate["mean_score"]
            - baseline_aggregate["mean_score"],
            "input_tokens": treatment_input - baseline_input,
            "input_token_percent": (
                (treatment_input - baseline_input) / baseline_input * 100
                if baseline_input
                else None
            ),
            "tool_calls": treatment_aggregate["total_tool_calls"]
            - baseline_aggregate["total_tool_calls"],
            "model_calls": treatment_aggregate["total_model_calls"]
            - baseline_aggregate["total_model_calls"],
        },
        "paired_outcomes": {
            "baseline_only_passes": baseline_only,
            "treatment_only_passes": treatment_only,
            "both_pass": sum(b["passed"] and t["passed"] for b, t in pairs),
            "both_fail": sum(not b["passed"] and not t["passed"] for b, t in pairs),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("treatment", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--domains", help="Optional comma-separated domain filter")
    args = parser.parse_args()

    domains = (
        {domain.strip() for domain in args.domains.split(",") if domain.strip()}
        if args.domains
        else None
    )
    result = compare_runs(
        _load(args.baseline),
        _load(args.treatment),
        domains=domains,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
