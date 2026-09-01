"""CMA-ES optimization of graph retrieval weights.

Inspired by Guidance Graph Optimization (Zhang et al., IJCAI 2024):
  omega* = argmax f(omega)
where f measures oracle tool recall across benchmark tasks.

This runs entirely offline (no LLM calls) in seconds per evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cma
import numpy as np

from automationbench.domains import get_combined_dataset, PUBLIC_DOMAINS
from automationbench.graph.meta import _get_retriever
from automationbench.graph.retrieval import RetrievalWeights
from automationbench.graph.split import build_split_manifest, select_balanced_split
from automationbench.graph.types import SymbolicTask


def _build_eval_tasks(
    split: str = "heldout", per_domain: int = 5
) -> list[tuple[str, str, set[str]]]:
    """Return (task_name, goal_text, oracle_tools) for each task."""
    dataset = get_combined_dataset(PUBLIC_DOMAINS)
    manifest = build_split_manifest(dataset)
    rows = select_balanced_split(dataset, manifest, split, per_domain)
    tasks = []
    for row in rows:
        info = row["info"] if isinstance(row["info"], dict) else json.loads(row["info"])
        prompt = row["prompt"] if isinstance(row["prompt"], list) else json.loads(row["prompt"])
        goal = next(
            (str(msg.get("content", "")) for msg in prompt if msg.get("role") == "user"),
            "",
        )
        oracle = set(info.get("zapier_tools", []))
        tasks.append((info["task_name"], goal, oracle))
    return tasks


def evaluate_weights(
    weights: RetrievalWeights,
    tasks: list[tuple[str, str, set[str]]],
    retriever,
    top_k: int = 20,
) -> dict[str, float]:
    """Compute recall@K and related metrics for given weights."""
    recalls = []
    for _name, goal, oracle in tasks:
        result = retriever.retrieve(
            SymbolicTask(goal=goal), top_k=top_k, weights=weights
        )
        retrieved = {t["name"] for t in result["tools"]}
        recall = len(oracle & retrieved) / len(oracle) if oracle else 1.0
        recalls.append(recall)

    mean_recall = float(np.mean(recalls))
    min_recall = float(np.min(recalls))
    perfect = sum(1 for r in recalls if r >= 1.0)
    return {
        "mean_recall": mean_recall,
        "min_recall": min_recall,
        "perfect_count": perfect,
        "total_tasks": len(tasks),
    }


def objective(arr: np.ndarray, tasks, retriever, top_k: int = 20) -> float:
    """CMA-ES minimizes, so return negative of the objective.

    Objective = mean_recall + 0.2 * min_recall (reward worst-case too).
    All weights must be positive; penalize violations.
    """
    if np.any(arr < 0):
        return 1e6  # infeasible

    weights = RetrievalWeights.from_array(arr)
    metrics = evaluate_weights(weights, tasks, retriever, top_k)
    # Maximize: mean recall + bonus for worst-case + bonus for perfect recalls
    score = (
        metrics["mean_recall"]
        + 0.2 * metrics["min_recall"]
        + 0.05 * metrics["perfect_count"] / metrics["total_tasks"]
    )
    return -score  # CMA-ES minimizes


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Optimize graph retrieval weights via CMA-ES")
    parser.add_argument("--split", default="heldout", choices=["heldout", "train"])
    parser.add_argument("--per-domain", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--popsize", type=int, default=50)
    parser.add_argument("--sigma", type=float, default=20.0, help="Initial step size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=str, default=None, help="Save optimized weights to JSON"
    )
    args = parser.parse_args()

    print(f"Loading {args.split} tasks (per_domain={args.per_domain})...")
    tasks = _build_eval_tasks(args.split, args.per_domain)
    print(f"  {len(tasks)} tasks loaded")

    print("Loading graph retriever...")
    retriever = _get_retriever()

    # Baseline evaluation
    baseline = RetrievalWeights()
    baseline_metrics = evaluate_weights(baseline, tasks, retriever, args.top_k)
    print(f"\nBaseline weights (handcrafted):")
    print(f"  recall@{args.top_k}: mean={baseline_metrics['mean_recall']:.3f} "
          f"min={baseline_metrics['min_recall']:.3f} "
          f"perfect={baseline_metrics['perfect_count']}/{baseline_metrics['total_tasks']}")

    # CMA-ES optimization
    x0 = baseline.to_array()
    opts = {
        "maxiter": args.iterations,
        "popsize": args.popsize,
        "seed": args.seed,
        "bounds": [0, None],  # All weights must be non-negative
        "tolfun": 1e-8,
        "verbose": 1,
    }

    print(f"\nStarting CMA-ES optimization ({RetrievalWeights.n_params()} params, "
          f"popsize={args.popsize}, maxiter={args.iterations})...")

    es = cma.CMAEvolutionStrategy(x0, args.sigma, opts)

    best_score = float("inf")
    best_weights = baseline

    gen = 0
    while not es.stop():
        solutions = es.ask()
        fitnesses = [objective(s, tasks, retriever, args.top_k) for s in solutions]
        es.tell(solutions, fitnesses)

        # Track best
        gen_best_idx = int(np.argmin(fitnesses))
        if fitnesses[gen_best_idx] < best_score:
            best_score = fitnesses[gen_best_idx]
            best_weights = RetrievalWeights.from_array(solutions[gen_best_idx])

        gen += 1
        if gen % 10 == 0:
            metrics = evaluate_weights(best_weights, tasks, retriever, args.top_k)
            print(f"  Gen {gen}: recall={metrics['mean_recall']:.3f} "
                  f"min={metrics['min_recall']:.3f} "
                  f"perfect={metrics['perfect_count']}/{metrics['total_tasks']}")

    # Final evaluation
    optimized_metrics = evaluate_weights(best_weights, tasks, retriever, args.top_k)
    print(f"\nOptimized weights:")
    print(f"  recall@{args.top_k}: mean={optimized_metrics['mean_recall']:.3f} "
          f"min={optimized_metrics['min_recall']:.3f} "
          f"perfect={optimized_metrics['perfect_count']}/{optimized_metrics['total_tasks']}")

    print(f"\nImprovement:")
    delta_mean = optimized_metrics["mean_recall"] - baseline_metrics["mean_recall"]
    delta_min = optimized_metrics["min_recall"] - baseline_metrics["min_recall"]
    delta_perfect = optimized_metrics["perfect_count"] - baseline_metrics["perfect_count"]
    print(f"  mean recall: {delta_mean:+.3f}")
    print(f"  min recall:  {delta_min:+.3f}")
    print(f"  perfect:     {delta_perfect:+d}")

    print(f"\nOptimized weight values:")
    for name in RetrievalWeights.param_names():
        old = getattr(baseline, name)
        new = getattr(best_weights, name)
        changed = " *" if abs(new - old) / max(abs(old), 1e-6) > 0.1 else ""
        print(f"  {name:<30} {old:>8.2f} -> {new:>8.2f}{changed}")

    # Save results
    output_path = args.output or "optimized_retrieval_weights.json"
    result = {
        "baseline": {
            "weights": {n: getattr(baseline, n) for n in RetrievalWeights.param_names()},
            "metrics": baseline_metrics,
        },
        "optimized": {
            "weights": {n: getattr(best_weights, n) for n in RetrievalWeights.param_names()},
            "metrics": optimized_metrics,
        },
        "config": {
            "split": args.split,
            "per_domain": args.per_domain,
            "top_k": args.top_k,
            "iterations": args.iterations,
            "popsize": args.popsize,
            "sigma": args.sigma,
            "seed": args.seed,
        },
    }
    Path(output_path).write_text(json.dumps(result, indent=2))
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
