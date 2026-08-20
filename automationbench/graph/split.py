"""Deterministic task splits used to prevent evaluation leakage."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from datasets import Dataset


DEFAULT_SEED = "graph-grounded-v1"


def load_task_info(row: dict[str, Any]) -> dict[str, Any]:
    """Decode the task info column normalized by HuggingFace Dataset."""
    info = row["info"]
    return json.loads(info) if isinstance(info, str) else info


def dataset_task_name(row: dict[str, Any]) -> str:
    """Return the task name from a dataset row.

    Verifiers 0.2.0 reserves the top-level `task` column for JSON payloads, so
    the identifier lives in `info['task_name']`.
    """
    name = load_task_info(row).get("task_name")
    if not name:
        raise KeyError("Dataset row is missing info['task_name']")
    return str(name)


def _stable_key(row: dict[str, Any], seed: str) -> str:
    value = f"{seed}:{row.get('example_id')}:{row.get('task')}"
    return hashlib.sha256(value.encode()).hexdigest()


def build_split_manifest(
    dataset: Dataset,
    *,
    train_per_domain: int = 50,
    seed: str = DEFAULT_SEED,
) -> dict[str, Any]:
    """Split every domain deterministically into graph-training and held-out tasks."""
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for row in dataset:
        task = dataset_task_name(row)
        domain = task.split(".", 1)[0]
        by_domain.setdefault(domain, []).append(
            {
                "example_id": row.get("example_id"),
                "task": task,
            }
        )

    train: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []
    for domain, rows in sorted(by_domain.items()):
        ordered = sorted(rows, key=lambda row: _stable_key(row, seed))
        if len(ordered) < train_per_domain * 2:
            raise ValueError(
                f"Domain {domain!r} has {len(ordered)} tasks; need at least {train_per_domain * 2}"
            )
        train.extend(ordered[:train_per_domain])
        heldout.extend(ordered[train_per_domain:])

    return {
        "version": 1,
        "seed": seed,
        "train_per_domain": train_per_domain,
        "train": train,
        "heldout": heldout,
    }


def select_split(dataset: Dataset, manifest: dict[str, Any], name: str) -> Dataset:
    """Return rows listed in a split manifest without exposing task metadata."""
    if name not in {"train", "heldout"}:
        raise ValueError("Split name must be 'train' or 'heldout'")
    names = {entry["task"] for entry in manifest[name]}
    indices = [index for index, row in enumerate(dataset) if dataset_task_name(row) in names]
    return dataset.select(indices)


def select_balanced_split(
    dataset: Dataset,
    manifest: dict[str, Any],
    name: str,
    per_domain: int,
) -> Dataset:
    """Select the first N stable-hash tasks from every domain in a split."""
    if per_domain < 1:
        raise ValueError("per_domain must be at least 1")
    if name not in {"train", "heldout"}:
        raise ValueError("Split name must be 'train' or 'heldout'")

    selected_names: list[str] = []
    counts: dict[str, int] = {}
    for entry in manifest[name]:
        task = str(entry["task"])
        domain = task.split(".", 1)[0]
        if counts.get(domain, 0) >= per_domain:
            continue
        selected_names.append(task)
        counts[domain] = counts.get(domain, 0) + 1

    index_by_name = {dataset_task_name(row): index for index, row in enumerate(dataset)}
    missing = [name for name in selected_names if name not in index_by_name]
    if missing:
        raise ValueError(f"Split tasks missing from dataset: {missing}")
    return dataset.select([index_by_name[name] for name in selected_names])
