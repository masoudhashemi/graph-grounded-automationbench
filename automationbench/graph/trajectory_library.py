# Copyright 2026 Zapier, Inc.
# SPDX-License-Identifier: MIT

"""Trajectory library: index successful runs and retrieve guidance for new tasks.

The library loads exported run results (JSON), extracts passing trajectories,
and provides a nearest-neighbor lookup by oracle tool-set Jaccard similarity.
For each match it returns the model's reasoning (plan) and a condensed action
summary that captures the business logic of a similar solved task.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Default: the baseline 300-task run
_DEFAULT_LIBRARY_PATH = Path(
    "visualizer/runs/local/gemma-4-31B-it-20260820-124012-574.json"
)


@dataclass
class TrajectoryEntry:
    """A single successful trajectory from a prior run."""

    task_name: str
    domain: str
    oracle_tools: set[str]
    reasoning: str  # model's first-turn reasoning/plan
    search_queries: list[str]  # api_search queries used
    services_read: list[str]  # services read from (GET)
    services_written: list[str]  # services written to (POST/PUT/PATCH)
    num_calls: int


@dataclass
class TrajectoryLibrary:
    """Index of successful trajectories for nearest-neighbor guidance."""

    entries: list[TrajectoryEntry] = field(default_factory=list)
    _exclude_tasks: set[str] = field(default_factory=set)

    @classmethod
    def from_run_file(
        cls,
        path: str | Path,
        exclude_tasks: set[str] | None = None,
        oracle_lookup: dict[str, set[str]] | None = None,
    ) -> "TrajectoryLibrary":
        """Load passing trajectories from an exported run JSON.

        Args:
            path: Path to the exported run JSON file.
            exclude_tasks: Task names to exclude (e.g. heldout tasks).
            oracle_lookup: Mapping task_name -> oracle tool set. If None,
                we can't compute Jaccard similarity properly.
        """
        exclude = exclude_tasks or set()
        path = Path(path)
        if not path.exists():
            logger.warning("Trajectory library file not found: %s", path)
            return cls(_exclude_tasks=exclude)

        data = json.loads(path.read_text())
        entries = []

        for task in data.get("tasks", []):
            if task.get("score", 0) < 1.0:
                continue
            name = task["name"]
            if name in exclude:
                continue

            # Get oracle tools from lookup or fall back to empty
            oracle = oracle_lookup.get(name, set()) if oracle_lookup else set()

            # Extract reasoning from first assistant message
            reasoning = ""
            for msg in task.get("messages", []):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    reasoning = msg.get("reasoning_content", "") or ""
                    break

            # Extract search queries and service usage from tool calls
            searches, reads, writes = [], [], []
            for msg in task.get("messages", []):
                if not isinstance(msg, dict):
                    continue
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, str):
                        tc = json.loads(tc)
                    fn_name = tc.get("name", "")
                    args_raw = tc.get("arguments", "{}")
                    if isinstance(args_raw, str):
                        try:
                            args = json.loads(args_raw)
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                    else:
                        args = args_raw or {}

                    if fn_name == "api_search":
                        q = args.get("query", "")
                        if q and q not in searches:
                            searches.append(q)
                    elif fn_name == "api_fetch":
                        url = str(args.get("url", ""))
                        method = str(args.get("method", "GET"))
                        svc = _url_to_service(url)
                        if method == "GET":
                            if svc not in reads:
                                reads.append(svc)
                        else:
                            tag = f"{method} {svc}"
                            if tag not in writes:
                                writes.append(tag)

            entries.append(
                TrajectoryEntry(
                    task_name=name,
                    domain=name.split(".")[0],
                    oracle_tools=oracle,
                    reasoning=reasoning,
                    search_queries=searches,
                    services_read=reads,
                    services_written=writes,
                    num_calls=task.get("num_tool_calls", 0),
                )
            )

        lib = cls(entries=entries, _exclude_tasks=exclude)
        logger.info(
            "Loaded trajectory library: %d passing tasks from %s", len(entries), path
        )
        return lib

    def find_similar(
        self, oracle_tools: set[str], top_k: int = 1
    ) -> list[tuple[TrajectoryEntry, float]]:
        """Find the most similar trajectories by oracle tool Jaccard similarity."""
        scored = []
        for entry in self.entries:
            if not entry.oracle_tools:
                continue
            intersection = len(oracle_tools & entry.oracle_tools)
            union = len(oracle_tools | entry.oracle_tools)
            sim = intersection / union if union else 0.0
            scored.append((entry, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def build_guidance(self, oracle_tools: set[str]) -> str:
        """Build a guidance string from the most similar trajectory.

        Returns a concise prompt injection with:
        1. The model's reasoning/plan from a similar passing task
        2. The search queries and services that worked
        """
        matches = self.find_similar(oracle_tools, top_k=1)
        if not matches or matches[0][1] < 0.2:
            return ""

        entry, sim = matches[0]

        lines = [
            f"\n\nEXECUTION GUIDANCE (from a similar successful task, similarity={sim:.0%}):"
        ]

        # The reasoning captures the business logic plan
        if entry.reasoning:
            # Truncate very long reasoning
            reasoning = entry.reasoning
            if len(reasoning) > 800:
                reasoning = reasoning[:800] + "..."
            lines.append(f"Approach that worked:\n{reasoning}")

        # Search queries that were successful
        if entry.search_queries:
            queries = entry.search_queries[:6]
            lines.append(f"Useful search queries: {', '.join(repr(q) for q in queries)}")

        # Service usage pattern
        if entry.services_read:
            lines.append(f"Read from: {', '.join(entry.services_read)}")
        if entry.services_written:
            lines.append(f"Wrote to: {', '.join(entry.services_written)}")

        lines.append(
            "Adapt this approach to the current task. "
            "The exact tools and data will differ."
        )
        return "\n".join(lines)


def _url_to_service(url: str) -> str:
    """Extract service name from an API URL."""
    if "slack" in url:
        return "Slack"
    if "salesforce" in url:
        return "Salesforce"
    if "sheets.googleapis" in url:
        return "Sheets"
    if "gmail.googleapis" in url:
        return "Gmail"
    if "drive.googleapis" in url:
        return "Drive"
    if "hubapi" in url:
        return "HubSpot"
    if "mailchimp" in url:
        return "Mailchimp"
    if "twitter" in url or "x.com" in url:
        return "Twitter"
    if "calendar.googleapis" in url:
        return "Calendar"
    if "notion" in url:
        return "Notion"
    if "freshdesk" in url:
        return "Freshdesk"
    if "gorgias" in url:
        return "Gorgias"
    if "reamaze" in url:
        return "Reamaze"
    if "zendesk" in url:
        return "Zendesk"
    if "xero" in url:
        return "Xero"
    if "quickbooks" in url or "intuit" in url:
        return "QuickBooks"
    if "docusign" in url:
        return "DocuSign"
    if "linkedin" in url:
        return "LinkedIn"
    if "facebook" in url or "graph.facebook" in url:
        return "Facebook"
    if "instagram" in url:
        return "Instagram"
    if "buffer" in url:
        return "Buffer"
    if "hiver" in url:
        return "Hiver"
    # Fallback: domain
    try:
        return url.split("//")[-1].split("/")[0].split(".")[0]
    except Exception:
        return "unknown"


# Module-level singleton
_library: TrajectoryLibrary | None = None


def get_trajectory_library(
    exclude_tasks: set[str] | None = None,
    oracle_lookup: dict[str, set[str]] | None = None,
    library_path: str | Path | None = None,
) -> TrajectoryLibrary:
    """Get or create the singleton trajectory library."""
    global _library
    if _library is None:
        path = Path(library_path) if library_path else _DEFAULT_LIBRARY_PATH
        _library = TrajectoryLibrary.from_run_file(
            path, exclude_tasks=exclude_tasks, oracle_lookup=oracle_lookup
        )
    return _library
