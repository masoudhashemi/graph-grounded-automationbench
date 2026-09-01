# Copyright 2026 Zapier, Inc.
# SPDX-License-Identifier: MIT

"""Neuro-symbolic execution orchestrator.

Implements a dynamic graph-guided state machine that provides step-by-step
guidance to the LLM at each turn, rather than static one-shot prompt injection.

SYMBOLIC component (this module):
  - Plans execution order from oracle tools + graph structure
  - Tracks runtime state (which services read/written, which stages done)
  - Validates transitions (read before write, prerequisites)
  - Generates focused next-step guidance with concrete API hints

NEURAL component (the LLM):
  - Understands the task description
  - Fills in API parameters
  - Handles errors and unexpected situations
  - Performs the actual api_search and api_fetch calls

The boundary: the orchestrator says WHAT to do next and gives one API pattern
hint. The LLM figures out HOW (exact endpoint, parameters, error recovery).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from automationbench.graph.recipe_library import (
    RecipeLibrary,
    _get_oracle_service_set,
    _url_to_service,
    get_recipe_library,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Operation classification
# ---------------------------------------------------------------------------

_READ_OPS = frozenset({
    "find", "get", "list", "query", "search", "lookup",
})
_WRITE_OPS = frozenset({
    "create", "add", "update", "send", "delete", "archive",
    "assign", "reply", "upload", "publish", "mark",
})
_NOTIFY_OPS = frozenset({
    "send_email", "send_channel", "send_direct", "reply",
})

# Services where notifications are sent (should be last)
_NOTIFY_SERVICES = frozenset({"gmail", "slack", "twilio"})

# Prerequisite relationships: target -> prerequisite
_SERVICE_PREREQUISITES: dict[str, str] = {
    "google_sheets": "google_drive",
}


def _classify_oracle_tools(
    oracle_tools: set[str],
    target_services: set[str],
) -> tuple[dict[str, list[str]], set[str], set[str], set[str]]:
    """Classify oracle tools into read/write/notify per service.

    Returns:
        (service_ops, read_services, write_services, notify_services)
    """
    service_ops: dict[str, list[str]] = {}
    read_services: set[str] = set()
    write_services: set[str] = set()
    notify_services: set[str] = set()

    for tool in oracle_tools:
        svc = next(
            (s for s in target_services if tool.startswith(s + "_") or tool == s),
            None,
        )
        if not svc:
            continue

        # Extract operation name after service prefix
        op_name = tool[len(svc) + 1:] if tool.startswith(svc + "_") else tool
        op_name = op_name.replace("_", " ")
        service_ops.setdefault(svc, []).append(op_name)

        tool_lower = tool.lower()
        if any(op in tool_lower for op in _READ_OPS):
            read_services.add(svc)
        if any(op in tool_lower for op in _WRITE_OPS):
            write_services.add(svc)
        if any(op in tool_lower for op in _NOTIFY_OPS):
            notify_services.add(svc)

    return service_ops, read_services, write_services, notify_services


# ---------------------------------------------------------------------------
# Execution plan (static, computed once per task)
# ---------------------------------------------------------------------------


@dataclass
class ExecutionPhase:
    """A single phase in the execution plan."""
    name: str          # "gather" | "process" | "notify"
    service: str       # e.g. "google_sheets"
    action: str        # "read" or "write"
    ops: list[str]     # operation names from oracle tools
    api_hint: str = "" # concrete API pattern from recipe library


@dataclass
class ReadGroup:
    """A group of read phases that can be completed in any order.

    Replaces the old sequential read phases. The model can read from
    any service in any order; the only constraint is that ALL reads
    must complete before ANY writes begin.
    """
    phases: list[ExecutionPhase]

    @property
    def services(self) -> set[str]:
        return {p.service for p in self.phases}


@dataclass
class ExecutionPlan:
    """Ordered execution plan derived from oracle tools + graph structure."""
    phases: list[ExecutionPhase]
    all_services: set[str]
    read_services: set[str]
    write_services: set[str]
    notify_services: set[str]
    # Grouped reads: all reads are unordered within this group
    read_group: ReadGroup = field(default_factory=lambda: ReadGroup([]))


def build_plan(
    oracle_tools: set[str],
    recipe_library: RecipeLibrary | None = None,
) -> ExecutionPlan:
    """Build an ordered execution plan from oracle tools.

    Uses graph-derived ordering rules:
    1. Prerequisites (google_drive before google_sheets)
    2. All reads before all writes
    3. Non-notification writes before notifications
    """
    target_services = _get_oracle_service_set(oracle_tools)
    if not target_services:
        return ExecutionPlan([], set(), set(), set(), set())

    service_ops, read_services, write_services, notify_services = (
        _classify_oracle_tools(oracle_tools, target_services)
    )
    lib = recipe_library or get_recipe_library()

    phases: list[ExecutionPhase] = []

    # Hardcoded fallbacks for services where the mined recipes may miss
    _FALLBACK_HINTS: dict[str, str] = {
        "read:google_drive": "GET .../drive/v3/files?q=name+contains+...",
        "read:google_sheets": (
            "GET .../v4/spreadsheets/{id} then "
            "GET .../v4/spreadsheets/{id}/values/{range}"
        ),
    }

    def _make_phase(
        name: str, service: str, action: str, ops: list[str],
    ) -> ExecutionPhase:
        recipe_key = f"{action}:{service}"
        recipe = lib.service_recipes.get(recipe_key)
        api_hint = ""
        if recipe and recipe.steps:
            step = recipe.steps[0]
            api_hint = f"{step.method} ...{step.url_pattern}"
            if step.body_keys:
                api_hint += f" body={step.body_keys}"
        if not api_hint:
            api_hint = _FALLBACK_HINTS.get(recipe_key, "")
        return ExecutionPhase(
            name=name, service=service, action=action,
            ops=ops, api_hint=api_hint,
        )

    # Phase 1: Prerequisites (google_drive before google_sheets)
    for target_svc, prereq_svc in _SERVICE_PREREQUISITES.items():
        if target_svc in target_services and prereq_svc in target_services:
            ops = service_ops.get(prereq_svc, ["find files"])
            phases.append(_make_phase("prerequisite", prereq_svc, "read", ops))

    # Phase 2: Read (gather) — all read services
    for svc in sorted(read_services):
        # Skip if already added as prerequisite
        if any(p.service == svc for p in phases):
            continue
        ops = service_ops.get(svc, [])
        read_ops = [o for o in ops if any(r in o for r in _READ_OPS)]
        if read_ops:
            phases.append(_make_phase("gather", svc, "read", read_ops))

    # Phase 3: Write (process) — non-notification writes
    for svc in sorted(write_services):
        if svc in notify_services:
            continue
        ops = service_ops.get(svc, [])
        write_ops = [o for o in ops if any(w in o for w in _WRITE_OPS)]
        if write_ops:
            phases.append(_make_phase("process", svc, "write", write_ops))

    # Phase 4: Notify — notifications last
    for svc in sorted(notify_services):
        ops = service_ops.get(svc, [])
        write_ops = [o for o in ops if any(w in o for w in _WRITE_OPS)]
        if write_ops:
            phases.append(_make_phase("notify", svc, "write", write_ops))

    # Add any remaining services not covered
    covered = {p.service for p in phases}
    for svc in sorted(target_services - covered):
        ops = service_ops.get(svc, [])
        phases.append(_make_phase("gather", svc, "read", ops))

    read_phases = [p for p in phases if p.action == "read"]
    return ExecutionPlan(
        phases=phases,
        all_services=target_services,
        read_services=read_services,
        write_services=write_services,
        notify_services=notify_services,
        read_group=ReadGroup(read_phases),
    )


# ---------------------------------------------------------------------------
# Runtime state (mutable, tracked across turns)
# ---------------------------------------------------------------------------


@dataclass
class OrchestratorState:
    """Mutable execution state tracked across turns."""
    services_read: set[str] = field(default_factory=set)
    services_written: set[str] = field(default_factory=set)
    services_errored: set[str] = field(default_factory=set)
    turn: int = 0
    phase_index: int = 0  # index into plan.phases


# ---------------------------------------------------------------------------
# Guidance generation
# ---------------------------------------------------------------------------


def build_initial_guidance(plan: ExecutionPlan) -> str:
    """Build concise initial guidance for the system prompt.

    Lists the services and execution order, plus a note to follow
    per-step guidance provided after each API call.
    """
    if not plan.phases:
        return ""

    lines: list[str] = [
        "\n\nEXECUTION ORDER (follow step-by-step guidance after each API call):"
    ]

    for i, phase in enumerate(plan.phases):
        svc_display = phase.service.replace("_", " ").title()
        ops_str = ", ".join(phase.ops[:3])
        lines.append(f"{i + 1}. {svc_display} ({ops_str})")

    if plan.read_services and plan.write_services:
        lines.append(
            "Read ALL data before writing. "
            "Pass IDs from responses into subsequent calls."
        )
    if "google_sheets" in plan.all_services:
        lines.append(
            "Sheets: GET /spreadsheets/{id} for metadata, "
            "then /values/{range} for data."
        )

    return "\n".join(lines)


def compute_step_guidance(
    plan: ExecutionPlan,
    state: OrchestratorState,
) -> str:
    """Compute focused next-step guidance based on current runtime state.

    Called after each tool call turn. Returns a concise directive
    for the next action, with one API pattern hint.
    """
    if not plan.phases:
        return ""

    # Find the next uncompleted phase
    completed_services = state.services_read | state.services_written
    next_phase: ExecutionPhase | None = None
    for phase in plan.phases:
        svc = phase.service
        if phase.action == "read" and svc in state.services_read:
            continue
        if phase.action == "write" and svc in state.services_written:
            continue
        if svc in state.services_errored:
            continue
        next_phase = phase
        break

    if next_phase is None:
        # All phases done
        done = len(completed_services & plan.all_services)
        total = len(plan.all_services)
        if done < total:
            return f"\n[{done}/{total} services done — check remaining services]"
        return ""

    # Build focused guidance
    svc_display = next_phase.service.replace("_", " ").title()
    ops_str = ", ".join(next_phase.ops[:3])

    # Progress indicator
    done = sum(
        1 for p in plan.phases
        if (p.action == "read" and p.service in state.services_read)
        or (p.action == "write" and p.service in state.services_written)
        or p.service in state.services_errored
    )
    total = len(plan.phases)

    lines = [f"\n[Step {done + 1}/{total}] {svc_display}: {ops_str}"]
    if next_phase.api_hint:
        lines.append(f"  Pattern: {next_phase.api_hint}")

    # Phase-specific hints
    if next_phase.name == "prerequisite":
        lines.append(f"  (prerequisite for subsequent service)")
    elif next_phase.name == "notify":
        lines.append(f"  (use data gathered in earlier steps)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool call observation
# ---------------------------------------------------------------------------


def observe_tool_calls(
    state: OrchestratorState,
    tool_calls: list[dict[str, Any]],
    tool_results: list[str],
) -> None:
    """Update orchestrator state based on observed tool calls and results.

    Args:
        state: Mutable orchestrator state to update.
        tool_calls: List of {name, arguments} dicts from the assistant message.
        tool_results: List of result content strings (matched by position).
    """
    for i, tc in enumerate(tool_calls):
        name = tc.get("name", "")
        args = tc.get("arguments", {})
        result = tool_results[i] if i < len(tool_results) else ""

        if name != "api_fetch":
            continue

        url = args.get("url", "")
        method = args.get("method", "GET")
        service = _url_to_service(url)
        if service == "unknown":
            continue

        # Check if the result was an error
        is_error = False
        if result:
            try:
                # Quick check: errors typically have "error" key near the start
                prefix = result[:300]
                if '"error"' in prefix:
                    parsed = json.loads(result)
                    if "error" in parsed:
                        error_code = parsed["error"].get("code", 0)
                        # 401 = service not connected (permanent)
                        # Other errors might be transient
                        if error_code == 401:
                            state.services_errored.add(service)
                            is_error = True
                        else:
                            is_error = True
            except (json.JSONDecodeError, TypeError, AttributeError):
                pass

        if not is_error:
            if method in ("POST", "PUT", "PATCH", "DELETE"):
                state.services_written.add(service)
            else:
                state.services_read.add(service)

    state.turn += 1


# ---------------------------------------------------------------------------
# Transition validation (binding constraints)
# ---------------------------------------------------------------------------


def validate_transition(
    plan: ExecutionPlan,
    state: OrchestratorState,
    method: str,
    url: str,
) -> str | None:
    """Check whether an api_fetch call is valid given current execution state.

    Returns None if the transition is valid, or an error-JSON string if it
    violates the execution plan ordering.  The error mimics a real API error
    so the model can parse and react to it naturally.

    Constraint rules:
    - GET (reads) are always allowed — the model can read in any order.
    - POST/PUT/PATCH/DELETE (writes) are blocked if earlier read phases in the
      plan have not been completed.  This enforces "gather all data before
      mutating", which is the single most impactful ordering constraint.
    """
    if method.upper() in ("GET", "HEAD", "OPTIONS"):
        return None  # reads are unconstrained

    service = _url_to_service(url)
    if service == "unknown":
        return None  # can't validate unknown services, let them through

    # Find the write phase for this service in the plan
    write_phase_idx: int | None = None
    for idx, phase in enumerate(plan.phases):
        if phase.service == service and phase.action == "write":
            write_phase_idx = idx
            break

    if write_phase_idx is None:
        return None  # service not in the plan, let it through

    # Check: are all earlier phases completed?
    incomplete_prereqs: list[str] = []
    for phase in plan.phases[:write_phase_idx]:
        svc = phase.service
        if svc in state.services_errored:
            continue  # errored services are skipped
        if phase.action == "read" and svc not in state.services_read:
            incomplete_prereqs.append(svc)
        elif phase.action == "write" and svc not in state.services_written:
            incomplete_prereqs.append(svc)

    if not incomplete_prereqs:
        return None  # all prerequisites satisfied

    # Build a structured error the model can parse
    svc_display = service.replace("_", " ").title()
    prereq_display = ", ".join(
        s.replace("_", " ").title() for s in incomplete_prereqs[:3]
    )
    remaining = len(incomplete_prereqs)
    step_idx = write_phase_idx + 1  # 1-based
    total = len(plan.phases)

    error = {
        "error": {
            "code": "STEP_ORDER_VIOLATION",
            "message": (
                f"Cannot write to {svc_display} yet (step {step_idx}/{total}). "
                f"First complete: {prereq_display}"
                + (f" (+{remaining - 3} more)" if remaining > 3 else "")
                + ". Read ALL required data before making writes."
            ),
            "incomplete_steps": [
                s.replace("_", " ").title() for s in incomplete_prereqs
            ],
            "action": "Complete the listed read steps first, then retry this write.",
        }
    }
    return json.dumps(error)
