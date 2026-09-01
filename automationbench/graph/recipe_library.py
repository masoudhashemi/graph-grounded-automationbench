# Copyright 2026 Zapier, Inc.
# SPDX-License-Identifier: MIT

"""Recipe library: mine executable multi-step recipes from passing trajectories.

Unlike the trajectory library (which copies raw reasoning text), this module
extracts **structured API call recipes** — ordered sequences of search queries
and fetch calls with generalized URL patterns, parameter keys, and data-flow
dependencies between steps.

Recipes are indexed by the services they touch. At guidance time, the library
composes the right sub-recipes for a new task and presents them as a concrete
step-by-step plan the model can follow.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_LIBRARY_PATH = Path(
    "visualizer/runs/local/qwen-27b-api-baseline.json"
)

# ---------------------------------------------------------------------------
# URL → service mapping
# ---------------------------------------------------------------------------

_SERVICE_PATTERNS: list[tuple[str, str]] = [
    (r"slack\.com", "slack"),
    (r"salesforce\.com", "salesforce"),
    (r"sheets\.googleapis", "google_sheets"),
    (r"gmail\.googleapis", "gmail"),
    (r"drive\.googleapis|googleapis\.com/drive", "google_drive"),
    (r"hubapi\.com", "hubspot"),
    (r"mailchimp", "mailchimp"),
    (r"calendar\.googleapis", "google_calendar"),
    (r"notion\.com", "notion"),
    (r"freshdesk", "freshdesk"),
    (r"zendesk", "zendesk"),
    (r"jira", "jira"),
    (r"docusign", "docusign"),
    (r"zoho", "zoho_desk"),
    (r"intercom", "intercom"),
    (r"reamaze", "reamaze"),
    (r"gorgias", "gorgias"),
    (r"xero", "xero"),
    (r"quickbooks|intuit", "quickbooks"),
    (r"wave", "wave"),
    (r"buffer", "buffer"),
    (r"hiver", "hiver"),
    (r"zoom\.us", "zoom"),
    (r"facebook|graph\.facebook", "facebook"),
    (r"instagram", "instagram"),
    (r"twitter|x\.com", "twitter"),
    (r"linkedin", "linkedin"),
]


def _url_to_service(url: str) -> str:
    for pattern, svc in _SERVICE_PATTERNS:
        if re.search(pattern, url):
            return svc
    return "unknown"


def _generalize_url(url: str) -> str:
    """Turn a concrete URL into a pattern with placeholders."""
    # Strip scheme + host
    path = re.sub(r"https?://[^/]+", "", url)
    # Strip query params
    path = path.split("?")[0]
    # Replace various ID formats with {id}
    path = re.sub(r"/[a-f0-9-]{20,}", "/{id}", path)
    path = re.sub(r"/msg_[A-Za-z0-9_]+", "/{msg_id}", path)
    path = re.sub(r"/ss_[A-Za-z0-9_]+", "/{spreadsheet_id}", path)
    path = re.sub(r"/opp_[A-Za-z0-9_]+", "/{record_id}", path)
    path = re.sub(r"/[A-Z]\d+:[A-Z]+\d+", "/{range}", path)
    # Service-specific ID patterns (zendesk org_xxx, ticket_xxx, etc.)
    path = re.sub(r"/[a-z]+_\d{2,}", "/{id}", path)
    # Numeric IDs (e.g. /1234567890)
    path = re.sub(r"/\d{4,}", "/{id}", path)
    # Generic long alphanumeric IDs
    path = re.sub(r"/[A-Za-z0-9_-]{15,}", "/{id}", path)
    # Email addresses in paths
    path = re.sub(r"/[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "/{email}", path)
    return path


def _extract_body_keys(body: Any) -> list[str]:
    """Extract top-level keys from a request body."""
    if not body or body == "null":
        return []
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except (json.JSONDecodeError, TypeError):
            return []
    if isinstance(body, dict):
        return list(body.keys())
    return []


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class RecipeStep:
    """A single step in a recipe."""

    step_type: str  # "search" or "fetch"
    # For search steps
    query: str = ""
    # For fetch steps
    service: str = ""
    method: str = ""
    url_pattern: str = ""
    body_keys: list[str] = field(default_factory=list)
    # Human-readable description (auto-generated)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.step_type}
        if self.step_type == "search":
            d["query"] = self.query
        else:
            d["service"] = self.service
            d["method"] = self.method
            d["url_pattern"] = self.url_pattern
            if self.body_keys:
                d["body_keys"] = self.body_keys
        if self.description:
            d["description"] = self.description
        return d


@dataclass
class ServiceRecipe:
    """A reusable recipe for interacting with a service (or service pair).

    Built by aggregating the most common step patterns from passing trajectories.
    """

    name: str  # e.g. "read_google_sheets", "send_gmail", "update_salesforce"
    services: tuple[str, ...]  # Services involved
    steps: list[RecipeStep]
    support: int = 0  # How many passing tasks used this pattern
    search_queries: list[str] = field(default_factory=list)  # Common search queries

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "services": list(self.services),
            "steps": [s.to_dict() for s in self.steps],
            "support": self.support,
            "search_queries": self.search_queries,
        }


@dataclass
class TaskRecipe:
    """A complete recipe for a task, composed from service sub-recipes."""

    task_name: str
    services: set[str]
    steps: list[RecipeStep]
    oracle_tools: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "services": sorted(self.services),
            "steps": [s.to_dict() for s in self.steps],
        }


# ---------------------------------------------------------------------------
# Recipe extraction from trajectories
# ---------------------------------------------------------------------------


def _extract_task_steps(task: dict[str, Any]) -> list[RecipeStep]:
    """Extract ordered API call steps from a task's message trace."""
    steps: list[RecipeStep] = []
    for msg in task.get("messages", []):
        if not isinstance(msg, dict):
            continue
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, str):
                tc = json.loads(tc)
            fn = tc.get("name", "")
            args_raw = tc.get("arguments", "{}")
            if isinstance(args_raw, str):
                try:
                    args = json.loads(args_raw)
                except (json.JSONDecodeError, TypeError):
                    args = {}
            else:
                args = args_raw or {}

            if fn == "api_search":
                query = args.get("query", "")
                if query:
                    steps.append(RecipeStep(step_type="search", query=query))
            elif fn == "api_fetch":
                url = args.get("url", "")
                method = args.get("method", "GET")
                service = _url_to_service(url)
                url_pattern = _generalize_url(url)
                body_keys = _extract_body_keys(args.get("body"))
                steps.append(
                    RecipeStep(
                        step_type="fetch",
                        service=service,
                        method=method,
                        url_pattern=url_pattern,
                        body_keys=body_keys,
                    )
                )
    return steps


def _extract_service_phases(steps: list[RecipeStep]) -> dict[str, list[RecipeStep]]:
    """Group fetch steps by service, preserving order within each service."""
    phases: dict[str, list[RecipeStep]] = defaultdict(list)
    for step in steps:
        if step.step_type == "fetch":
            phases[step.service].append(step)
    return dict(phases)


def _deduplicate_steps(steps: list[RecipeStep]) -> list[RecipeStep]:
    """Remove repeated identical fetch calls (e.g. listing messages multiple times)."""
    seen: set[tuple[str, str, str]] = set()
    deduped: list[RecipeStep] = []
    for step in steps:
        if step.step_type == "search":
            deduped.append(step)
            continue
        key = (step.method, step.url_pattern, step.service)
        if key not in seen:
            seen.add(key)
            deduped.append(step)
    return deduped


# ---------------------------------------------------------------------------
# Service-level recipe mining
# ---------------------------------------------------------------------------


def _describe_fetch_step(step: RecipeStep) -> str:
    """Generate a human-readable description for a fetch step."""
    svc = step.service.replace("_", " ").title()
    method = step.method
    path = step.url_pattern

    # Common patterns
    if step.service == "google_sheets":
        if "/values" in path:
            if method == "PUT":
                return f"Update cell values in {svc}"
            return f"Read row/cell values from {svc}"
        if "batchGet" in path:
            return f"Batch-read values from multiple ranges in {svc}"
        if method == "GET" and re.match(r"/v4/spreadsheets/\{", path):
            return f"Get spreadsheet metadata (sheet names, IDs) from {svc}"
        return f"{method} {svc} {path}"

    if step.service == "google_drive":
        if "/files" in path:
            return "Find spreadsheet file ID in Google Drive"
        return f"{method} Google Drive {path}"

    if step.service == "gmail":
        if "/messages/" in path and "{" in path:
            return "Read a specific email message"
        if "/messages" in path and method == "GET":
            return "List email messages from inbox"
        if "/send" in path or (method == "POST" and "/messages" in path):
            return "Send an email via Gmail"
        if "/drafts" in path and method == "POST":
            return "Create a draft email in Gmail"
        return f"{method} Gmail {path}"

    if step.service == "slack":
        if "chat.postMessage" in path or (method == "POST" and "message" in path.lower()):
            return "Send a message to a Slack channel"
        if "conversations.list" in path or "channels" in path:
            return "List Slack channels"
        return f"{method} Slack {path}"

    if step.service == "salesforce":
        if "/query" in path or "/search" in path:
            return "Query/search Salesforce records (SOQL)"
        if method in ("PATCH", "PUT") and "{" in path:
            return f"Update a Salesforce record"
        if method == "POST":
            return f"Create a Salesforce record"
        if method == "GET" and "{" in path:
            return f"Get a specific Salesforce record"
        return f"{method} Salesforce {path}"

    # Generic
    body_info = f" with {step.body_keys}" if step.body_keys else ""
    return f"{method} {svc}{body_info}"


def mine_service_recipes(
    tasks: list[dict[str, Any]],
) -> dict[str, ServiceRecipe]:
    """Mine common service-level recipes from passing tasks.

    Splits each service's interactions into READ recipes (GET only) and
    WRITE recipes (POST/PUT/PATCH) so the guidance can select the right
    sub-recipe based on whether the task needs to read vs write.
    """
    _WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

    # Collect per-service step patterns, split by read vs write
    read_patterns: dict[str, list[list[RecipeStep]]] = defaultdict(list)
    write_patterns: dict[str, list[list[RecipeStep]]] = defaultdict(list)
    read_search_queries: dict[str, list[str]] = defaultdict(list)
    write_search_queries: dict[str, list[str]] = defaultdict(list)

    for task in tasks:
        steps = _extract_task_steps(task)
        phases = _extract_service_phases(steps)

        # Collect search queries associated with each service
        for i, step in enumerate(steps):
            if step.step_type == "search":
                for j in range(i + 1, min(i + 5, len(steps))):
                    if steps[j].step_type == "fetch":
                        svc = steps[j].service
                        if steps[j].method in _WRITE_METHODS:
                            write_search_queries[svc].append(step.query)
                        else:
                            read_search_queries[svc].append(step.query)
                        break

        for service, service_steps in phases.items():
            # Split into read (GET) and write (POST/PUT/PATCH) steps
            read_steps = _deduplicate_steps(
                [s for s in service_steps if s.method not in _WRITE_METHODS]
            )
            write_steps = _deduplicate_steps(
                [s for s in service_steps if s.method in _WRITE_METHODS]
            )
            if read_steps:
                read_patterns[service].append(read_steps)
            if write_steps:
                write_patterns[service].append(write_steps)

    recipes: dict[str, ServiceRecipe] = {}

    def _mine_best_pattern(
        service: str,
        all_patterns: list[list[RecipeStep]],
        search_queries: dict[str, list[str]],
        recipe_key: str,
        recipe_name: str,
    ) -> ServiceRecipe | None:
        if service == "unknown" or not all_patterns:
            return None

        pattern_counter: Counter[tuple[tuple[str, str], ...]] = Counter()
        pattern_steps_map: dict[tuple[tuple[str, str], ...], list[RecipeStep]] = {}

        for pattern_steps in all_patterns:
            key = tuple((s.method, s.url_pattern) for s in pattern_steps[:6])
            pattern_counter[key] += 1
            if key not in pattern_steps_map:
                pattern_steps_map[key] = pattern_steps[:6]

        if not pattern_counter:
            return None
        best_key, support = pattern_counter.most_common(1)[0]
        best_steps = pattern_steps_map[best_key]

        for step in best_steps:
            step.description = _describe_fetch_step(step)

        query_counter = Counter(search_queries.get(service, []))
        common_queries = [q for q, _ in query_counter.most_common(3)]

        return ServiceRecipe(
            name=recipe_name,
            services=(service,),
            steps=best_steps,
            support=support,
            search_queries=common_queries,
        )

    # Mine read recipes
    for service, patterns in read_patterns.items():
        recipe = _mine_best_pattern(
            service, patterns, read_search_queries,
            f"read:{service}", f"read_{service}",
        )
        if recipe:
            recipes[f"read:{service}"] = recipe

    # Mine write recipes
    for service, patterns in write_patterns.items():
        recipe = _mine_best_pattern(
            service, patterns, write_search_queries,
            f"write:{service}", f"write_{service}",
        )
        if recipe:
            recipes[f"write:{service}"] = recipe

    return recipes


# ---------------------------------------------------------------------------
# Full task recipe composition
# ---------------------------------------------------------------------------


def _get_oracle_service_set(
    oracle_tools: set[str],
) -> set[str]:
    """Map oracle tool names to service names."""
    services: set[str] = set()
    for tool in oracle_tools:
        # Tool names are like google_sheets_find_worksheet, gmail_send_email
        for svc_pattern in [
            "google_sheets",
            "google_drive",
            "gmail",
            "salesforce",
            "slack",
            "hubspot",
            "mailchimp",
            "freshdesk",
            "zendesk",
            "jira",
            "docusign",
            "zoho_desk",
            "intercom",
            "reamaze",
            "gorgias",
            "xero",
            "quickbooks",
            "wave",
            "buffer",
            "hiver",
            "zoom",
            "notion",
            "facebook",
            "instagram",
            "twitter",
            "linkedin",
            "twilio",
        ]:
            if tool.startswith(svc_pattern + "_") or tool == svc_pattern:
                services.add(svc_pattern)
                break
    return services


# ---------------------------------------------------------------------------
# Recipe Library (singleton)
# ---------------------------------------------------------------------------


@dataclass
class RecipeLibrary:
    """Index of service-level recipes for composing task guidance."""

    service_recipes: dict[str, ServiceRecipe] = field(default_factory=dict)
    task_recipes: dict[str, TaskRecipe] = field(default_factory=dict)

    @classmethod
    def from_run_file(cls, path: str | Path) -> "RecipeLibrary":
        """Build the recipe library from a run results JSON file."""
        path = Path(path)
        if not path.exists():
            logger.warning("Recipe library file not found: %s", path)
            return cls()

        data = json.loads(path.read_text())
        passing = [t for t in data.get("tasks", []) if t.get("score", 0) >= 1.0]
        logger.info("Mining recipes from %d passing tasks in %s", len(passing), path)

        # Mine service-level recipes
        service_recipes = mine_service_recipes(passing)
        logger.info("Mined %d service recipes", len(service_recipes))

        # Extract per-task recipes (for nearest-neighbor matching)
        task_recipes: dict[str, TaskRecipe] = {}
        for task in passing:
            name = task["name"]
            steps = _extract_task_steps(task)
            deduped = _deduplicate_steps(steps)
            services = {s.service for s in deduped if s.step_type == "fetch"}
            services.discard("unknown")
            task_recipes[name] = TaskRecipe(
                task_name=name,
                services=services,
                steps=deduped,
            )

        return cls(service_recipes=service_recipes, task_recipes=task_recipes)

    def build_guidance(
        self,
        oracle_tools: set[str],
        task_description: str = "",
    ) -> str:
        """Build step-by-step guidance for a task based on its oracle tools.

        Composes service-level read/write recipes into a concrete execution
        plan, ordered: discover APIs → read data → write/update → notify.

        Key design choices (learned from v1 regressions):
        - No suggested search queries (the model must search task-specifically)
        - Framed as "reference patterns" not commands (model should adapt)
        - Google Drive recipe always injected when Sheets are involved
        """
        target_services = _get_oracle_service_set(oracle_tools)
        if not target_services:
            return ""

        # Classify each oracle tool as read or write
        read_services: set[str] = set()
        write_services: set[str] = set()
        notify_services: set[str] = set()

        _READ_OPS = {"find", "get", "list", "query", "search", "lookup"}
        _WRITE_OPS = {
            "create", "add", "update", "send", "delete", "archive",
            "assign", "reply", "upload", "publish", "mark",
        }
        _NOTIFY_OPS = {"send_email", "send_channel", "send_direct", "reply"}

        for tool in oracle_tools:
            tool_lower = tool.lower()
            svc = next(
                (s for s in target_services if tool.startswith(s)),
                None,
            )
            if not svc:
                continue

            if any(op in tool_lower for op in _READ_OPS):
                read_services.add(svc)
            if any(op in tool_lower for op in _WRITE_OPS):
                write_services.add(svc)
            if any(op in tool_lower for op in _NOTIFY_OPS):
                notify_services.add(svc)

        # Build ordered list of (service, "read"/"write") actions
        actions: list[tuple[str, str]] = []

        # google_drive read always first (prerequisite for sheets)
        if "google_drive" in target_services:
            actions.append(("google_drive", "read"))

        # Read actions first (data gathering)
        for svc in sorted(read_services):
            if svc == "google_drive":
                continue  # already added
            actions.append((svc, "read"))

        # Write actions (mutations)
        for svc in sorted(write_services):
            if svc not in notify_services:
                actions.append((svc, "write"))

        # Notify actions last (send email, post to slack)
        for svc in sorted(notify_services):
            actions.append((svc, "write"))

        # Any services not covered yet
        for svc in sorted(target_services):
            if not any(s == svc for s, _ in actions):
                actions.append((svc, "read"))

        # Build the guidance text — framed as reference, not commands
        lines: list[str] = [
            "\n\nAPI REFERENCE PATTERNS (from similar successful tasks — "
            "adapt to the specific requirements of this task):"
        ]
        step_num = 0

        # Phase 1: Search instruction (task-specific, no pre-canned queries)
        step_num += 1
        lines.append(
            f"{step_num}. Use api_search with queries specific to THIS task "
            f"to discover relevant API endpoints"
        )

        # Phase 2: Service-specific steps
        for svc, action in actions:
            recipe_key = f"{action}:{svc}"
            recipe = self.service_recipes.get(recipe_key)
            svc_display = svc.replace("_", " ").title()

            if not recipe:
                # Fallback: built-in recipes for critical services
                if svc == "google_drive":
                    step_num += 1
                    lines.append(
                        f"{step_num}. Find file via Google Drive: "
                        "api_fetch(GET .../drive/v3/files?q=name+contains+...)"
                    )
                    continue
                step_num += 1
                if action == "read":
                    lines.append(f"{step_num}. {svc_display}: Read/query data")
                else:
                    lines.append(f"{step_num}. {svc_display}: Create/update records")
                continue

            fetch_steps = [s for s in recipe.steps if s.step_type == "fetch"]
            if not fetch_steps:
                continue

            for sub_step in fetch_steps:
                step_num += 1
                desc = sub_step.description or f"{sub_step.method} {svc_display}"
                method_url = f"api_fetch({sub_step.method} ...{sub_step.url_pattern})"
                if sub_step.body_keys:
                    body_hint = f" — body keys: {sub_step.body_keys}"
                else:
                    body_hint = ""
                lines.append(f"{step_num}. {desc}: {method_url}{body_hint}")

        # Phase 3: Workflow reminders
        if read_services and write_services:
            lines.append(
                "IMPORTANT: Read ALL required data before making any writes. "
                "Use IDs from read responses as parameters in write calls."
            )
        if "google_sheets" in target_services and "google_drive" in target_services:
            lines.append(
                "NOTE: To read a Google Sheet, first find its file ID via Google Drive, "
                "then GET /spreadsheets/{id} for sheet names, "
                "then GET /spreadsheets/{id}/values/{sheet}!A1:Z100 for data."
            )

        guidance = "\n".join(lines)
        if len(guidance) > 1500:
            guidance = guidance[:1500] + "\n..."
        return guidance

    def build_guidance_compact(
        self,
        oracle_tools: set[str],
        task_description: str = "",
    ) -> str:
        """Build compact guidance: service operations + key API patterns only.

        More concise than build_guidance — focuses on WHAT to do (service
        operations) with only the most critical HOW details (Google Sheets
        multi-step pattern). Less likely to mislead on unusual tasks.
        """
        target_services = _get_oracle_service_set(oracle_tools)
        if not target_services:
            return ""

        # Map oracle tools to human-readable operations per service
        _READ_OPS = {"find", "get", "list", "query", "search", "lookup"}
        _WRITE_OPS = {
            "create", "add", "update", "send", "delete", "archive",
            "assign", "reply", "upload", "publish", "mark",
        }

        svc_operations: dict[str, list[str]] = defaultdict(list)
        for tool in oracle_tools:
            svc = next(
                (s for s in target_services if tool.startswith(s)), None,
            )
            if not svc:
                continue
            # Extract the operation name after the service prefix
            op_name = tool[len(svc) + 1:] if tool.startswith(svc + "_") else tool
            op_name = op_name.replace("_", " ")
            svc_operations[svc].append(op_name)

        # Build ordered output: read services first, then write
        read_svcs: list[str] = []
        write_svcs: list[str] = []
        for svc, ops in svc_operations.items():
            has_read = any(
                any(ro in op for ro in _READ_OPS)
                for op in ops
            )
            has_write = any(
                any(wo in op for wo in _WRITE_OPS)
                for op in ops
            )
            if has_read:
                read_svcs.append(svc)
            if has_write:
                write_svcs.append(svc)

        lines: list[str] = [
            "\n\nTASK PLAN (adapt to specific requirements):"
        ]

        step_num = 0

        # Google Drive prerequisite
        if "google_drive" in target_services:
            step_num += 1
            lines.append(
                f"{step_num}. Google Drive: Find spreadsheet files "
                "(GET /drive/v3/files?q=name+contains+...)"
            )

        # List operations grouped by service
        ordered = []
        for svc in sorted(read_svcs):
            if svc == "google_drive":
                continue
            ordered.append((svc, "read"))
        for svc in sorted(write_svcs):
            ordered.append((svc, "write"))
        # Remaining services
        for svc in sorted(target_services):
            if not any(s == svc for s, _ in ordered) and svc != "google_drive":
                ordered.append((svc, "read"))

        seen_svcs: set[str] = set()
        for svc, action in ordered:
            if svc in seen_svcs:
                continue
            seen_svcs.add(svc)

            ops = svc_operations.get(svc, [])
            svc_display = svc.replace("_", " ").title()
            ops_str = ", ".join(ops[:4])

            step_num += 1

            # Add key API pattern hints for well-known services
            hint = ""
            recipe = self.service_recipes.get(f"{action}:{svc}")
            if recipe and recipe.steps:
                # Only include the most important step's URL pattern
                key_step = recipe.steps[0]
                if key_step.body_keys:
                    hint = (
                        f" — pattern: {key_step.method} "
                        f"...{key_step.url_pattern}, "
                        f"body keys: {key_step.body_keys}"
                    )
                else:
                    hint = (
                        f" — pattern: {key_step.method} "
                        f"...{key_step.url_pattern}"
                    )

            lines.append(f"{step_num}. {svc_display} ({ops_str}){hint}")

        # Critical workflow hints
        if read_svcs and write_svcs:
            lines.append(
                "Read ALL data before writing. "
                "Pass IDs from read responses into write calls."
            )
        if "google_sheets" in target_services:
            lines.append(
                "Sheets: GET /spreadsheets/{id} for metadata, "
                "then GET /spreadsheets/{id}/values/{range} for data."
            )

        guidance = "\n".join(lines)
        if len(guidance) > 1200:
            guidance = guidance[:1200] + "\n..."
        return guidance

    def find_similar_task(
        self,
        oracle_tools: set[str],
    ) -> TaskRecipe | None:
        """Find the most similar passing task by oracle tool overlap."""
        target_services = _get_oracle_service_set(oracle_tools)
        best: TaskRecipe | None = None
        best_score = 0.0
        for recipe in self.task_recipes.values():
            intersection = len(target_services & recipe.services)
            union = len(target_services | recipe.services)
            score = intersection / union if union else 0.0
            if score > best_score:
                best_score = score
                best = recipe
        return best


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_library: RecipeLibrary | None = None


def get_recipe_library(
    library_path: str | Path | None = None,
) -> RecipeLibrary:
    """Get or create the singleton recipe library."""
    global _library
    if _library is None:
        path = Path(library_path) if library_path else _DEFAULT_LIBRARY_PATH
        _library = RecipeLibrary.from_run_file(path)
    return _library


def reset_recipe_library() -> None:
    """Reset the singleton for testing."""
    global _library
    _library = None
