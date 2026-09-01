"""Meta-tools exposed to a graph-grounded benchmark agent."""

from __future__ import annotations

from collections import OrderedDict
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
from threading import Lock
import uuid

from jsonschema import ValidationError, validate

from automationbench.graph.builder import DEFAULT_GRAPH_PATH
from automationbench.graph.retrieval import GraphRetriever
from automationbench.graph.types import SymbolicTask
from automationbench.schema.world import WorldState


_retriever: GraphRetriever | None = None
_plans: OrderedDict[str, set[str]] = OrderedDict()
_lock = Lock()
_MAX_PLANS = 10_000
_MAX_PLAN_TOOLS = 32
_EXPANSION_TOP_K = 8
_ACTION_ALIASES = {
    "fetch": "get",
    "list": "find",
    "post": "send",
    "query": "find",
    "read": "get",
    "search": "find",
    "values": "rows",
}
_SERVICE_ALIASES = {
    "gmail": ("email", "gmail", "inbox"),
    "google_drive": ("drive", "file", "files", "google doc", "google docs"),
    "google_sheets": ("google sheet", "google sheets", "sheet", "spreadsheet", "worksheet"),
    "salesforce": ("crm", "salesforce"),
    "slack": ("channel", "slack"),
}


def _runtime_validation_schema(schema: dict) -> dict:
    """Relax OpenAI-strict fields that map to Python defaults."""
    relaxed = dict(schema)
    properties = schema.get("properties", {})
    required = []
    for name in schema.get("required", []):
        property_schema = properties.get(name, {})
        variants = property_schema.get("anyOf", [])
        nullable = any(variant.get("type") == "null" for variant in variants)
        if not nullable and "default" not in property_schema:
            required.append(name)
    relaxed["required"] = required
    return relaxed


def _get_retriever() -> GraphRetriever:
    global _retriever
    if _retriever is None:
        configured = os.environ.get("AUTOMATIONBENCH_GRAPH_PATH")
        path = Path(configured) if configured else DEFAULT_GRAPH_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"Capability graph artifact not found at {path}. "
                "Build it explicitly with `python -m automationbench.graph.builder`."
            )
        _retriever = GraphRetriever.load(path)
    return _retriever


def _normalized_tokens(name: str) -> set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).lower()
    normalized: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", expanded):
        token = _ACTION_ALIASES.get(token, token)
        if token.endswith("ies") and len(token) > 3:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            token = token[:-1]
        normalized.add(token)
    return normalized


def _mentioned_services(retriever: GraphRetriever, request: str) -> set[str]:
    normalized = request.lower().replace("_", " ")
    services = {
        str(node.attributes.get("service", ""))
        for node in retriever.graph.nodes.values()
        if node.kind == "tool" and node.attributes.get("service")
    }
    mentioned = {service for service in services if service.replace("_", " ") in normalized}
    mentioned.update(
        service
        for service, aliases in _SERVICE_ALIASES.items()
        if any(re.search(rf"\b{re.escape(alias)}\b", normalized) for alias in aliases)
    )
    return mentioned


def _focused_tool_names(
    retriever: GraphRetriever,
    request: str,
    *,
    limit: int,
) -> list[str]:
    exact = list(
        dict.fromkeys(
            token for token in re.findall(r"[A-Za-z0-9_]+", request) if token in retriever.tool_info
        )
    )
    services = _mentioned_services(retriever, request)
    request_tokens = _normalized_tokens(request)
    action_tokens = request_tokens.intersection(
        {"add", "archive", "create", "delete", "find", "get", "remove", "send", "update"}
    )
    if re.search(r"\badd\s+(?:a\s+)?tool", request.lower()):
        action_tokens.discard("add")
    bm25_names = [
        item["name"] for item in retriever.registry.bm25(request, top_k=len(retriever.tool_info))
    ]
    bm25_rank = {name: index for index, name in enumerate(bm25_names)}
    candidates: list[tuple[tuple[float, ...], str]] = []
    for name in retriever.tool_info:
        if name in exact:
            continue
        node = retriever.graph.nodes[f"tool:{name}"]
        service = str(node.attributes.get("service", ""))
        if services and service not in services:
            continue
        candidate_tokens = _normalized_tokens(name)
        operation = _ACTION_ALIASES.get(str(node.attributes.get("operation", "")), "")
        action_match = operation in action_tokens or bool(
            action_tokens.intersection(candidate_tokens)
        )
        overlap = len(request_tokens.intersection(candidate_tokens))
        rank_score = 1.0 - bm25_rank.get(name, len(bm25_names)) / max(1, len(bm25_names))
        score = (
            float(action_match),
            float(overlap),
            rank_score,
            SequenceMatcher(None, request.lower(), name.lower()).ratio(),
        )
        candidates.append((score, name))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return (exact + [name for _score, name in candidates])[:limit]


def _tool_suggestions(
    retriever: GraphRetriever,
    requested: str,
    allowed: set[str],
    *,
    limit: int = 5,
) -> list[dict[str, object]]:
    service_names: set[str] = {
        str(node.attributes.get("service", ""))
        for node in retriever.graph.nodes.values()
        if node.kind == "tool" and node.attributes.get("service")
    }
    services = sorted(service_names, key=lambda service: len(service), reverse=True)
    requested_service = next(
        (
            service
            for service in services
            if requested == service or requested.startswith(service + "_")
        ),
        "",
    )
    requested_tokens = _normalized_tokens(requested)
    candidates: list[tuple[tuple[float, ...], str]] = []
    for name in retriever.tool_info:
        node = retriever.graph.nodes[f"tool:{name}"]
        service = str(node.attributes.get("service", ""))
        if requested_service and service != requested_service:
            continue
        operation = _ACTION_ALIASES.get(str(node.attributes.get("operation", "")), "")
        candidate_tokens = _normalized_tokens(name)
        score = (
            float(operation in requested_tokens),
            float(len(requested_tokens.intersection(candidate_tokens))),
            SequenceMatcher(None, requested, name).ratio(),
        )
        candidates.append((score, name))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    suggestions: list[dict[str, object]] = []
    for _score, name in candidates[:limit]:
        info = retriever.tool_info[name]
        effects = retriever.tool_effects.get(name, [])
        suggestion: dict[str, object] = {
            "name": name,
            "description": info["description"].splitlines()[0][:160],
            "in_plan": name in allowed,
        }
        if effects:
            suggestion["effect"] = effects[0]
        suggestions.append(suggestion)
    return suggestions


def ground_task(request: str) -> str:
    """Ground the complete user request in the reusable capability graph.

    Args:
        request: The complete user request, including constraints and success criteria.

    Returns:
        JSON containing a bounded set of recommended tools, graph relations, and plan_id.
    """
    retriever = _get_retriever()
    result = retriever.retrieve(SymbolicTask(goal=request), top_k=16)
    plan_id = uuid.uuid4().hex
    allowed = {tool["name"] for tool in result["tools"]}
    with _lock:
        _plans[plan_id] = allowed
        _plans.move_to_end(plan_id)
        while len(_plans) > _MAX_PLANS:
            _plans.popitem(last=False)
    result["plan_id"] = plan_id
    result["graph_version"] = retriever.graph.version
    return json.dumps(result, separators=(",", ":"))


def expand_graph_plan(plan_id: str, request: str) -> str:
    """Add tools for a focused missing capability to an existing graph plan.

    Args:
        plan_id: Exact plan_id returned by ground_task.
        request: Focused description of the missing capability. Use exact service and action terms.

    Returns:
        JSON containing only newly added tool schemas and the updated plan size.
    """
    retriever = _get_retriever()
    with _lock:
        current = _plans.get(plan_id)
        if current is None:
            raise ValueError("Unknown or expired grounded plan. Call ground_task again.")
        allowed = set(current)
        available_slots = _MAX_PLAN_TOOLS - len(allowed)
        _plans.move_to_end(plan_id)
    if available_slots <= 0:
        return json.dumps(
            {
                "error": {
                    "code": "PLAN_AT_CAPACITY",
                    "message": "The bounded plan cannot add more tools.",
                    "action": "Use exact tools already returned; do not expand this plan again.",
                },
                "plan_id": plan_id,
                "plan_size": len(allowed),
                "max_plan_size": _MAX_PLAN_TOOLS,
            },
            separators=(",", ":"),
        )

    matched_names = _focused_tool_names(retriever, request, limit=_EXPANSION_TOP_K)
    candidate_names = [name for name in matched_names if name not in allowed]
    with _lock:
        current = _plans.get(plan_id)
        if current is None:
            raise ValueError("Unknown or expired grounded plan. Call ground_task again.")
        available_slots = max(0, _MAX_PLAN_TOOLS - len(current))
        added_names = candidate_names[:available_slots]
        current.update(added_names)
        _plans.move_to_end(plan_id)
        plan_size = len(current)
    response = {
        "plan_id": plan_id,
        "request": request,
        "added_tools": [retriever.describe_tool(name) for name in added_names],
        "matched_tool_names": matched_names,
        "plan_size": plan_size,
        "max_plan_size": _MAX_PLAN_TOOLS,
        "remaining_slots": _MAX_PLAN_TOOLS - plan_size,
    }
    return json.dumps(response, separators=(",", ":"))


def execute_graph_tool(
    world: WorldState,
    plan_id: str,
    tool_name: str,
    argument_names: list[str],
    argument_values: list[str],
) -> str:
    """Execute a tool already present in a grounded or expanded graph plan.

    Args:
        world: Current benchmark world, injected automatically.
        plan_id: Exact plan_id returned by ground_task.
        tool_name: Exact tool name returned by ground_task or expand_graph_plan.
        argument_names: Tool parameter names in the same order as argument_values.
        argument_values: Tool parameter values; JSON scalars and objects are decoded automatically.

    Returns:
        The selected tool's JSON result.
    """
    with _lock:
        current = _plans.get(plan_id)
        if current is None:
            raise ValueError("Unknown or expired grounded plan. Call ground_task again.")
        allowed = set(current)
        _plans.move_to_end(plan_id)

    retriever = _get_retriever()
    node = retriever.graph.nodes.get(f"tool:{tool_name}")
    if node is None:
        return json.dumps(
            {
                "error": {
                    "code": "UNKNOWN_TOOL",
                    "requested": tool_name,
                    "message": "Use an exact tool name returned by the graph.",
                    "suggestions": _tool_suggestions(retriever, tool_name, allowed),
                    "action": (
                        "Retry an exact in-plan suggestion, or call expand_graph_plan "
                        "with a focused capability request."
                    ),
                }
            },
            separators=(",", ":"),
        )
    if tool_name not in allowed:
        return json.dumps(
            {
                "error": {
                    "code": "TOOL_NOT_IN_PLAN",
                    "requested": tool_name,
                    "message": "This valid tool is not in the current bounded plan.",
                    "action": "Call expand_graph_plan, then retry with the same plan_id.",
                }
            },
            separators=(",", ":"),
        )
    service = str(node.attributes.get("service", ""))
    allowed_services = world.meta.allowed_services
    if (
        allowed_services is not None
        and service in WorldState.model_fields
        and service not in allowed_services
    ):
        return json.dumps(
            {
                "error": {
                    "code": 401,
                    "message": (
                        f"No {service} account is connected to this workspace "
                        "(no credentials configured for this service)."
                    ),
                }
            }
        )

    if len(argument_names) != len(argument_values):
        raise ValueError("argument_names and argument_values must have the same length")
    arguments: dict[str, object] = {}
    for name, value in zip(argument_names, argument_values, strict=True):
        try:
            arguments[name] = json.loads(value)
        except json.JSONDecodeError:
            arguments[name] = value
    schema = retriever.tool_info[tool_name]["parameters"]
    try:
        validate(instance=arguments, schema=_runtime_validation_schema(schema))
    except ValidationError as exc:
        raise ValueError(f"Arguments do not match {tool_name}: {exc.message}") from exc

    return retriever.registry.execute(tool_name, json.dumps(arguments), world=world)


def reset_graph_runtime() -> None:
    """Reset module state for tests."""
    global _retriever
    with _lock:
        _plans.clear()
    _retriever = None
