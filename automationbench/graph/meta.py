"""Meta-tools exposed to a graph-grounded benchmark agent."""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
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


def _runtime_validation_schema(schema: dict) -> dict:
    """Relax OpenAI-strict nullable fields that map to Python defaults."""
    relaxed = dict(schema)
    properties = schema.get("properties", {})
    required = []
    for name in schema.get("required", []):
        variants = properties.get(name, {}).get("anyOf", [])
        if not any(variant.get("type") == "null" for variant in variants):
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


def ground_task(
    goal: str,
    entities: list[str],
    relations: list[str],
    constraints: list[str],
    desired_effects: list[str],
    unknowns: list[str],
    success_conditions: list[str],
    top_k: int = 12,
) -> str:
    """Ground a symbolic task in the reusable capability graph.

    First translate the complete user request into the symbolic fields below.
    This function maps those symbols onto tools, entities, operations, and
    learned relationships, then returns a bounded task subgraph and plan_id.
    Re-ground only when runtime observations change the problem.

    Args:
        goal: Provider-independent outcome that must become true.
        entities: Named or typed objects and their roles, such as "Jordan Lee: contact".
        relations: Relevant relations, such as "email belongs to contact".
        constraints: Filters, exclusions, policies, and other restrictions.
        desired_effects: Fields or states that should change.
        unknowns: Values that tools must resolve before mutation.
        success_conditions: Observable conditions that prove completion.
        top_k: Maximum candidate tools to return, from 1 to 20.

    Returns:
        JSON containing the symbolic task, plan_id, graph version, grounded tools,
        and graph relations.
    """
    symbolic_task = SymbolicTask(
        goal=goal,
        entities=tuple(entities),
        relations=tuple(relations),
        constraints=tuple(constraints),
        desired_effects=tuple(desired_effects),
        unknowns=tuple(unknowns),
        success_conditions=tuple(success_conditions),
    )
    retriever = _get_retriever()
    result = retriever.retrieve(symbolic_task, top_k=top_k)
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


def execute_graph_tool(
    world: WorldState,
    plan_id: str,
    tool_name: str,
    arguments: str,
) -> str:
    """Execute a tool selected by grounding a symbolic task.

    Args:
        world: Current benchmark world, injected automatically.
        plan_id: Exact plan_id returned by ground_task.
        tool_name: Exact candidate tool name returned by ground_task.
        arguments: JSON object encoded as a string and matching the tool schema.

    Returns:
        The selected tool's JSON result.
    """
    with _lock:
        allowed = _plans.get(plan_id)
    if allowed is None:
        raise ValueError("Unknown or expired grounded plan. Call ground_task again.")
    if tool_name not in allowed:
        raise ValueError(
            f"Tool {tool_name!r} is outside graph plan {plan_id}. "
            "Call ground_task with a revised symbolic task to add capabilities."
        )

    retriever = _get_retriever()
    node = retriever.graph.nodes.get(f"tool:{tool_name}")
    if node is None:
        raise ValueError(
            f"Tool {tool_name!r} is missing from the loaded capability graph. "
            "Rebuild the graph artifact."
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

    schema = retriever.tool_info[tool_name]["parameters"]
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise ValueError("arguments must be a JSON object encoded as a string") from exc
    if not isinstance(parsed, dict):
        raise ValueError("arguments must decode to a JSON object")
    try:
        validate(instance=parsed, schema=_runtime_validation_schema(schema))
    except ValidationError as exc:
        raise ValueError(f"Arguments do not match {tool_name}: {exc.message}") from exc

    return retriever.registry.execute(tool_name, arguments, world=world)


def reset_graph_runtime() -> None:
    """Reset module state for tests."""
    global _retriever
    with _lock:
        _plans.clear()
    _retriever = None
