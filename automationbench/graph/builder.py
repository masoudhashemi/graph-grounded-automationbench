"""Build a reusable capability graph from tool schemas and training tasks."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

from datasets import Dataset

from automationbench.domains import PUBLIC_DOMAINS, get_combined_dataset
from automationbench.graph.split import build_split_manifest, load_task_info, select_split
from automationbench.graph.types import CapabilityEdge, CapabilityGraph, CapabilityNode
from automationbench.schema.world import WorldState
from automationbench.tools import ALL_TOOLS
from automationbench.tools.zapier.meta import ToolRegistry


GRAPH_VERSION = "1.0.0"
ARTIFACT_DIR = Path(__file__).parents[1] / "artifacts" / "graph"
DEFAULT_GRAPH_PATH = ARTIFACT_DIR / "capability-graph.json"
DEFAULT_SPLIT_PATH = ARTIFACT_DIR / "split-manifest.json"

_OPERATIONS = {
    "add",
    "archive",
    "assign",
    "cancel",
    "convert",
    "create",
    "delete",
    "download",
    "find",
    "get",
    "invite",
    "launch",
    "list",
    "lookup",
    "publish",
    "query",
    "remove",
    "reply",
    "run",
    "search",
    "send",
    "update",
    "upload",
}


def _service_for_tool(name: str) -> str:
    services = sorted(
        (str(field) for field in WorldState.model_fields if field != "meta"),
        key=len,
        reverse=True,
    )
    for service in services:
        if name == service or name.startswith(service + "_"):
            return service
    return name.split("_", 1)[0]


def _operation_and_entity(name: str, service: str) -> tuple[str, str]:
    remainder = name.removeprefix(service).lstrip("_")
    parts = remainder.split("_") if remainder else []
    operation_index = next(
        (index for index in range(len(parts) - 1, -1, -1) if parts[index] in _OPERATIONS),
        None,
    )
    if operation_index is None:
        return "other", remainder or service
    operation = parts[operation_index]
    entity_parts = parts[:operation_index] or parts[operation_index + 1 :]
    return operation, "_".join(entity_parts) or service


def _parameter_concept(name: str) -> str:
    lowered = name.lower()
    if lowered == "id" or lowered.endswith("_id"):
        return "identifier"
    if "email" in lowered:
        return "email_address"
    if "date" in lowered or "time" in lowered:
        return "datetime"
    if "amount" in lowered or "price" in lowered or "total" in lowered:
        return "money"
    return lowered


def build_capability_graph(dataset: Dataset) -> CapabilityGraph:
    """Build graph nodes and edges from registered tools and training co-occurrence."""
    registry = ToolRegistry(ALL_TOOLS)
    nodes: dict[str, CapabilityNode] = {}
    edges: list[CapabilityEdge] = []
    edge_keys: set[tuple[str, str, str]] = set()

    def add_node(node: CapabilityNode) -> None:
        nodes.setdefault(node.id, node)

    def add_edge(edge: CapabilityEdge) -> None:
        key = (edge.source, edge.target, edge.kind)
        if key not in edge_keys:
            edge_keys.add(key)
            edges.append(edge)

    for info in registry._tool_info:
        tool_name = info["name"]
        tool_id = f"tool:{tool_name}"
        service = _service_for_tool(tool_name)
        operation, entity = _operation_and_entity(tool_name, service)

        add_node(
            CapabilityNode(
                id=tool_id,
                kind="tool",
                name=tool_name,
                attributes={
                    "description": info["description"],
                    "parameters": info["parameters"],
                    "service": service,
                    "operation": operation,
                    "entity": entity,
                },
            )
        )
        for kind, value, relation in (
            ("service", service, "BELONGS_TO"),
            ("operation", operation, "HAS_OPERATION"),
            ("entity", f"{service}:{entity}", "OPERATES_ON"),
        ):
            target = f"{kind}:{value}"
            add_node(CapabilityNode(id=target, kind=kind, name=value))
            add_edge(CapabilityEdge(tool_id, target, relation))

        properties = info["parameters"].get("properties", {})
        for parameter_name, parameter_schema in properties.items():
            concept = _parameter_concept(parameter_name)
            parameter_id = f"parameter:{concept}"
            add_node(
                CapabilityNode(
                    id=parameter_id,
                    kind="parameter",
                    name=concept,
                    attributes={"examples": [parameter_name]},
                )
            )
            add_edge(
                CapabilityEdge(
                    tool_id,
                    parameter_id,
                    "ACCEPTS",
                    provenance="signature",
                    attributes={
                        "parameter": parameter_name,
                        "schema": parameter_schema,
                    },
                )
            )

    cooccurrence: Counter[tuple[str, str]] = Counter()
    task_count = 0
    for row in dataset:
        task_count += 1
        info = load_task_info(row)
        tools = sorted(set(info.get("zapier_tools", [])))
        for index, left in enumerate(tools):
            for right in tools[index + 1 :]:
                cooccurrence[(left, right)] += 1

    for (left, right), count in cooccurrence.items():
        left_id = f"tool:{left}"
        right_id = f"tool:{right}"
        if left_id not in nodes or right_id not in nodes:
            continue
        weight = count / task_count
        attributes = {"support": count}
        add_edge(
            CapabilityEdge(
                left_id,
                right_id,
                "CO_OCCURS_WITH",
                weight=weight,
                provenance="training_cooccurrence",
                confidence=min(1.0, count / 5),
                attributes=attributes,
            )
        )
        add_edge(
            CapabilityEdge(
                right_id,
                left_id,
                "CO_OCCURS_WITH",
                weight=weight,
                provenance="training_cooccurrence",
                confidence=min(1.0, count / 5),
                attributes=attributes,
            )
        )

    return CapabilityGraph(
        version=GRAPH_VERSION,
        nodes=nodes,
        edges=edges,
        metadata={
            "created_at": datetime.now(UTC).isoformat(),
            "training_task_count": task_count,
            "tool_count": len(registry._tool_info),
        },
    )


def save_artifacts(
    graph: CapabilityGraph,
    manifest: dict[str, Any],
    *,
    graph_path: Path = DEFAULT_GRAPH_PATH,
    split_path: Path = DEFAULT_SPLIT_PATH,
) -> None:
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_text(json.dumps(graph.to_dict(), indent=2, sort_keys=True) + "\n")
    split_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def build_graph_for_domains(
    domains: list[str],
    *,
    graph_path: Path = DEFAULT_GRAPH_PATH,
    split_path: Path = DEFAULT_SPLIT_PATH,
) -> CapabilityGraph:
    """Build and persist a graph using trajectories from selected domains only."""
    dataset = get_combined_dataset(domains)
    manifest = build_split_manifest(dataset)
    training = select_split(dataset, manifest, "train")
    graph = build_capability_graph(training)
    graph.metadata["training_domains"] = domains
    save_artifacts(
        graph,
        manifest,
        graph_path=graph_path,
        split_path=split_path,
    )
    return graph


def build_default_graph() -> CapabilityGraph:
    """Build and persist the graph using all public training domains."""
    return build_graph_for_domains(PUBLIC_DOMAINS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", default=",".join(PUBLIC_DOMAINS))
    parser.add_argument("--graph-path", type=Path, default=DEFAULT_GRAPH_PATH)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    args = parser.parse_args()
    built = build_graph_for_domains(
        [domain.strip() for domain in args.domains.split(",") if domain.strip()],
        graph_path=args.graph_path,
        split_path=args.split_path,
    )
    print(
        f"Wrote graph {built.version}: "
        f"{len(built.nodes)} nodes, {len(built.edges)} edges"
    )
