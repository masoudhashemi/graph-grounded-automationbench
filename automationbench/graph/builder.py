"""Build a reusable capability graph from tool schemas and training tasks."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, datetime
import hashlib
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
from automationbench.tools.zapier.types import TOOL_METADATA


GRAPH_VERSION = "1.2.0"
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

_LOOKUP_ACCESS = {"read", "read_bulk", "search"}
_MUTATION_ACCESS = {"write", "search_or_write"}
_CREATION_OPERATIONS = {"add", "create", "invite", "publish", "send", "upload"}
_DELETION_OPERATIONS = {"archive", "cancel", "delete", "remove"}
_UPDATE_OPERATIONS = {"assign", "convert", "update"}
_NOTIFICATION_SERVICES = {"gmail", "slack", "twilio"}
_NOTIFICATION_TERMS = {"call", "email", "message", "post", "reply", "send"}
_STAGE_ORDER = ("lookup", "mutate", "notify", "execute")


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def tool_registry_sha256(registry: ToolRegistry | None = None) -> str:
    """Fingerprint executable schemas and structured Zapier metadata."""
    registry = registry or ToolRegistry(ALL_TOOLS)
    payload = []
    for info in registry._tool_info:
        func = registry._tool_map[info["name"]]
        payload.append(
            {
                **info,
                "metadata": TOOL_METADATA.get(func),
            }
        )
    return _json_sha256(payload)


def split_manifest_sha256(manifest: dict[str, Any]) -> str:
    """Fingerprint the exact train/held-out task selection."""
    return _json_sha256(manifest)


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


def _canonical_entity(name: str) -> str:
    """Normalize simple singular/plural variants for structural matching."""
    lowered = name.lower()
    if lowered.endswith("ies") and len(lowered) > 3:
        return lowered[:-3] + "y"
    if lowered.endswith("s") and not lowered.endswith("ss") and len(lowered) > 3:
        return lowered[:-1]
    return lowered


def _tool_stages(tool_name: str, service: str, access: str | None) -> tuple[str, ...]:
    """Map provider metadata to reusable workflow stages."""
    stages: list[str] = []
    if access in _LOOKUP_ACCESS:
        stages.append("lookup")
    if access in _MUTATION_ACCESS:
        stages.append("mutate")
        terms = set(tool_name.lower().split("_"))
        if service in _NOTIFICATION_SERVICES and terms.intersection(_NOTIFICATION_TERMS):
            stages.append("notify")
    return tuple(stages or ["execute"])


def _workflow_pattern(
    tool_names: list[str], nodes: dict[str, CapabilityNode]
) -> tuple[str, tuple[str, ...], bool, tuple[str, ...]]:
    """Generalize an unordered training tool set into a reusable motif."""
    stages: set[str] = set()
    services: set[str] = set()
    effect_families: set[str] = set()
    for tool_name in tool_names:
        node = nodes.get(f"tool:{tool_name}")
        if node is None:
            continue
        tool_stages = set(node.attributes.get("stages", []))
        stages.update(tool_stages)
        service = str(node.attributes.get("service", ""))
        if service:
            services.add(service)
        if "mutate" in tool_stages and "notify" not in tool_stages:
            operation = str(node.attributes.get("operation", "other"))
            if operation in _CREATION_OPERATIONS:
                effect_families.add("create")
            elif operation in _DELETION_OPERATIONS:
                effect_families.add("delete")
            elif operation in _UPDATE_OPERATIONS:
                effect_families.add("update")
            else:
                effect_families.add("mutate")
    ordered_stages = tuple(stage for stage in _STAGE_ORDER if stage in stages)
    if not ordered_stages:
        ordered_stages = ("execute",)
    cross_service = len(services) > 1
    prefix = "cross_service_" if cross_service else ""
    name_parts: list[str] = []
    for stage in ordered_stages:
        if stage != "mutate":
            name_parts.append(stage)
        elif len(effect_families) == 1:
            name_parts.append(next(iter(effect_families)))
        elif len(effect_families) > 1:
            name_parts.append("multi_mutation")
        elif "notify" not in stages:
            name_parts.append("mutate")
    return (
        prefix + "_then_".join(name_parts),
        ordered_stages,
        cross_service,
        tuple(sorted(effect_families)),
    )


def build_capability_graph(dataset: Dataset) -> CapabilityGraph:
    """Build graph nodes and edges from registered tools and training co-occurrence."""
    registry = ToolRegistry(ALL_TOOLS)
    nodes: dict[str, CapabilityNode] = {}
    edges: list[CapabilityEdge] = []
    edge_keys: set[tuple[str, str, str]] = set()
    identifier_producers: dict[str, list[tuple[str, str]]] = {}
    identifier_consumers: dict[str, list[tuple[str, str]]] = {}

    def add_node(node: CapabilityNode) -> None:
        existing = nodes.get(node.id)
        if existing is None:
            nodes[node.id] = node
            return
        if existing.kind == node.kind == "parameter":
            examples = set(existing.attributes.get("examples", []))
            examples.update(node.attributes.get("examples", []))
            existing.attributes["examples"] = sorted(examples)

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
        metadata = TOOL_METADATA.get(registry._tool_map[tool_name], {})
        access = metadata.get("type")
        stages = _tool_stages(tool_name, service, access)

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
                    "access": access,
                    "resource_action": metadata.get("action"),
                    "selected_api": metadata.get("selected_api"),
                    "stages": list(stages),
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

        for stage in stages:
            stage_id = f"stage:{stage}"
            add_node(CapabilityNode(id=stage_id, kind="stage", name=stage))
            add_edge(
                CapabilityEdge(
                    tool_id,
                    stage_id,
                    "IMPLEMENTS_STAGE",
                    provenance="provider_metadata",
                )
            )

        effect_id: str | None = None
        if access in _MUTATION_ACCESS:
            effect_id = f"effect:{service}:{operation}:{entity}"
            add_node(
                CapabilityNode(
                    id=effect_id,
                    kind="effect",
                    name=f"{operation} {entity}",
                    attributes={
                        "service": service,
                        "operation": operation,
                        "entity": entity,
                    },
                )
            )
            add_edge(
                CapabilityEdge(
                    tool_id,
                    effect_id,
                    "MUTATES",
                    provenance="provider_metadata",
                    confidence=0.85 if operation != "other" else 0.6,
                )
            )

        properties = info["parameters"].get("properties", {})
        accepts_identifier = False
        for parameter_name, parameter_schema in properties.items():
            concept = _parameter_concept(parameter_name)
            accepts_identifier = accepts_identifier or concept == "identifier"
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

        identifier_id = f"value:{service}:record_identifier"
        if access in _LOOKUP_ACCESS or (
            access in _MUTATION_ACCESS and operation in _CREATION_OPERATIONS
        ):
            add_node(
                CapabilityNode(
                    id=identifier_id,
                    kind="value",
                    name=f"{service} record identifier",
                    attributes={"service": service, "concept": "identifier"},
                )
            )
            confidence = 0.7 if access in _LOOKUP_ACCESS else 0.45
            add_edge(
                CapabilityEdge(
                    tool_id,
                    identifier_id,
                    "PRODUCES",
                    provenance="metadata_inference",
                    confidence=confidence,
                )
            )
            identifier_producers.setdefault(service, []).append(
                (tool_name, _canonical_entity(entity))
            )
        if accepts_identifier:
            add_node(
                CapabilityNode(
                    id=identifier_id,
                    kind="value",
                    name=f"{service} record identifier",
                    attributes={"service": service, "concept": "identifier"},
                )
            )
            add_edge(
                CapabilityEdge(
                    tool_id,
                    identifier_id,
                    "ACCEPTS_VALUE",
                    provenance="signature_inference",
                    confidence=0.75,
                )
            )
            identifier_consumers.setdefault(service, []).append(
                (tool_name, _canonical_entity(entity))
            )

    for service, producers in identifier_producers.items():
        for producer, producer_entity in producers:
            for consumer, consumer_entity in identifier_consumers.get(service, []):
                if producer == consumer:
                    continue
                same_entity = producer_entity == consumer_entity
                if not same_entity:
                    continue
                confidence = 0.8
                attributes = {
                    "concept": "identifier",
                    "service": service,
                    "same_entity": same_entity,
                }
                add_edge(
                    CapabilityEdge(
                        f"tool:{producer}",
                        f"tool:{consumer}",
                        "DATAFLOW_TO",
                        weight=confidence,
                        provenance="schema_compatibility",
                        confidence=confidence,
                        attributes=attributes,
                    )
                )

    for left, right in (("lookup", "mutate"), ("mutate", "notify")):
        add_edge(
            CapabilityEdge(
                f"stage:{left}",
                f"stage:{right}",
                "PRECEDES",
                provenance="workflow_ontology",
            )
        )

    cooccurrence: Counter[tuple[str, str]] = Counter()
    pattern_support: Counter[str] = Counter()
    pattern_stages: dict[str, tuple[str, ...]] = {}
    pattern_cross_service: dict[str, bool] = {}
    pattern_effect_families: dict[str, tuple[str, ...]] = {}
    pattern_tool_support: Counter[tuple[str, str]] = Counter()
    task_count = 0
    for row in dataset:
        task_count += 1
        info = load_task_info(row)
        tools = sorted(set(info.get("zapier_tools", [])))
        pattern, stages, cross_service, effect_families = _workflow_pattern(tools, nodes)
        pattern_support[pattern] += 1
        pattern_stages[pattern] = stages
        pattern_cross_service[pattern] = cross_service
        pattern_effect_families[pattern] = effect_families
        for tool_name in tools:
            if f"tool:{tool_name}" in nodes:
                pattern_tool_support[(pattern, tool_name)] += 1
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

    for pattern, support in sorted(pattern_support.items()):
        pattern_id = f"pattern:{pattern}"
        stages = pattern_stages[pattern]
        add_node(
            CapabilityNode(
                id=pattern_id,
                kind="pattern",
                name=pattern,
                attributes={
                    "stages": list(stages),
                    "support": support,
                    "cross_service": pattern_cross_service[pattern],
                    "effect_families": list(pattern_effect_families[pattern]),
                    "provenance": "training_weak_supervision",
                },
            )
        )
        for order, stage in enumerate(stages):
            add_edge(
                CapabilityEdge(
                    pattern_id,
                    f"stage:{stage}",
                    "HAS_STAGE",
                    weight=(order + 1) / len(stages),
                    provenance="training_weak_supervision",
                    confidence=min(1.0, support / 10),
                    attributes={"order": order},
                )
            )
        for tool_name in sorted(
            name for candidate, name in pattern_tool_support if candidate == pattern
        ):
            tool_support = pattern_tool_support[(pattern, tool_name)]
            add_edge(
                CapabilityEdge(
                    pattern_id,
                    f"tool:{tool_name}",
                    "REALIZED_BY",
                    weight=tool_support / support,
                    provenance="training_weak_supervision",
                    confidence=min(1.0, tool_support / 5),
                    attributes={"support": tool_support},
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
            "workflow_pattern_count": len(pattern_support),
            "tool_registry_sha256": tool_registry_sha256(registry),
            "extractor_version": GRAPH_VERSION,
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
    graph.metadata["split_manifest_sha256"] = split_manifest_sha256(manifest)
    graph.metadata["content_sha256"] = graph.content_sha256()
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
    print(f"Wrote graph {built.version}: {len(built.nodes)} nodes, {len(built.edges)} edges")
