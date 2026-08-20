"""Retrieve bounded tool subgraphs for natural-language goals."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

from automationbench.graph.builder import tool_registry_sha256
from automationbench.graph.types import CapabilityGraph, SymbolicTask
from automationbench.tools import ALL_TOOLS
from automationbench.tools.zapier.meta import ToolRegistry


_SERVICE_ALIASES = {
    "gmail": {"email", "emails", "emailed", "inbox", "mail"},
    "google_sheets": {"spreadsheet", "spreadsheets", "worksheet"},
    "google_drive": {"drive", "file", "files"},
    "salesforce": {"salesforce", "crm"},
    "slack": {"slack", "channel"},
    "jira": {"jira", "issue"},
}


def _compact_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    """Return the names and constraints needed for calling a tool."""
    properties = schema.get("properties", {})
    strict_required = set(schema.get("required", []))
    compact: dict[str, Any] = {}
    required: list[str] = []
    for name, value in properties.items():
        variants = value.get("anyOf", [])
        nullable = any(item.get("type") == "null" for item in variants)
        candidate_types = [item.get("type") for item in variants if item.get("type") != "null"]
        item_type = value.get("type") or (candidate_types[0] if candidate_types else "any")
        item = {"type": item_type}
        is_required = name in strict_required and not nullable and "default" not in value
        if value.get("description") and is_required:
            item["description"] = value["description"][:180]
        if "enum" in value:
            item["enum"] = value["enum"]
        if "default" in value:
            item["default"] = value["default"]
        compact[name] = item
        if is_required:
            required.append(name)
    return {"properties": compact, "required": required}


class GraphRetriever:
    """Combine lexical anchors with typed graph expansion."""

    def __init__(self, graph: CapabilityGraph) -> None:
        graph.validate()
        self.graph = graph
        self.registry = ToolRegistry(ALL_TOOLS)
        self.tool_info = {item["name"]: item for item in self.registry._tool_info}
        self.cooccurrence: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
        self.related_by_attribute: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.dependency_neighbors: dict[str, list[tuple[str, str, float, str]]] = defaultdict(list)
        self.relations_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.produced_values: dict[str, set[str]] = defaultdict(set)
        self.accepted_values: dict[str, set[str]] = defaultdict(set)
        self.value_producers: dict[str, set[str]] = defaultdict(set)
        self.value_consumers: dict[str, set[str]] = defaultdict(set)
        self.workflow_patterns: list[dict[str, Any]] = []
        self.pattern_tools: dict[str, list[tuple[str, float, int]]] = defaultdict(list)

        graph_tools = {node.name for node in graph.nodes.values() if node.kind == "tool"}
        registry_tools = set(self.tool_info)
        if graph_tools != registry_tools:
            missing = sorted(registry_tools - graph_tools)
            removed = sorted(graph_tools - registry_tools)
            raise ValueError(
                "Capability graph does not match the live tool registry; "
                f"missing={missing[:5]}, removed={removed[:5]}. Rebuild the graph artifact."
            )
        expected_registry_hash = graph.metadata.get("tool_registry_sha256")
        actual_registry_hash = tool_registry_sha256(self.registry)
        if expected_registry_hash != actual_registry_hash:
            raise ValueError(
                "Capability graph tool registry hash is missing or stale; "
                "rebuild the graph artifact."
            )

        for node in graph.nodes.values():
            if node.kind == "pattern":
                self.workflow_patterns.append(
                    {
                        "name": node.name,
                        "stages": list(node.attributes.get("stages", [])),
                        "support": int(node.attributes.get("support", 0)),
                        "cross_service": bool(node.attributes.get("cross_service", False)),
                        "effect_families": list(node.attributes.get("effect_families", [])),
                    }
                )
                continue
            if node.kind != "tool":
                continue
            tool = node.name
            for attribute in ("service", "operation", "access"):
                value = str(node.attributes.get(attribute, ""))
                if value:
                    self.related_by_attribute[(attribute, value)].add(tool)
            service = str(node.attributes.get("service", ""))
            entity = str(node.attributes.get("entity", ""))
            if service and entity:
                self.related_by_attribute[("entity", f"{service}:{entity}")].add(tool)

        for edge in graph.edges:
            source = graph.nodes.get(edge.source)
            target = graph.nodes.get(edge.target)
            if source is None or target is None:
                continue
            if edge.kind == "PRODUCES" and source.kind == "tool" and target.kind == "value":
                self.produced_values[source.name].add(target.id)
                self.value_producers[target.id].add(source.name)
            if edge.kind == "ACCEPTS_VALUE" and source.kind == "tool" and target.kind == "value":
                self.accepted_values[source.name].add(target.id)
                self.value_consumers[target.id].add(source.name)
            if edge.kind == "CO_OCCURS_WITH" and source.kind == target.kind == "tool":
                self.cooccurrence[source.name].append(
                    (target.name, edge.weight, int(edge.attributes.get("support", 0)))
                )
            if edge.kind in {"DATAFLOW_TO", "PRECEDES"} and source.kind == target.kind == "tool":
                concept = str(edge.attributes.get("concept", ""))
                if edge.kind == "DATAFLOW_TO":
                    self.dependency_neighbors[source.name].append(
                        (target.name, edge.kind, edge.confidence, concept)
                    )
                    self.dependency_neighbors[target.name].append(
                        (source.name, edge.kind, edge.confidence, concept)
                    )
                self.relations_by_source[source.name].append(
                    {
                        "source": source.name,
                        "target": target.name,
                        "kind": edge.kind,
                        "weight": edge.weight,
                        "confidence": edge.confidence,
                        "provenance": edge.provenance,
                        "attributes": edge.attributes,
                    }
                )
            if edge.kind == "REALIZED_BY" and source.kind == "pattern" and target.kind == "tool":
                self.pattern_tools[source.name].append(
                    (
                        target.name,
                        edge.weight,
                        int(edge.attributes.get("support", 0)),
                    )
                )
            if edge.kind != "CO_OCCURS_WITH":
                continue
        self.workflow_patterns.sort(key=lambda item: (-item["support"], item["name"]))

    @staticmethod
    def _required_stages(task: SymbolicTask) -> list[str]:
        stages: list[str] = []
        if task.unknowns:
            stages.append("lookup")
        if task.desired_effects:
            stages.append("mutate")
        notification_text = " ".join(
            (task.goal, *task.desired_effects, *task.success_conditions)
        ).lower()
        if re.search(r"\b(call|email|message|notify|post|reply|send)\b", notification_text):
            stages.append("notify")
        return list(dict.fromkeys(stages))

    @staticmethod
    def _required_effect_families(task: SymbolicTask) -> list[str]:
        text = " ".join((task.goal, *task.desired_effects)).lower()
        families: list[str] = []
        if re.search(
            r"\b(add(?:ed|ing)?|creat(?:e|ed|ing)|invit(?:e|ed|ing)|new|"
            r"publish(?:ed|ing)?|upload(?:ed|ing)?)\b",
            text,
        ):
            families.append("create")
        if re.search(
            r"\b(archiv(?:e|ed|ing)|cancel(?:ed|ing)?|delet(?:e|ed|ing)|"
            r"remov(?:e|ed|ing))\b",
            text,
        ):
            families.append("delete")
        if re.search(
            r"\b(assign(?:ed|ing)?|chang(?:e|ed|ing)|convert(?:ed|ing)?|set|"
            r"updat(?:e|ed|ing))\b",
            text,
        ):
            families.append("update")
        return families

    def _matching_patterns(self, task: SymbolicTask) -> list[dict[str, Any]]:
        required = set(self._required_stages(task))
        required_effects = set(self._required_effect_families(task))
        matches = [
            pattern
            for pattern in self.workflow_patterns
            if required.issubset(set(pattern["stages"]))
            and (not required_effects or required_effects.intersection(pattern["effect_families"]))
        ]
        return matches[:5]

    @classmethod
    def load(cls, path: Path) -> GraphRetriever:
        return cls(CapabilityGraph.from_dict(json.loads(path.read_text())))

    def retrieve(self, task: SymbolicTask, *, top_k: int = 12) -> dict[str, Any]:
        query = task.retrieval_text
        top_k = max(1, min(top_k, 20))
        matching_patterns = self._matching_patterns(task)
        required_stages = self._required_stages(task)
        anchors = self.registry.bm25(query, top_k=min(6, top_k))
        if not anchors:
            return {
                "symbolic_task": task.to_dict(),
                "query": query,
                "anchors": [],
                "tools": [],
                "relations": [],
                "workflow_patterns": matching_patterns,
                "coverage": {
                    "required_stages": required_stages,
                    "covered_stages": [],
                    "missing_stages": required_stages,
                },
            }

        scores: dict[str, float] = {}
        reasons: dict[str, set[str]] = defaultdict(set)
        anchor_names = [item["name"] for item in anchors]

        for rank, item in enumerate(anchors):
            name = item["name"]
            scores[name] = max(scores.get(name, 0), 100.0 - rank * 8.0)
            reasons[name].add("lexical_anchor")

            node = self.graph.nodes.get(f"tool:{name}")
            if node is not None:
                service = str(node.attributes.get("service", ""))
                entity = str(node.attributes.get("entity", ""))
                scoped_entity = f"{service}:{entity}"
                for peer in self.related_by_attribute.get(("entity", scoped_entity), set()):
                    scores[peer] = scores.get(peer, 0) + 12.0
                    reasons[peer].add(f"same_entity:{scoped_entity}")
                for peer in self.related_by_attribute.get(("service", service), set()):
                    scores[peer] = scores.get(peer, 0) + 1.0

            for neighbor, weight, support in self.cooccurrence.get(name, []):
                scores[neighbor] = scores.get(neighbor, 0) + 18.0 * weight + min(support, 5) * 3
                reasons[neighbor].add(f"cooccurs:{name}")

        query_words = set(re.findall(r"[a-z0-9_]+", query.lower()))
        for service, aliases in _SERVICE_ALIASES.items():
            if not query_words.intersection(aliases):
                continue
            hinted = self.registry.bm25(f"{service} find search get {query}", top_k=12)
            service_matches = [item for item in hinted if item["name"].startswith(service + "_")][
                :2
            ]
            for item in service_matches:
                name = item["name"]
                scores[name] = max(scores.get(name, 0), 115.0)
                reasons[name].add(f"semantic_service:{service}")
                if name not in anchor_names:
                    anchor_names.append(name)
            mentioned_operations = {
                value
                for attribute, value in self.related_by_attribute
                if attribute == "operation" and value in query_words
            }
            for name in self.related_by_attribute.get(("service", service), set()):
                node = self.graph.nodes.get(f"tool:{name}")
                if node is None or node.attributes.get("operation") not in mentioned_operations:
                    continue
                scores[name] = max(scores.get(name, 0), 118.0)
                reasons[name].add(
                    f"symbolic_service_operation:{service}:{node.attributes.get('operation')}"
                )

        # Expand once more from capabilities introduced by entity and service
        # relationships. This exposes lookup tools connected to a retrieved
        # mutation even when the lookup's wording differs from the user request.
        frontier = sorted(scores, key=lambda name: (-scores[name], name))[:20]
        expansion_scores: dict[str, float] = defaultdict(float)
        expansion_reasons: dict[str, set[str]] = defaultdict(set)
        for source in frontier:
            for neighbor, weight, support in self.cooccurrence.get(source, []):
                expansion_scores[neighbor] += 10.0 * weight + min(support, 3) * 2
                expansion_reasons[neighbor].add(f"cooccurs:{source}")
        for neighbor, contribution in expansion_scores.items():
            scores[neighbor] = scores.get(neighbor, 0) + contribution
            reasons[neighbor].update(expansion_reasons[neighbor])

        dependency_frontier = sorted(scores, key=lambda name: (-scores[name], name))[:20]
        dependency_scores: dict[str, float] = defaultdict(float)
        dependency_reasons: dict[str, set[str]] = defaultdict(set)
        for source in dependency_frontier:
            for neighbor, kind, confidence, concept in self.dependency_neighbors.get(source, []):
                dependency_scores[neighbor] += 8.0 * confidence
                dependency_reasons[neighbor].add(f"{kind.lower()}:{source}:{concept or 'value'}")
            for value_id in self.produced_values.get(source, set()):
                for consumer in self.value_consumers.get(value_id, set()):
                    if consumer in scores and consumer != source:
                        dependency_scores[consumer] += 2.5
                        dependency_reasons[consumer].add(f"value_compatible:{source}:{value_id}")
            for value_id in self.accepted_values.get(source, set()):
                for producer in self.value_producers.get(value_id, set()):
                    if producer in scores and producer != source:
                        dependency_scores[producer] += 2.5
                        dependency_reasons[producer].add(f"value_compatible:{producer}:{value_id}")
        for neighbor, contribution in dependency_scores.items():
            scores[neighbor] = scores.get(neighbor, 0) + contribution
            reasons[neighbor].update(dependency_reasons[neighbor])

        for pattern in matching_patterns:
            for name, weight, _support in self.pattern_tools.get(pattern["name"], []):
                if name not in scores:
                    continue
                scores[name] += 4.0 * weight
                reasons[name].add(f"workflow_pattern:{pattern['name']}")

        normalized_query = query.lower().replace("-", " ")
        mentioned_services = {
            value
            for attribute, value in self.related_by_attribute
            if attribute == "service" and value.replace("_", " ") in normalized_query
        }
        if mentioned_services:
            for name in scores:
                node = self.graph.nodes.get(f"tool:{name}")
                if node is not None and node.attributes.get("service") in mentioned_services:
                    scores[name] += 45.0
                    reasons[name].add("explicit_service")

        if task.unknowns:
            for name in scores:
                node = self.graph.nodes[f"tool:{name}"]
                if node.attributes.get("access") in {"read", "read_bulk", "search"}:
                    scores[name] += 6.0
                    reasons[name].add("resolves_unknown")
        if task.desired_effects:
            for name in scores:
                node = self.graph.nodes[f"tool:{name}"]
                if node.attributes.get("access") in {"write", "search_or_write"}:
                    scores[name] += 6.0
                    reasons[name].add("supports_effect")

        selected = sorted(scores, key=lambda name: (-scores[name], name))[:top_k]
        selected_set = set(selected)
        relations: list[dict[str, Any]] = []
        relation_keys: set[tuple[str, str, str]] = set()
        for source in selected:
            for target, weight, support in self.cooccurrence.get(source, []):
                if target in selected_set and source < target:
                    relations.append(
                        {
                            "source": source,
                            "target": target,
                            "kind": "CO_OCCURS_WITH",
                            "weight": weight,
                            "support": support,
                        }
                    )
                    relation_keys.add((source, target, "CO_OCCURS_WITH"))
        for source in selected:
            for relation in self.relations_by_source.get(source, []):
                if relation["target"] in selected_set:
                    relations.append(relation)
                    relation_keys.add((relation["source"], relation["target"], relation["kind"]))
        for source in selected:
            for value_id in self.produced_values.get(source, set()):
                for target in self.value_consumers.get(value_id, set()).intersection(selected_set):
                    key = (source, target, "DATAFLOW_TO")
                    if source == target or key in relation_keys:
                        continue
                    relations.append(
                        {
                            "source": source,
                            "target": target,
                            "kind": "DATAFLOW_TO",
                            "weight": 0.5,
                            "confidence": 0.5,
                            "provenance": "value_compatibility",
                            "attributes": {"value": value_id},
                        }
                    )
                    relation_keys.add(key)

        tools = []
        for name in selected:
            info = self.tool_info[name]
            node = self.graph.nodes[f"tool:{name}"]
            tools.append(
                {
                    "name": name,
                    "description": info["description"].splitlines()[0][:240],
                    "parameters": _compact_parameters(info["parameters"]),
                    "service": node.attributes.get("service"),
                    "entity": node.attributes.get("entity"),
                    "operation": node.attributes.get("operation"),
                    "access": node.attributes.get("access"),
                    "stages": node.attributes.get("stages", []),
                    "score": round(scores[name], 4),
                    "reasons": sorted(reasons[name]),
                }
            )

        covered_stages = [
            stage for stage in required_stages if any(stage in tool["stages"] for tool in tools)
        ]
        return {
            "symbolic_task": task.to_dict(),
            "query": query,
            "anchors": anchor_names,
            "tools": tools,
            "relations": relations,
            "workflow_patterns": matching_patterns,
            "coverage": {
                "required_stages": required_stages,
                "covered_stages": covered_stages,
                "missing_stages": [
                    stage for stage in required_stages if stage not in covered_stages
                ],
            },
        }
