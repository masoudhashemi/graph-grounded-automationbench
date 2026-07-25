"""Retrieve bounded tool subgraphs for natural-language goals."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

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
        candidate_types = [
            item.get("type") for item in variants if item.get("type") != "null"
        ]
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
        self.graph = graph
        self.registry = ToolRegistry(ALL_TOOLS)
        self.tool_info = {item["name"]: item for item in self.registry._tool_info}
        self.cooccurrence: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
        self.related_by_attribute: dict[tuple[str, str], set[str]] = defaultdict(set)

        for node in graph.nodes.values():
            if node.kind != "tool":
                continue
            tool = node.name
            for attribute in ("service", "entity", "operation"):
                value = str(node.attributes.get(attribute, ""))
                if value:
                    self.related_by_attribute[(attribute, value)].add(tool)

        for edge in graph.edges:
            if edge.kind != "CO_OCCURS_WITH":
                continue
            source = graph.nodes.get(edge.source)
            target = graph.nodes.get(edge.target)
            if source is None or target is None:
                continue
            self.cooccurrence[source.name].append(
                (target.name, edge.weight, int(edge.attributes.get("support", 0)))
            )

    @classmethod
    def load(cls, path: Path) -> GraphRetriever:
        return cls(CapabilityGraph.from_dict(json.loads(path.read_text())))

    def retrieve(self, task: SymbolicTask, *, top_k: int = 12) -> dict[str, Any]:
        query = task.retrieval_text
        top_k = max(1, min(top_k, 20))
        anchors = self.registry.bm25(query, top_k=min(6, top_k))
        if not anchors:
            return {
                "symbolic_task": task.to_dict(),
                "query": query,
                "anchors": [],
                "tools": [],
                "relations": [],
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
                for peer in self.related_by_attribute.get(("entity", entity), set()):
                    scores[peer] = scores.get(peer, 0) + 12.0
                    reasons[peer].add(f"same_entity:{entity}")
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
            service_matches = [
                item for item in hinted if item["name"].startswith(service + "_")
            ][:2]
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

        normalized_query = query.lower().replace("-", " ")
        mentioned_services = {
            value
            for attribute, value in self.related_by_attribute
            if attribute == "service"
            and value.replace("_", " ") in normalized_query
        }
        if mentioned_services:
            for name in scores:
                node = self.graph.nodes.get(f"tool:{name}")
                if node is not None and node.attributes.get("service") in mentioned_services:
                    scores[name] += 45.0
                    reasons[name].add("explicit_service")

        selected = sorted(scores, key=lambda name: (-scores[name], name))[:top_k]
        selected_set = set(selected)
        relations: list[dict[str, Any]] = []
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
                    "score": round(scores[name], 4),
                    "reasons": sorted(reasons[name]),
                }
            )

        return {
            "symbolic_task": task.to_dict(),
            "query": query,
            "anchors": anchor_names,
            "tools": tools,
            "relations": relations,
        }
