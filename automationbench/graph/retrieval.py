"""Retrieve bounded tool subgraphs for natural-language goals."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from automationbench.graph.builder import tool_registry_sha256
from automationbench.graph.types import CapabilityGraph, SymbolicTask
from automationbench.tools import ALL_TOOLS
from automationbench.tools.zapier.meta import ToolRegistry


@dataclass
class RetrievalWeights:
    """Tunable weight vector for graph retrieval scoring.

    Each field corresponds to a scoring constant in GraphRetriever.retrieve().
    The GGO-inspired CMA-ES optimizer searches over this vector to maximize
    oracle tool recall.
    """

    # Lexical anchor scoring
    anchor_base: float = 242.08
    anchor_decay: float = 180.21
    same_entity_boost: float = 26.0
    same_service_boost: float = 106.28
    # Co-occurrence from anchors (first pass)
    anchor_cooccurrence: float = 272.64
    anchor_cooccurrence_support: float = 85.86
    # Semantic/symbolic service matching
    semantic_service_score: float = 40.63
    symbolic_service_op_score: float = 209.89
    # Co-occurrence expansion (second pass)
    expansion_cooccurrence: float = 9.44
    expansion_support: float = 263.03
    # Dependency/dataflow edges
    dependency_weight: float = 50.29
    value_compatible: float = 16.15
    # Workflow pattern scoring
    pattern_weight: float = 369.38
    # Service, effect, and stage boosts
    service_boost: float = 672.92
    effect_match: float = 265.72
    stage_boost: float = 19.25

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, f.name) for f in fields(self)])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> RetrievalWeights:
        names = [f.name for f in fields(cls)]
        return cls(**{name: float(val) for name, val in zip(names, arr)})

    @classmethod
    def param_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    @classmethod
    def n_params(cls) -> int:
        return len(fields(cls))


_SERVICE_ALIASES = {
    "gmail": {"draft", "email", "emails", "emailed", "inbox", "mail", "reply"},
    "google_sheets": {
        "row",
        "rows",
        "sheet",
        "sheets",
        "spreadsheet",
        "spreadsheets",
        "tracker",
        "worksheet",
    },
    "google_drive": {"drive", "file", "files"},
    "salesforce": {"salesforce", "crm"},
    "slack": {"slack", "channel"},
    "jira": {"jira", "issue"},
}


_MAX_REASON_CATEGORIES = 3
_MAX_RELATIONS = 20


def _compact_reasons(raw_reasons: set[str]) -> list[str]:
    """Collapse per-match reason strings (e.g. "cooccurs:tool_a", "cooccurs:tool_b")
    into up to _MAX_REASON_CATEGORIES category labels with counts. Keeps the
    signal ("why was this tool retrieved") without echoing every individual
    match name, which otherwise dominates the payload size."""
    category_counts: Counter[str] = Counter(reason.split(":", 1)[0] for reason in raw_reasons)
    ranked = sorted(category_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [
        name if count == 1 else f"{name}(x{count})"
        for name, count in ranked[:_MAX_REASON_CATEGORIES]
    ]


def _compact_relation(relation: dict[str, Any]) -> dict[str, Any]:
    """Drop the raw `attributes` payload (edge-build bookkeeping the model has
    no use for) while keeping the small, meaningful fields: kind, weight,
    confidence, and provenance (e.g. "value_compatibility")."""
    compact = {
        "source": relation["source"],
        "target": relation["target"],
        "kind": relation["kind"],
        "weight": round(float(relation.get("weight", 0.0)), 3),
    }
    if "confidence" in relation:
        compact["confidence"] = round(float(relation["confidence"]), 3)
    if "provenance" in relation:
        compact["provenance"] = relation["provenance"]
    return compact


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
            item_type
            for item in variants
            if (item_type := item.get("type")) and item_type != "null"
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
        # Effect annotations: tool -> list of effect labels (e.g. "creates draft in gmail")
        self.tool_effects: dict[str, list[str]] = defaultdict(list)
        # Directed dataflow: source_tool -> list of (target_tool, concept)
        self.dataflow_forward: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.dataflow_reverse: dict[str, list[tuple[str, str]]] = defaultdict(list)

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
                    self.dataflow_forward[source.name].append((target.name, concept))
                    self.dataflow_reverse[target.name].append((source.name, concept))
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
            if edge.kind == "MUTATES" and source.kind == "tool" and target.kind == "effect":
                attrs = target.attributes
                op = attrs.get("operation", "")
                entity = attrs.get("entity", "")
                svc = attrs.get("service", "")
                label = f"{op} {entity}".strip()
                if svc:
                    label += f" in {svc}"
                self.tool_effects[source.name].append(label)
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
        text = " ".join(
            (task.goal, *task.unknowns, *task.desired_effects, *task.success_conditions)
        ).lower()
        stages = ["lookup"]
        if task.desired_effects or re.search(
            r"\b(add|approve|archive|assign|cancel|change|complete|create|delete|draft|"
            r"invite|link|log|mark|move|process|publish|record|reject|remove|route|"
            r"schedule|set|tag|update|upload)\b",
            text,
        ):
            stages.append("mutate")
        if re.search(r"\b(call|email|message|notify|post|reply|send)\b", text):
            stages.append("notify")
        return stages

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

    def describe_tool(self, name: str) -> dict[str, Any]:
        info = self.tool_info[name]
        node = self.graph.nodes[f"tool:{name}"]
        entry: dict[str, Any] = {
            "name": name,
            "description": info["description"].splitlines()[0][:240],
            "parameters": _compact_parameters(info["parameters"]),
            "service": node.attributes.get("service"),
            "entity": node.attributes.get("entity"),
            "operation": node.attributes.get("operation"),
            "access": node.attributes.get("access"),
            "stages": node.attributes.get("stages", []),
        }
        effects = self.tool_effects.get(name)
        if effects:
            entry["effect"] = effects[0]
        return entry

    def retrieve(
        self,
        task: SymbolicTask,
        *,
        top_k: int = 12,
        weights: RetrievalWeights | None = None,
    ) -> dict[str, Any]:
        w = weights or RetrievalWeights()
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
            scores[name] = max(scores.get(name, 0), w.anchor_base - rank * w.anchor_decay)
            reasons[name].add("lexical_anchor")

            node = self.graph.nodes.get(f"tool:{name}")
            if node is not None:
                service = str(node.attributes.get("service", ""))
                entity = str(node.attributes.get("entity", ""))
                scoped_entity = f"{service}:{entity}"
                for peer in self.related_by_attribute.get(("entity", scoped_entity), set()):
                    scores[peer] = scores.get(peer, 0) + w.same_entity_boost
                    reasons[peer].add(f"same_entity:{scoped_entity}")
                for peer in self.related_by_attribute.get(("service", service), set()):
                    scores[peer] = scores.get(peer, 0) + w.same_service_boost

            for neighbor, weight, support in self.cooccurrence.get(name, []):
                scores[neighbor] = scores.get(neighbor, 0) + w.anchor_cooccurrence * weight + min(support, 5) * w.anchor_cooccurrence_support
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
                scores[name] = max(scores.get(name, 0), w.semantic_service_score)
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
                scores[name] = max(scores.get(name, 0), w.symbolic_service_op_score)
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
                contribution = w.expansion_cooccurrence * weight + min(support, 3) * w.expansion_support
                expansion_scores[neighbor] = max(expansion_scores[neighbor], contribution)
                expansion_reasons[neighbor].add(f"cooccurs:{source}")
        for neighbor, contribution in expansion_scores.items():
            scores[neighbor] = scores.get(neighbor, 0) + contribution
            reasons[neighbor].update(expansion_reasons[neighbor])

        dependency_frontier = sorted(scores, key=lambda name: (-scores[name], name))[:20]
        dependency_scores: dict[str, float] = defaultdict(float)
        dependency_reasons: dict[str, set[str]] = defaultdict(set)
        for source in dependency_frontier:
            for neighbor, kind, confidence, concept in self.dependency_neighbors.get(source, []):
                dependency_scores[neighbor] = max(dependency_scores[neighbor], w.dependency_weight * confidence)
                dependency_reasons[neighbor].add(f"{kind.lower()}:{source}:{concept or 'value'}")
            for value_id in self.produced_values.get(source, set()):
                for consumer in self.value_consumers.get(value_id, set()):
                    if consumer in scores and consumer != source:
                        dependency_scores[consumer] = max(dependency_scores[consumer], w.value_compatible)
                        dependency_reasons[consumer].add(f"value_compatible:{source}:{value_id}")
            for value_id in self.accepted_values.get(source, set()):
                for producer in self.value_producers.get(value_id, set()):
                    if producer in scores and producer != source:
                        dependency_scores[producer] = max(dependency_scores[producer], w.value_compatible)
                        dependency_reasons[producer].add(f"value_compatible:{producer}:{value_id}")
        for neighbor, contribution in dependency_scores.items():
            scores[neighbor] = scores.get(neighbor, 0) + contribution
            reasons[neighbor].update(dependency_reasons[neighbor])

        pattern_scores: dict[str, float] = defaultdict(float)
        pattern_reasons: dict[str, str] = {}
        for pattern in matching_patterns:
            for name, weight, _support in self.pattern_tools.get(pattern["name"], []):
                contribution = w.pattern_weight * weight
                if name in scores and contribution > pattern_scores[name]:
                    pattern_scores[name] = contribution
                    pattern_reasons[name] = pattern["name"]
        for name, contribution in pattern_scores.items():
            scores[name] += contribution
            reasons[name].add(f"workflow_pattern:{pattern_reasons[name]}")

        normalized_query = query.lower().replace("-", " ")
        mentioned_services = {
            value
            for attribute, value in self.related_by_attribute
            if attribute == "service" and value.replace("_", " ") in normalized_query
        }
        mentioned_services.update(
            service
            for service, aliases in _SERVICE_ALIASES.items()
            if query_words.intersection(aliases)
        )
        if mentioned_services:
            for name in scores:
                node = self.graph.nodes.get(f"tool:{name}")
                if node is not None and node.attributes.get("service") in mentioned_services:
                    scores[name] += w.service_boost
                    reasons[name].add("explicit_service")

        service_words = set(_SERVICE_ALIASES) | {
            "email",
            "emailed",
            "emails",
            "inbox",
            "mail",
            "sheet",
            "sheets",
            "spreadsheet",
            "spreadsheets",
            "worksheet",
        }
        intent_words = (
            query_words
            - service_words
            - {
                "add",
                "create",
                "delete",
                "in",
                "of",
                "set",
                "to",
                "update",
            }
        )
        for name in scores:
            effect_words = set(
                re.findall(r"[a-z0-9]+", " ".join(self.tool_effects.get(name, [])).lower())
            )
            overlap = intent_words.intersection(effect_words)
            if overlap:
                scores[name] += w.effect_match * len(overlap)
                reasons[name].add("effect_match")

        if "lookup" in required_stages:
            for name in scores:
                node = self.graph.nodes[f"tool:{name}"]
                if node.attributes.get("access") in {"read", "read_bulk", "search"}:
                    scores[name] += w.stage_boost
                    reasons[name].add("resolves_unknown")
        if "mutate" in required_stages or "notify" in required_stages:
            for name in scores:
                node = self.graph.nodes[f"tool:{name}"]
                if node.attributes.get("access") in {"write", "search_or_write"}:
                    scores[name] += w.stage_boost
                    reasons[name].add("supports_effect")

        ranked = sorted(scores, key=lambda name: (-scores[name], name))
        selected = ranked[:top_k]
        additions: list[tuple[str, str, str]] = []
        for service in sorted(mentioned_services):
            candidates = [
                name
                for name in ranked
                if self.graph.nodes[f"tool:{name}"].attributes.get("service") == service
            ]
            if candidates:
                additions.append((candidates[0], candidates[0], f"service_coverage:{service}"))
        for stage in required_stages:
            candidates = [
                name
                for name in ranked
                if stage in self.graph.nodes[f"tool:{name}"].attributes.get("stages", [])
            ]
            if candidates:
                additions.append((candidates[0], candidates[0], f"stage_coverage:{stage}"))
        if any(name.startswith("google_sheets_") for name in selected):
            additions.append(
                (
                    "google_drive_find_multiple_files",
                    selected[0],
                    "prerequisite:google_sheets",
                )
            )
        for target in selected[: min(8, len(selected))]:
            node = self.graph.nodes[f"tool:{target}"]
            if node.attributes.get("access") not in {"write", "search_or_write"}:
                continue
            producers = sorted(
                (name for name, _concept in self.dataflow_reverse.get(target, [])),
                key=lambda name: (-scores.get(name, 0.0), name),
            )
            if producers:
                additions.append((producers[0], target, f"prerequisite:{target}"))
            service = str(node.attributes.get("service", ""))
            entity = str(node.attributes.get("entity", ""))
            peers = [
                name
                for name in self.related_by_attribute.get(("entity", f"{service}:{entity}"), set())
                if name in scores
                and self.graph.nodes[f"tool:{name}"].attributes.get("access")
                in {"read", "read_bulk", "search"}
            ]
            if peers:
                peer = min(peers, key=lambda name: (-scores[name], name))
                additions.append((peer, target, f"prerequisite:{target}"))

        protected = set(ranked[: max(2, top_k // 3)])
        protected.update(
            candidate for candidate, _target, _reason in additions if candidate in selected
        )
        admitted: set[str] = set()
        max_additions = max(2, top_k // 3)
        for candidate, target, reason in additions:
            if candidate in selected or candidate in admitted or candidate not in self.tool_info:
                continue
            victims = [
                name
                for name in reversed(selected)
                if name not in protected and name not in admitted and name != target
            ]
            if not victims or len(admitted) >= max_additions:
                break
            scores.setdefault(candidate, max(1.0, scores.get(target, 1.0) - 1.0))
            reasons[candidate].add(reason)
            selected[selected.index(victims[0])] = candidate
            admitted.add(candidate)
        selected.sort(key=lambda name: (-scores[name], name))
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

        relations.sort(key=lambda relation: -relation.get("weight", 0.0))
        relations = [_compact_relation(relation) for relation in relations[:_MAX_RELATIONS]]

        tools = []
        for name in selected:
            info = self.tool_info[name]
            node = self.graph.nodes[f"tool:{name}"]
            entry: dict[str, Any] = {
                "name": name,
                "description": info["description"].splitlines()[0][:240],
                "parameters": _compact_parameters(info["parameters"]),
                "service": node.attributes.get("service"),
                "entity": node.attributes.get("entity"),
                "operation": node.attributes.get("operation"),
                "access": node.attributes.get("access"),
                "stages": node.attributes.get("stages", []),
                "score": round(scores[name], 4),
                "reasons": _compact_reasons(reasons[name]),
            }
            # Effect annotation: what side-effect does this tool produce?
            effects = self.tool_effects.get(name)
            if effects:
                entry["effect"] = effects[0]
            # Dataflow: typed DATAFLOW_TO edges only (high-confidence,
            # same-entity within the same service).  Value-compatibility
            # flows are omitted — they are O(n²) noise for services with
            # many tools sharing a generic record_identifier.
            _MAX_DATAFLOW_PER_TOOL = 5
            outgoing: list[str] = []
            for tgt, concept in self.dataflow_forward.get(name, []):
                if tgt in selected_set:
                    outgoing.append(f"{tgt} ({concept})" if concept else tgt)
            if outgoing:
                entry["outputs_to"] = outgoing[:_MAX_DATAFLOW_PER_TOOL]
            incoming: list[str] = []
            for src in selected:
                if src == name:
                    continue
                for tgt, concept in self.dataflow_forward.get(src, []):
                    if tgt == name:
                        incoming.append(f"{src} ({concept})" if concept else src)
            if incoming:
                entry["inputs_from"] = incoming[:_MAX_DATAFLOW_PER_TOOL]
            tools.append(entry)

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
