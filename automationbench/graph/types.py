"""Serializable types for the capability graph."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any


@dataclass(frozen=True)
class SymbolicTask:
    """Request-specific problem representation created by the LLM."""

    goal: str
    entities: tuple[str, ...] = ()
    relations: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    desired_effects: tuple[str, ...] = ()
    unknowns: tuple[str, ...] = ()
    success_conditions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.goal.strip():
            raise ValueError("A symbolic task requires a non-empty goal")

    @property
    def retrieval_text(self) -> str:
        """Flatten symbols for lexical anchoring while preserving their roles."""
        sections = [
            f"goal: {self.goal}",
            f"entities: {'; '.join(self.entities)}",
            f"relations: {'; '.join(self.relations)}",
            f"constraints: {'; '.join(self.constraints)}",
            f"desired effects: {'; '.join(self.desired_effects)}",
            f"unknowns: {'; '.join(self.unknowns)}",
            f"success conditions: {'; '.join(self.success_conditions)}",
        ]
        return " ".join(section for section in sections if not section.endswith(": "))

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "entities": list(self.entities),
            "relations": list(self.relations),
            "constraints": list(self.constraints),
            "desired_effects": list(self.desired_effects),
            "unknowns": list(self.unknowns),
            "success_conditions": list(self.success_conditions),
        }


@dataclass(frozen=True)
class CapabilityNode:
    id: str
    kind: str
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CapabilityEdge:
    source: str
    target: str
    kind: str
    weight: float = 1.0
    provenance: str = "schema"
    confidence: float = 1.0
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class CapabilityGraph:
    version: str
    nodes: dict[str, CapabilityNode]
    edges: list[CapabilityEdge]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "metadata": self.metadata,
            "nodes": [asdict(node) for node in self.nodes.values()],
            "edges": [asdict(edge) for edge in self.edges],
        }

    def content_sha256(self) -> str:
        """Return a stable fingerprint of graph semantics and build inputs."""
        metadata = {
            key: value
            for key, value in self.metadata.items()
            if key not in {"content_sha256", "created_at"}
        }
        payload = {
            "version": self.version,
            "metadata": metadata,
            "nodes": sorted(
                (asdict(node) for node in self.nodes.values()),
                key=lambda node: node["id"],
            ),
            "edges": sorted(
                (asdict(edge) for edge in self.edges),
                key=lambda edge: (
                    edge["source"],
                    edge["target"],
                    edge["kind"],
                    json.dumps(edge, sort_keys=True, separators=(",", ":")),
                ),
            ),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def validate(self) -> None:
        """Reject malformed or stale graph structure before retrieval."""
        dangling = [
            (edge.source, edge.target, edge.kind)
            for edge in self.edges
            if edge.source not in self.nodes or edge.target not in self.nodes
        ]
        if dangling:
            raise ValueError(f"Capability graph contains dangling edges: {dangling[:5]}")

        expected = self.metadata.get("content_sha256")
        if expected is not None:
            actual = self.content_sha256()
            if expected != actual:
                raise ValueError(
                    "Capability graph content hash does not match its metadata; "
                    "rebuild the graph artifact."
                )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CapabilityGraph:
        raw_nodes = value.get("nodes", [])
        node_ids = [raw["id"] for raw in raw_nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Capability graph contains duplicate node IDs")
        graph = cls(
            version=value["version"],
            metadata=value.get("metadata", {}),
            nodes={raw["id"]: CapabilityNode(**raw) for raw in raw_nodes},
            edges=[CapabilityEdge(**raw) for raw in value.get("edges", [])],
        )
        graph.validate()
        return graph
