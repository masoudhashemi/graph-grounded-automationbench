"""Tests for graph construction, retrieval, and guarded execution."""

from __future__ import annotations

import json
from typing import cast

import pytest
import verifiers as vf

from automationbench.domains import PUBLIC_DOMAINS, get_combined_dataset
from automationbench.graph.builder import DEFAULT_GRAPH_PATH, build_capability_graph
from automationbench.graph.meta import (
    execute_graph_tool,
    ground_task,
    reset_graph_runtime,
)
from automationbench.graph.retrieval import GraphRetriever
from automationbench.graph.split import (
    build_split_manifest,
    dataset_task_name,
    select_balanced_split,
    select_split,
)
from automationbench.graph.types import CapabilityGraph, SymbolicTask
from automationbench.rubric import create_rubric
from automationbench.runner import AutomationBenchEnv
from automationbench.schema.world import WorldState


@pytest.fixture(scope="module")
def public_dataset():
    return get_combined_dataset(PUBLIC_DOMAINS)


def test_split_is_deterministic_disjoint_and_balanced(public_dataset):
    first = build_split_manifest(public_dataset)
    second = build_split_manifest(public_dataset)
    assert first == second

    train = {entry["task"] for entry in first["train"]}
    heldout = {entry["task"] for entry in first["heldout"]}
    assert len(train) == 300
    assert len(heldout) == 300
    assert train.isdisjoint(heldout)

    for domain in PUBLIC_DOMAINS:
        assert sum(task.startswith(domain + ".") for task in train) == 50
        assert sum(task.startswith(domain + ".") for task in heldout) == 50


def test_builder_receives_only_selected_training_rows(public_dataset):
    manifest = build_split_manifest(public_dataset)
    training = select_split(public_dataset, manifest, "train")
    graph = build_capability_graph(training)
    assert graph.metadata["training_task_count"] == 300
    assert graph.metadata["tool_count"] == 549
    assert all("assertion" not in node.attributes for node in graph.nodes.values())


def test_balanced_split_selects_same_count_per_domain(public_dataset):
    manifest = build_split_manifest(public_dataset)
    selected = select_balanced_split(public_dataset, manifest, "heldout", 4)
    assert len(selected) == 24
    for domain in PUBLIC_DOMAINS:
        assert sum(dataset_task_name(row).startswith(domain + ".") for row in selected) == 4


def test_persisted_graph_loads_and_retrieves_related_tools():
    graph = CapabilityGraph.from_dict(json.loads(DEFAULT_GRAPH_PATH.read_text()))
    retriever = GraphRetriever(graph)
    result = retriever.retrieve(
        SymbolicTask(
            goal="Update a Salesforce contact",
            entities=("contact",),
            desired_effects=("contact fields updated",),
            unknowns=("contact record id",),
        ),
        top_k=12,
    )
    names = {tool["name"] for tool in result["tools"]}
    assert "salesforce_find_records" in names
    assert "salesforce_contact_update" in names
    assert result["relations"]


def test_multi_service_goal_keeps_email_and_crm_capabilities():
    graph = CapabilityGraph.from_dict(json.loads(DEFAULT_GRAPH_PATH.read_text()))
    retriever = GraphRetriever(graph)
    result = retriever.retrieve(
        SymbolicTask(
            goal="Find Jordan Lee's email and update her Salesforce phone number",
            entities=("Jordan Lee: contact", "Gmail message", "Salesforce contact"),
            relations=("Gmail sender matches Salesforce contact",),
            desired_effects=("Salesforce contact phone equals phone in email",),
            unknowns=("email message", "new phone number", "Salesforce contact id"),
            success_conditions=("Salesforce phone field is updated",),
        ),
        top_k=12,
    )
    names = {tool["name"] for tool in result["tools"]}
    assert {"gmail_find_email", "salesforce_find_records", "salesforce_contact_update"} <= names


def test_graph_execution_rejects_tools_outside_plan():
    reset_graph_runtime()
    plan = json.loads(
        ground_task(
            goal="Send a Gmail email",
            entities=["email message"],
            relations=[],
            constraints=[],
            desired_effects=["email is sent"],
            unknowns=[],
            success_conditions=["sent message exists"],
            top_k=2,
        )
    )
    with pytest.raises(ValueError, match="outside graph plan"):
        execute_graph_tool(
            WorldState(),
            plan["plan_id"],
            "salesforce_query",
            json.dumps({"object_type": "Contact", "where_clause": ""}),
        )


def test_graph_execution_accepts_selected_valid_tool():
    reset_graph_runtime()
    plan = json.loads(
        ground_task(
            goal="Query Salesforce contact records",
            entities=["Salesforce contact"],
            relations=[],
            constraints=[],
            desired_effects=[],
            unknowns=["contact record"],
            success_conditions=["matching contacts returned"],
            top_k=12,
        )
    )
    names = {tool["name"] for tool in plan["tools"]}
    assert "salesforce_query" in names
    result = execute_graph_tool(
        WorldState(),
        plan["plan_id"],
        "salesforce_query",
        json.dumps({"object_type": "Contact", "where_clause": ""}),
    )
    assert isinstance(json.loads(result), (dict, list))


@pytest.mark.asyncio
async def test_graph_toolset_never_exposes_oracle_task_tools(public_dataset):
    env = AutomationBenchEnv(
        dataset=public_dataset.select([0]),
        rubric=create_rubric(),
        toolset="graph_zapier",
    )
    state = await env.setup_state(
        cast(
            vf.State,
            {
                "info": {
                    "initial_state": {},
                    "zapier_tools": ["salesforce_query", "gmail_send_email"],
                    "assertions": [],
                }
            },
        )
    )
    assert {tool.name for tool in state["tool_defs"]} == {
        "ground_task",
        "execute_graph_tool",
    }
