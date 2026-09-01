---
layout: home
title: "Graph-Grounded Tool Guidance for SaaS Agents"
date: 2026-07-25
author: Masoud Hashemi
description: "SaaS APIs have regular structure that can be represented as a graph. We exploit this to guide tool-calling agents at inference time, improving pass rates by 59% without model changes."
---

## SaaS APIs are graphs

SaaS platforms are not arbitrary environments. They are built on systematic API design patterns: CRUD operations on typed entities, predictable URL schemes, consistent authentication, and well-defined relationships between resources. A Salesforce contact has an ID that feeds into opportunity lookups. A Google Drive file ID feeds into Sheets reads. Gmail message IDs feed into reply operations.

These relationships form a graph. Services are nodes. Tools are nodes. Entities, operations, and parameters are nodes. The edges encode membership (tool belongs to service), data flow (this tool's output feeds that tool's input), co-occurrence (these tools appear together in successful workflows), and ordering constraints (reads before writes, writes before notifications).

The graph is a property of the platform, not of any specific task. It can be built once and reused across all tasks that target that platform.

This observation is the foundation of the work described here. When an agent needs to complete a multi-step business workflow, instead of letting it discover the API structure from scratch, we extract the relevant subgraph and use it to guide execution.

### Connection to training-time graph structure

Recent work on multi-turn tool-calling has also recognized graph structure, but at training time. DART-SD ([Xu et al., 2026](https://arxiv.org/abs/2608.18524)) models the execution process as an Interaction-State Transition Graph (ISTG), where nodes represent cumulative information states and edges represent tool calls. Their key insight is that when sub-goals are order-independent, the solution space forms a "diamond topology": many valid execution orderings exist, and forcing them into a single linear trajectory during training causes topological collapse that hurts policy diversity.

We observe the same structure but exploit it at inference time rather than training time. The graph we build captures the platform's capability structure (services, tools, data flow, ordering constraints). At runtime, we project the current task onto this graph and use it to guide or constrain the agent's actions. The agent is not fine-tuned; the graph operates as a symbolic scaffold around a frozen model.

## Setup

[AutomationBench](https://arxiv.org/abs/2604.18934) provides 600 scored business workflow tasks across six domains (sales, marketing, operations, support, finance, HR). Each task has a natural-language trigger, a simulated world state with 47 SaaS services and 757 REST endpoints, an oracle set of tools needed to complete the task, and programmatic assertions over the final state. A task passes if all assertions hold. Partial credit is the fraction of assertions satisfied.

All variants use Qwen 3.5 27B with the same 3 tools: `api_search` (BM25 over the API registry), `api_fetch` (HTTP call against the simulated world), and `base64_encode`. The agent gets up to 25 turns per task. The only variable across experiments is the guidance injected into the agent's context.

## Methods

The methods form a progression from no structure to full symbolic enforcement. Each level adds a different form of graph-derived knowledge.

### 1. API baseline (no guidance)

The agent gets the task description and the three meta-tools. It must discover the right APIs, figure out the call order, and fill in parameters on its own. This is the lower bound.

### 2. Recipe-guided (static prompt injection)

We mine API call patterns from passing trajectories. For each service and operation type (read vs. write), we extract a recipe: the HTTP method, URL pattern, and common body fields from successful completions.

At task time, we know the oracle tool set (which services the task needs). We compose per-service recipes into a step-by-step plan and inject it into the system prompt:

- Which services to read from and which to write to.
- The HTTP method and URL pattern for each step.
- Key body fields to include.

The plan is static. It does not update based on what happens during execution. Two variants: **recipe_guided** (verbose, full patterns) and **recipe_compact** (shorter, just service names and operations).

### 3. Trajectory-guided (example injection)

Instead of composing recipes, we find the most similar passing task (by oracle tool overlap) and inject its full reasoning trace as an example. The idea is that seeing a complete working solution provides both API patterns and business logic.

### 4. Graph-orchestrated (dynamic state machine)

Instead of a one-shot plan, we build a state machine that tracks execution progress and provides step-by-step guidance after each turn.

The state machine is constructed from the oracle tool set and the platform graph:

1. **Classify** each tool into a service and operation type (read/write/notify).
2. **Order** services: prerequisites first (Drive before Sheets), then remaining reads, then writes, then notifications.
3. **Look up** API patterns from the recipe library for each service.

At runtime, the orchestrator observes each `api_fetch` call (HTTP method + URL), determines which service was accessed and whether it was a read or write, updates its internal state, and appends focused next-step guidance to the tool response:

```
[Step 3/5] Salesforce: find records
  Pattern: GET .../services/data/v61.0/search
```

The key property: the guidance is adaptive. If the agent reads Salesforce before Sheets, the orchestrator adjusts. If a service returns a 401, it marks it as errored and moves on. The agent always knows what to do next.

### 5. Graph-constrained (state machine + enforcement)

Same state machine as graph-orchestrated, plus one addition: the orchestrator blocks invalid transitions before they execute.

Before each `api_fetch` call with a mutating method (POST, PUT, PATCH, DELETE), the system checks whether all prerequisite read phases are complete. If not, the call is intercepted and returns a structured error:

```json
{
  "error": {
    "code": "STEP_ORDER_VIOLATION",
    "message": "Cannot write to Salesforce yet. First complete: Google Sheets, Google Drive."
  }
}
```

The write never reaches the simulated world. No side effects. The agent reads the error, does the missing reads, then retries.

This enforces one hard invariant: **all reads before any writes**. GETs always pass through regardless of ordering. Write-to-write ordering after the read phase is not enforced.

## Results

| Method | Pass rate | Avg score | vs. baseline |
|--------|-----------|-----------|-------------|
| api baseline | 13.5% | 0.523 | -- |
| trajectory_guided | 14.0% | 0.514 | +0.5pp |
| recipe_compact | 16.8% | 0.597 | +3.3pp |
| recipe_guided | 19.2% | 0.615 | +5.7pp |
| graph_orchestrated | 21.0% | 0.624 | +7.5pp |
| **graph_constrained** | **21.5%** | **0.636** | **+8.0pp** |

The best method passes 59% more tasks than the baseline. Same model, same tools, same tasks.

### What explains the progression?

1. **No guidance** (baseline): the agent spends turns searching for the right APIs. 13.5%.
2. **Static plan** (recipe-guided): the agent knows what to call and in what order, but loses track mid-execution. 19.2%.
3. **Dynamic guidance** (orchestrated): adaptive step-by-step directions that adjust to runtime state. 21.0%.
4. **Dynamic guidance + enforcement** (constrained): prevents the most expensive mistake (writing before reading), which would corrupt world state and cascade into assertion failures. 21.5%.

Static planning accounts for most of the improvement. Dynamic tracking adds more. Enforcement adds a small but consistent edge.

### Trajectory guidance failed

Trajectory-guided (14.0%) barely beats the baseline despite injecting a complete working solution for a similar task. The problem: "similar" is not "same." The injected trajectory contains specific record IDs, field values, and API responses that don't match the current task. The agent either copies them verbatim (wrong) or gets confused adapting them (also wrong). The long context also crowds out its own reasoning.

Telling the agent *what* to do for this task is more useful than showing it *how* a different task was solved.

### Constraints help, but have a cost

Each constraint violation costs 2 turns: the blocked call plus the recovery response. Tasks with 3-5 violations have the highest pass rate (27.9%), suggesting moderate constraint pressure helps the agent correct course. But tasks with 11+ violations collapse to 2.9% because the agent burns its entire turn budget fighting the guardrails.

We tried relaxing the constraints by removing read-order enforcement and presenting reads as an unordered group ("Read next (any order): Drive; Sheets; Salesforce"). This regressed to 19.5%. The sequential guidance ("Step 1: Drive, Step 2: Sheets, Step 3: Salesforce") reduces the decision space and keeps the agent focused. Prescriptive ordering is a feature, not a bug.

This is interesting in light of the diamond topology from DART-SD. At training time, preserving multiple valid orderings improves policy diversity. At inference time with a frozen model, the opposite holds: collapsing the diamond to a single prescribed path reduces confusion and improves execution. The symmetry is suggestive. Training should preserve the lattice; inference should pick a single path through it.

### What still fails

At 21.5% pass rate, most tasks still fail:

- **Near-misses** (162 tasks, score 0.75-0.99): most assertions pass but 1-2 are wrong. 80 hit the turn limit.
- **Partial progress** (213 tasks, score 0.25-0.74): the agent gets the shape right but makes substantive errors.
- **Zero scores** (66 tasks): the agent can't even start, usually because it can't find the right endpoint.

## Takeaways

The interesting result is the shape of the improvement, not the absolute numbers (21.5% is still low for production).

SaaS platforms have systematic API structure that can be extracted into a reusable graph. Projecting a task onto this graph and using the result to guide the agent at inference time improves performance substantially, without any model changes or fine-tuning. The graph captures what is already known about the platform: which services exist, how their APIs work, what order operations should follow. This is structure the agent would otherwise have to rediscover on every task.

The hierarchy of methods (static plan < dynamic guidance < constraints) suggests a design principle for SaaS agents: make the structural decisions for the agent and let it spend its reasoning budget on the semantic ones. Which API to call and in what order is determined by the platform graph. What parameters to use and how to interpret the results is where the model's flexibility matters.
