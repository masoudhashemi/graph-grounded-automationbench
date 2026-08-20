# Graph-Grounded AutomationBench: Technical Reference

This document describes the graph-grounded agent implemented in this repository:

- what the graph represents;
- which data is allowed to influence it;
- how graph artifacts are generated and validated;
- how a natural-language task is mapped to a bounded subgraph;
- how grounded tools are authorized and executed;
- how to rebuild, select, test, and evaluate graph artifacts;
- which parts are deterministic facts, inferred relationships, and empirical training signals.

The implementation described here targets:

- **AutomationBench:** 1.0.6;
- **capability graph format:** 1.2.0;
- **default tool registry:** 549 Zapier-style tools across 47 services.

The primary implementation files are:

- `automationbench/graph/types.py` — serializable task and graph types;
- `automationbench/graph/split.py` — deterministic train/held-out splits;
- `automationbench/graph/builder.py` — graph construction and artifact generation;
- `automationbench/graph/retrieval.py` — task grounding and bounded retrieval;
- `automationbench/graph/meta.py` — agent-facing grounding and execution tools;
- `automationbench/runner.py` — benchmark environment integration;
- `tests/test_graph.py` — graph-specific regression coverage.

---

## 1. Purpose and design boundary

The persistent graph describes **what the environment can do**. It is not a graph
of one specific benchmark request.

A request is represented separately as a temporary `SymbolicTask`. At runtime,
the retriever maps that task onto the persistent capability graph and returns a
small task-specific subgraph.

```mermaid
flowchart LR
    R[Natural-language request] --> S[SymbolicTask]
    S --> G[GraphRetriever]
    P[Persistent capability graph] --> G
    G --> B[Bounded tools and relations]
    B --> E[Guarded execution]
    E --> W[Updated world state]
```

This separation is important:

- the **persistent graph** is reusable across requests;
- the **symbolic task** carries request-specific goals and constraints;
- the **grounded plan** is temporary and contains only selected capabilities;
- the **world state** remains the source of truth during execution.

The graph is not intended to contain:

- held-out task oracle tools;
- held-out assertions or expected final states;
- user-specific record values;
- task-specific secrets;
- a hard-coded workflow for every benchmark task.

---

## 2. Representational layers

The system has four related layers.

### 2.1 Symbolic task

`SymbolicTask` is the request-specific representation produced by the model when
it calls `ground_task`.

It contains:

- `goal` — provider-independent outcome;
- `entities` — named or typed objects and their roles;
- `relations` — relevant relationships between entities;
- `constraints` — exclusions, filters, policies, and limits;
- `desired_effects` — fields or states that should change;
- `unknowns` — values that must be discovered before execution;
- `success_conditions` — observable evidence of completion.

Example:

```json
{
  "goal": "Update Jordan Lee's Salesforce phone number and notify Jordan by email",
  "entities": [
    "Jordan Lee: contact",
    "Salesforce contact",
    "Gmail message"
  ],
  "relations": [
    "email recipient corresponds to the updated contact"
  ],
  "constraints": [
    "update only Jordan Lee"
  ],
  "desired_effects": [
    "Salesforce phone is updated",
    "notification email is sent"
  ],
  "unknowns": [
    "Salesforce contact identifier"
  ],
  "success_conditions": [
    "contact has the new phone number",
    "sent email exists"
  ]
}
```

For lexical anchoring, these fields are flattened into labeled text. Their roles
are also used structurally:

- non-empty `unknowns` require a `lookup` stage;
- non-empty `desired_effects` require a `mutate` stage;
- notification language requires a `notify` stage;
- create, update, and delete language selects compatible effect families.

### 2.2 Persistent capability graph

The persistent graph contains platform capabilities, typed relationships,
reusable workflow motifs, and a training-derived empirical overlay.

Every graph object is serialized as either a `CapabilityNode` or
`CapabilityEdge`.

A node contains:

```text
id
kind
name
attributes
```

An edge contains:

```text
source
target
kind
weight
provenance
confidence
attributes
```

### 2.3 Grounded task subgraph

`GraphRetriever.retrieve` returns at most 20 tools, with 12 as the normal
default. It also returns:

- lexical anchors;
- compact parameter schemas;
- selected graph relations;
- matching workflow patterns;
- required, covered, and missing workflow stages;
- scores and human-readable reasons for each selected tool.

### 2.4 Execution plan

`ground_task` assigns a random `plan_id` and stores the selected tool names in an
in-process plan registry.

`execute_graph_tool` may execute only tools included in that plan.

---

## 3. Node types

The default graph currently contains 2,145 nodes.

### 3.1 `tool`

One node per registered executable tool.

Example:

```text
tool:salesforce_contact_update
```

Important attributes:

- full description;
- JSON input schema;
- service;
- inferred operation;
- inferred entity;
- provider metadata access type;
- provider resource/action;
- selected provider API;
- implemented workflow stages.

### 3.2 `service`

One node per `WorldState` service.

Examples:

```text
service:salesforce
service:gmail
service:google_sheets
```

Service names are derived by matching the longest `WorldState` field prefix
against each tool name.

### 3.3 `operation`

Normalized operation inferred from a tool name.

Recognized operations include:

```text
add, archive, assign, cancel, convert, create, delete, download,
find, get, invite, launch, list, lookup, publish, query, remove,
reply, run, search, send, update, upload
```

Unrecognized names use `other`.

### 3.4 `entity`

A service-scoped resource inferred from the remainder of the tool name.

Examples:

```text
entity:salesforce:contact
entity:gmail:email
```

Service scoping prevents a generic word such as `contact` from automatically
connecting Salesforce tools to unrelated HubSpot, Intercom, or support tools.

### 3.5 `parameter`

A normalized parameter concept extracted from the tool's JSON schema.

Current normalization rules include:

- `id` and `*_id` → `identifier`;
- names containing `email` → `email_address`;
- names containing `date` or `time` → `datetime`;
- names containing `amount`, `price`, or `total` → `money`;
- all other names remain lowercased.

Aliases from multiple tools accumulate in the node's `examples` attribute.

### 3.6 `value`

A service-scoped semantic value used for producer-consumer matching.

The current implementation creates:

```text
value:<service>:record_identifier
```

This is intentionally conservative. Provider-native output schemas are not
available for all tools, so the graph does not pretend to know exact response
fields that the source metadata does not establish.

### 3.7 `effect`

A state-changing effect produced by a mutation tool.

Example:

```text
effect:salesforce:update:contact
```

Attributes retain service, operation, and entity.

### 3.8 `stage`

Reusable workflow stages:

- `lookup`;
- `mutate`;
- `notify`;
- `execute`.

`execute` is a fallback for tools whose provider metadata cannot classify them
as a lookup or mutation.

### 3.9 `pattern`

A service-independent workflow motif generalized from graph-training task tool
sets.

Current motifs are:

- `cross_service_lookup_then_create`;
- `cross_service_lookup_then_create_then_notify`;
- `cross_service_lookup_then_create_then_notify_then_execute`;
- `cross_service_lookup_then_delete_then_notify`;
- `cross_service_lookup_then_multi_mutation`;
- `cross_service_lookup_then_multi_mutation_then_notify`;
- `cross_service_lookup_then_mutate`;
- `cross_service_lookup_then_mutate_then_notify`;
- `cross_service_lookup_then_mutate_then_notify_then_execute`;
- `cross_service_lookup_then_notify`;
- `cross_service_lookup_then_update`;
- `cross_service_lookup_then_update_then_notify`.

Pattern attributes include:

- ordered stages;
- training support count;
- whether more than one service was involved;
- effect families;
- `training_weak_supervision` provenance.

Patterns do not store task names, prompts, assertions, or record values.

---

## 4. Edge types

The default graph currently contains 11,797 persisted edges.

### 4.1 Structural and schema edges

#### `BELONGS_TO`

```text
tool → service
```

Example:

```text
tool:gmail_send_email → service:gmail
```

#### `HAS_OPERATION`

```text
tool → operation
```

#### `OPERATES_ON`

```text
tool → service-scoped entity
```

#### `ACCEPTS`

```text
tool → parameter concept
```

The edge retains the original parameter name and JSON schema.

#### `IMPLEMENTS_STAGE`

```text
tool → workflow stage
```

Provider access metadata drives stage assignment:

- `read`, `read_bulk`, `search` → `lookup`;
- `write`, `search_or_write` → `mutate`;
- Gmail, Slack, or Twilio message-like writes may additionally implement
  `notify`;
- otherwise → `execute`.

### 4.2 Effect and dataflow edges

#### `MUTATES`

```text
write tool → effect
```

Confidence is 0.85 for recognized operations and 0.6 for `other`.

#### `PRODUCES`

```text
lookup/create tool → service record identifier value
```

Current confidence:

- lookup output inference: 0.7;
- create-like mutation output inference: 0.45.

#### `ACCEPTS_VALUE`

```text
tool with identifier input → service record identifier value
```

Confidence is currently 0.75.

#### `DATAFLOW_TO`

```text
producer tool → consumer tool
```

Only high-confidence, same-service, canonical-entity matches are persisted.
Simple plural variants are normalized before comparison.

There are currently 222 explicit `DATAFLOW_TO` edges.

Broader service-level compatibility is not materialized as thousands of
tool-to-tool edges. Instead, retrieval derives it lazily when already-relevant
tools share a `value` node. This keeps the artifact sparse while preserving
useful paths such as:

```text
salesforce_find_records
    → value:salesforce:record_identifier
    → salesforce_contact_update
```

#### `PRECEDES`

Stage-level workflow ordering:

```text
lookup → mutate → notify
```

Tool-level order is represented by directed dataflow rather than duplicating
every dataflow edge as another precedence edge.

### 4.3 Pattern edges

#### `HAS_STAGE`

```text
pattern → stage
```

The edge stores the stage order.

#### `REALIZED_BY`

```text
pattern → tool
```

Weight:

```text
tasks containing tool and pattern / tasks containing pattern
```

Support count and confidence are also retained.

### 4.4 Empirical overlay

#### `CO_OCCURS_WITH`

Bidirectional tool association learned from graph-training task
`info.zapier_tools` lists.

For every tool pair:

```text
weight = pair support / number of training tasks
confidence = min(1, pair support / 5)
```

This edge means "these tools were declared together in training tasks." It does
not mean:

- one tool necessarily preceded the other;
- both tools were always required;
- an agent successfully executed that sequence;
- the relationship is a platform-level fact.

Its provenance is therefore explicitly `training_cooccurrence`.

---

## 5. Graph construction pipeline

Graph construction is deterministic except for the informational `created_at`
timestamp.

```mermaid
flowchart TD
    T[Registered tools] --> S[Extract schemas and provider metadata]
    S --> N[Create structural nodes and edges]
    N --> D[Infer effects and identifier dataflow]

    A[Public benchmark tasks] --> X[Deterministic domain split]
    X --> R[Graph-training rows only]
    R --> C[Co-occurrence counts]
    R --> M[Workflow motif generalization]

    D --> G[CapabilityGraph]
    C --> G
    M --> G
    G --> V[Fingerprints and validation metadata]
    V --> J[Versioned JSON artifacts]
```

### 5.1 Load registered tools

`ToolRegistry(ALL_TOOLS)` extracts:

- function name;
- full docstring;
- JSON parameter schema, excluding injected `world`;
- searchable text for BM25.

The builder also reads structured `TOOL_METADATA`, including:

- selected API;
- provider action;
- access type such as read, search, or write.

### 5.2 Infer service, operation, and entity

For each tool:

1. match the longest `WorldState` service prefix;
2. find a recognized operation token in the remaining name;
3. treat the other tokens as an entity;
4. preserve the provider metadata separately.

Name inference is a fallback, not authoritative API semantics.

### 5.3 Extract parameters

Every JSON-schema property creates an `ACCEPTS` edge.

Concept nodes merge aliases deterministically, so a shared concept retains all
observed parameter names.

### 5.4 Infer stages and effects

Provider access metadata maps tools to stages. Mutation tools additionally
create service/operation/entity effect nodes.

### 5.5 Infer values and dataflow

Read/search tools and create-like writes are treated as possible identifier
producers. Tools with identifier parameters are consumers.

Explicit tool-to-tool dataflow is emitted only when:

- producer and consumer belong to the same service;
- canonicalized entities match;
- producer and consumer are different tools.

Generic compatibility remains represented through shared value nodes and is
expanded lazily at query time.

### 5.6 Split tasks

The public set is split per domain using:

- fixed seed `graph-grounded-v1`;
- stable SHA-256 ordering of seed, `example_id`, and task name;
- 50 graph-training tasks per domain;
- remaining tasks held out.

The default all-domain artifact uses:

- 300 graph-training tasks;
- 300 held-out tasks;
- 50/50 per scored domain.

Only graph-training rows contribute task-derived edges and pattern support.

### 5.7 Learn co-occurrence

The builder reads only `info.zapier_tools` from each selected training row,
deduplicates and sorts the tools, and counts every unordered pair.

It does not read training assertions when constructing the graph.

### 5.8 Generalize workflow patterns

For each training tool set:

1. collect workflow stages;
2. collect involved services;
3. classify non-notification writes as create, update, delete, or generic
   mutation;
4. emit `multi_mutation` when multiple effect families occur;
5. use fixed ontology order `lookup → mutate → notify → execute`;
6. aggregate identical signatures into one pattern node.

The resulting order is an ontology rule. It is not learned from an execution
trajectory because `zapier_tools` lists are unordered.

### 5.9 Add artifact fingerprints

The builder records:

- graph version;
- extractor version;
- tool count;
- training task count;
- training domains;
- workflow pattern count;
- tool-registry SHA-256;
- split-manifest SHA-256;
- semantic graph content SHA-256;
- creation timestamp.

The semantic content hash excludes `created_at` and the hash field itself, so
equivalent rebuilds have the same content hash.

---

## 6. Artifact variants

### 6.1 Default in-domain graph

Path:

```text
automationbench/artifacts/graph/capability-graph.json
```

Training domains:

```text
sales, marketing, operations, support, finance, hr
```

Current size:

- 2,145 nodes;
- 11,797 edges;
- 300 training tasks;
- 12 workflow patterns.

### 6.2 Cross-domain graph

Path:

```text
automationbench/artifacts/graph/cross-domain-capability-graph.json
```

Task-derived training domains:

```text
sales, marketing, operations
```

Current size:

- 2,145 nodes;
- 9,055 edges;
- 150 training tasks;
- all 549 structural tool schemas remain available.

The cross-domain artifact withholds support, finance, and HR task-derived
co-occurrence and motif support. It does not withhold platform schemas.

### 6.3 Split manifests

```text
automationbench/artifacts/graph/split-manifest.json
automationbench/artifacts/graph/cross-domain-source-split.json
```

These record exact task names and example IDs used by the deterministic split.

---

## 7. Rebuilding artifacts

Run commands from the `AutomationBench` directory.

### 7.1 Default graph

```bash
uv run python -m automationbench.graph.builder
```

This writes:

```text
automationbench/artifacts/graph/capability-graph.json
automationbench/artifacts/graph/split-manifest.json
```

### 7.2 Cross-domain graph

```bash
uv run python -m automationbench.graph.builder \
  --domains sales,marketing,operations \
  --graph-path automationbench/artifacts/graph/cross-domain-capability-graph.json \
  --split-path automationbench/artifacts/graph/cross-domain-source-split.json
```

### 7.3 Custom domain graph

```bash
uv run python -m automationbench.graph.builder \
  --domains sales,marketing \
  --graph-path /path/to/custom-capability-graph.json \
  --split-path /path/to/custom-split-manifest.json
```

Each selected domain must contain enough tasks for the configured 50/remaining
split.

Rebuild artifacts whenever:

- tools are added, removed, renamed, or re-documented;
- parameter schemas change;
- provider metadata changes;
- task definitions or training split inputs change;
- graph extraction logic or version changes.

---

## 8. Artifact loading and validation

Graph loading fails closed.

The runtime does not silently rebuild a missing graph. A missing artifact raises
`FileNotFoundError` with an explicit build command.

On load, the graph validates:

- unique node IDs;
- no dangling edge endpoints;
- content hash;
- exact tool-name agreement with the live registry;
- tool-registry fingerprint agreement.

This prevents an evaluation from silently using a stale or wrong artifact.

The default graph path can be overridden before process start:

```bash
export AUTOMATIONBENCH_GRAPH_PATH=/absolute/path/to/graph.json
```

The graph retriever is cached for the life of the process. Changing the
environment variable after the first grounding call does not replace the
already-loaded retriever.

---

## 9. Query and grounding process

Grounding combines lexical retrieval, typed graph expansion, empirical
association, motif matching, and role coverage.

### 9.1 Build retrieval text

The seven `SymbolicTask` fields are flattened with labels. Labels preserve some
role information in BM25 text even before structural scoring.

### 9.2 Match workflow requirements

Required stages:

- `unknowns` → `lookup`;
- `desired_effects` → `mutate`;
- notification terms → `notify`.

Required effect families are recognized from common morphological variants of:

- create/add/invite/publish/upload;
- archive/cancel/delete/remove;
- assign/change/convert/set/update.

Patterns qualify when:

- they contain all required stages;
- they overlap a required effect family, when one is identified.

At most five patterns are returned, ordered by support then name.

### 9.3 Select lexical anchors

BM25 searches tool names, descriptions, parameter names, and parameter
descriptions.

The retriever takes at most six initial anchors.

Anchor scores:

```text
rank 0: 100
rank 1: 92
rank 2: 84
...
```

### 9.4 Expand graph neighbors

For each anchor:

- same service: `+1`;
- same service-scoped entity: `+12`;
- co-occurring neighbor:

```text
+ 18 × edge weight
+ 3 × min(support, 5)
```

### 9.5 Apply service aliases and operation hints

Current service aliases include:

- email/inbox/mail → Gmail;
- spreadsheet/worksheet → Google Sheets;
- drive/file → Google Drive;
- CRM → Salesforce;
- channel → Slack;
- issue → Jira.

For an alias-matched service:

- up to two service-specific BM25 matches receive a minimum score of 115;
- service tools matching an explicitly mentioned operation receive a minimum
  score of 118.

### 9.6 Second co-occurrence expansion

The top 20 current candidates form a frontier.

Their co-occurrence neighbors receive:

```text
+ 10 × edge weight
+ 2 × min(support, 3)
```

### 9.7 Expand dataflow

Explicit `DATAFLOW_TO` neighbors receive:

```text
+ 8 × confidence
```

For generic value compatibility, producers and consumers sharing a value node
receive `+2.5`, but only when both tools are already candidates. This avoids
turning a generic service identifier into thousands of unrelated candidates.

### 9.8 Apply workflow-pattern support

For each matching pattern, an already-relevant tool receives:

```text
+ 4 × REALIZED_BY weight
```

Patterns refine existing candidates; they do not inject every tool ever
associated with a common pattern.

### 9.9 Apply explicit service and symbolic-role boosts

- explicitly named service: `+45`;
- lookup-capable tool when unknowns exist: `+6`;
- mutation-capable tool when desired effects exist: `+6`.

### 9.10 Select the bounded subgraph

Candidates are sorted by descending score and then tool name.

`top_k` is clamped to:

```text
1 ≤ top_k ≤ 20
```

The selected relations include:

- co-occurrence among selected tools;
- explicit dataflow among selected tools;
- lazy value-compatible dataflow among selected tools.

### 9.11 Report stage coverage

The result contains:

```json
{
  "coverage": {
    "required_stages": ["lookup", "mutate", "notify"],
    "covered_stages": ["lookup", "mutate", "notify"],
    "missing_stages": []
  }
}
```

Coverage describes stage presence, not proof that the complete benchmark task
will succeed.

---

## 10. Grounding result format

`ground_task` returns compact JSON with this shape:

```json
{
  "symbolic_task": {},
  "query": "goal: ... entities: ...",
  "anchors": [
    "salesforce_find_records"
  ],
  "tools": [
    {
      "name": "salesforce_contact_update",
      "description": "Update a Salesforce contact.",
      "parameters": {
        "properties": {},
        "required": []
      },
      "service": "salesforce",
      "entity": "contact",
      "operation": "update",
      "access": "write",
      "stages": ["mutate"],
      "score": 143.2,
      "reasons": [
        "supports_effect",
        "workflow_pattern:cross_service_lookup_then_update_then_notify"
      ]
    }
  ],
  "relations": [
    {
      "source": "salesforce_find_records",
      "target": "salesforce_contact_update",
      "kind": "DATAFLOW_TO",
      "confidence": 0.5,
      "provenance": "value_compatibility"
    }
  ],
  "workflow_patterns": [],
  "coverage": {},
  "plan_id": "...",
  "graph_version": "1.2.0"
}
```

Compact schemas retain:

- property names;
- inferred types;
- required fields;
- required-field descriptions, truncated to 180 characters;
- enums;
- defaults.

Optional-field descriptions are omitted from the compact result to reduce
context size.

---

## 11. Guarded execution

The graph agent exposes two tools:

```text
ground_task
execute_graph_tool
```

The model never receives all 549 executable functions directly.

### 11.1 Plan authorization

Each grounding call creates a random `plan_id`. The process stores:

```text
plan_id → allowed tool names
```

The plan registry:

- is protected by a lock;
- retains at most 10,000 plans;
- evicts the oldest plans first;
- is process-local and not persisted.

Executing a tool outside the plan fails and instructs the model to re-ground.

### 11.2 Service authorization

Execution checks `world.meta.allowed_services`.

If a tool belongs to a service not connected to the task's world, execution
returns a 401-style JSON error rather than mutating an unrelated empty service
state.

### 11.3 Argument validation

Arguments must be a JSON object encoded as a string.

Before dispatch:

1. decode JSON;
2. require an object;
3. validate against the full tool schema;
4. relax only nullable fields that map to Python defaults;
5. inject `world`;
6. call the registered tool.

### 11.4 Runtime truth and re-grounding

The graph suggests capabilities. Tool results remain authoritative.

The agent should re-ground when:

- an identifier lookup fails;
- observed state changes the problem;
- the current plan lacks a required capability;
- coverage reports a missing stage;
- a service is unavailable.

---

## 12. Benchmark integration

Use:

```bash
uv run auto-bench \
  --model <model> \
  --toolset graph_zapier
```

The runner registers only:

- `ground_task`;
- `execute_graph_tool`.

It does not expose the held-out task's `zapier_tools` list to the model.

### 12.1 In-domain evaluation

```bash
uv run auto-bench \
  --model <model> \
  --toolset graph_zapier \
  --dataset-split heldout
```

This uses the default all-domain graph unless
`AUTOMATIONBENCH_GRAPH_PATH` is set.

### 12.2 Balanced smoke test

```bash
uv run auto-bench \
  --model <model> \
  --toolset graph_zapier \
  --dataset-split heldout \
  --per-domain-examples 4
```

### 12.3 Cross-domain evaluation

```bash
AUTOMATIONBENCH_GRAPH_PATH="$PWD/automationbench/artifacts/graph/cross-domain-capability-graph.json" \
uv run auto-bench \
  --model <model> \
  --domains support,finance,hr \
  --toolset graph_zapier \
  --dataset-split heldout
```

The baseline comparison uses the same task names, model, endpoint, concurrency,
step cap, and sampling settings with:

```text
--toolset zapier
```

---

## 13. Leakage controls and provenance

### 13.1 Allowed structural inputs

The structural graph may use:

- registered tool names and descriptions;
- input schemas;
- provider metadata;
- `WorldState` service definitions;
- deterministic name rules.

These are treated as platform metadata.

### 13.2 Allowed training-derived inputs

Only declared graph-training rows may contribute:

- tool co-occurrence;
- workflow pattern support;
- pattern-to-tool support.

All such edges and nodes identify their provenance as training-derived or weak
supervision.

### 13.3 Forbidden held-out inputs

Graph generation must not inspect:

- held-out `zapier_tools`;
- held-out assertions;
- held-out expected end states.

`tests/test_graph.py` verifies that graph mode exposes only its two meta-tools
during a held-out rollout.

### 13.4 Important qualification

Training co-occurrence and patterns currently use benchmark-authored oracle
`zapier_tools`, not successful execution traces.

Therefore:

- they are valid development supervision under the declared split;
- they should not be described as learned production behavior;
- they may encode benchmark-author workflow assumptions;
- production evolution should use validated successful trajectories instead.

---

## 14. Current graph statistics

Default graph:

```text
Node kinds
  parameter: 696
  tool:      549
  entity:    439
  effect:    331
  service:    47
  value:      47
  operation:  20
  pattern:    12
  stage:       4
  total:   2,145
```

```text
Edge kinds
  CO_OCCURS_WITH:   5,266
  ACCEPTS:          2,534
  IMPLEMENTS_STAGE:   563
  BELONGS_TO:         549
  HAS_OPERATION:      549
  OPERATES_ON:        549
  REALIZED_BY:        479
  PRODUCES:           399
  MUTATES:            333
  ACCEPTS_VALUE:      318
  DATAFLOW_TO:        222
  HAS_STAGE:           34
  PRECEDES:             2
  total:           11,797
```

The current 300-task held-out retrieval diagnostic, using raw user prompts and
oracle tools only for offline scoring, produced:

```text
Graph mean oracle recall@12:          67.4%
BM25 mean oracle recall@12:           17.0%
Graph complete-plan recall@12:        15.3%
BM25 complete-plan recall@12:          0.0%
```

This is a retrieval diagnostic, not end-to-end task success.

---

## 15. Testing

Run graph tests:

```bash
uv run python -m pytest tests/test_graph.py -q
```

Run the complete suite:

```bash
uv run python -m pytest tests/ -q
```

Current graph tests cover:

- deterministic, balanced, disjoint splits;
- training-only graph construction;
- tool-registry metadata and fingerprints;
- accumulated parameter aliases;
- required graph edge kinds;
- sparse explicit dataflow;
- workflow-pattern support totals;
- service-scoped entity expansion;
- graph content tamper detection;
- representative multi-service retrieval;
- stage coverage and workflow pattern matching;
- explicit and lazy dataflow;
- plan authorization;
- argument validation and execution;
- disconnected-service rejection;
- fail-closed missing artifacts;
- absence of held-out oracle tool exposure.

---

## 16. Known limitations

### 16.1 Input schemas are stronger than output schemas

Input parameters are available as JSON Schema, but most tool outputs are JSON
encoded inside `str` return types. Output and identifier production are
therefore inferred conservatively.

The preferred future source is provider-native response schemas.

### 16.2 Name-based operation and entity inference is incomplete

Some provider names use camel case, inconsistent verbs, or resource/action
layouts that do not match the current rules. These tools may receive
`operation=other` or coarse entities.

Explicit capability metadata should eventually replace name parsing.

### 16.3 Parameter concepts are coarse

All `*_id` inputs currently share `identifier`, with service-scoped value nodes
providing only partial disambiguation.

Future versions should distinguish concepts such as:

- contact identifier;
- invoice identifier;
- message identifier;
- spreadsheet identifier.

### 16.4 Workflow motifs are coarse

Patterns summarize unordered oracle tool sets into stages and effect families.
They do not yet encode:

- branching;
- loops;
- retries;
- conditional guards;
- negative constraints;
- exact field-level dataflow;
- recovery paths.

### 16.5 Co-occurrence remains noisy

Co-occurrence is useful for recall but can favor common hub tools. It is not
currently PMI- or lift-normalized, and low-support edges remain present.

### 16.6 Retrieval weights are hand calibrated

The scoring constants are explicit and deterministic but not learned from a
calibration set.

Changes should be evaluated with held-out complete-plan recall and end-to-end
task success.

### 16.7 Plans are in-process

Plan authorization is not durable across restarts and is not bound to a
distributed session store.

### 16.8 Stage coverage is not semantic proof

A plan can contain lookup, mutation, and notification tools while still missing
the exact field, policy, or conditional capability required by the request.

---

## 17. Recommended evolution

The next graph versions should prioritize:

1. provider-native response schemas and field-level semantic types;
2. explicit capability metadata for service, entity, operation, effects, and
   permissions;
3. successful validated trajectories for empirical ordering;
4. condition and policy nodes;
5. normalized association measures for empirical edges;
6. calibrated retrieval weights;
7. complete-plan coverage based on required predicates, not only stages;
8. durable, rollout-bound plan authorization;
9. incremental empirical overlays separated from the structural graph.

The structural and empirical layers should remain distinguishable:

```text
structural fact
  schema / provider metadata / world model

inferred relation
  name rule / schema compatibility / ontology

observed relation
  validated successful trajectory

benchmark weak supervision
  graph-training oracle tool set
```

Every relationship should continue to carry provenance and confidence so future
retrieval can prefer facts over heuristics and validated behavior over raw
co-occurrence.
