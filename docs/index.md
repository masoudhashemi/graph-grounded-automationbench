---
layout: post
title: "Symbolize, Ground, Solve: A Graph-Grounded Architecture for Enterprise AI Agents"
date: 2026-07-25
author: Masoud Hashemi
description: "A neuro-symbolic architecture that maps natural-language enterprise tasks to a reusable capability graph, then solves them within a bounded action space."
---

<p class="lead">Using open-ended agents inside SaaS platforms is often overkill. Open-ended agents are useful when a solution cannot be defined in advance. SaaS platforms are different. Their APIs, tools, entities, schemas, permissions, and workflows already define what the system can do.</p>

A coding agent may need to think, ideate, design, plan, and implement a completely new solution. Its possible action space is almost infinite. Even a simple task such as searching for a file from a CLI can be solved in many different ways, with different commands, scripts, libraries, and intermediate steps.

A SaaS agent does not have the same problem. It must work through a bounded set of capabilities. If a platform already defines the valid APIs, tools, records, relations, and transitions, the agent architecture should use that structure instead of asking the model to rediscover it for every request.

<div class="thesis">
<strong>Problem formulation:</strong> Open-ended agents search for a solution in a mostly unbounded action space. SaaS agents operate in a bounded capability space. Making those capabilities explicit should improve performance, reduce token usage and latency, and make execution easier to validate.
</div>

<div class="comparison">
  <div class="comparison-card open">
    <h4>Open-ended environment</h4>
    <ul>
      <li>No predefined solution space</li>
      <li>Many valid designs and implementations</li>
      <li>Large and changing action space</li>
      <li>Reasoning is used to discover capabilities</li>
    </ul>
  </div>
  <div class="comparison-card bounded">
    <h4>SaaS environment</h4>
    <ul>
      <li>Registered APIs and tools</li>
      <li>Typed entities and schemas</li>
      <li>Known permissions and state transitions</li>
      <li>Reasoning can be bounded by capabilities</li>
    </ul>
  </div>
</div>

The proposed architecture represents the user's problem symbolically, maps that representation onto a reusable graph of SaaS capabilities, and lets the model solve the problem while grounded on a task-specific subgraph.

<div class="flow" role="img" aria-label="Symbolize, ground, and solve architecture">
  <div class="flow-step"><strong>User request</strong><small>Natural language</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Symbolize</strong><small>Goal, entities, constraints, desired effects</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Ground</strong><small>Map symbols to the capability graph</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Bound</strong><small>Extract the relevant subgraph</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Solve</strong><small>Plan, execute, and validate</small></div>
</div>

I call this approach **Symbolize, Ground, Solve**.

---

## 1. Why Open-Ended Agents Are Inefficient for Structured SaaS Applications

A generic agent can be given hundreds of tools and asked to determine what to do. This approach works for simple tasks, but it becomes inefficient as the capability space grows.

The model must repeatedly answer questions such as:

- Which application contains the required record?
- Which tool should be used?
- Which identifier is required?
- Which tool can produce that identifier?
- Which operation is valid in the current state?
- Is the user allowed to perform the operation?
- How can the final effect be verified?

When all tools are exposed directly, the model spends a large part of its context and reasoning budget searching for capabilities. It can also choose an unrelated tool, hallucinate parameters, or execute an incomplete workflow.

Enterprise SaaS applications are not fully open-ended environments. They usually have:

- typed APIs;
- relational entities;
- known fields and identifiers;
- repeated operations;
- permission boundaries;
- workflow states;
- predictable data dependencies.

These properties can be represented explicitly.

### A Neuro-Symbolic Formulation

The proposed architecture combines neural reasoning with symbolic and graph-based representations.

The responsibilities are divided as follows:

- **The LLM interprets language.** It identifies the user's goal, entities, relations, constraints, unknown values, desired effects, and success conditions.
- **The symbolic representation describes the problem.** It converts variable language into a structured task.
- **The capability graph describes the environment.** It contains the available tools, APIs, entities, operations, parameters, and relationships.
- **The grounded subgraph bounds the solution space.** It contains only the capabilities relevant to the current task.
- **The executor validates and performs actions.** It enforces tool membership, parameter schemas, permissions, and runtime conditions.

The graph does not replace the LLM. The LLM still performs semantic interpretation, parameter filling, and context-sensitive reasoning. The graph gives that reasoning a smaller and more explicit space in which to operate.

### Formal Model

The SaaS capability space can be represented as a typed, directed graph:

<div class="equation"><i>G</i> = (<i>V</i>, <i>E</i>, τ<sub>V</sub>, τ<sub>E</sub>)</div>

where:

- `V` contains services, tools, entities, operations, and parameter concepts;
- `E` contains service membership, entity relations, accepted inputs, produced outputs, valid transitions, and observed tool co-occurrence;
- τ<sub>V</sub> assigns a type to each node;
- τ<sub>E</sub> assigns a type to each edge.

The user request becomes a symbolic task `S` containing a goal, entities, relations, constraints, desired effects, unknowns, and success conditions. A grounding function retrieves a task-specific subgraph:

<div class="equation"><i>G</i><sub>S</sub> = Retrieve(<i>S</i>, <i>G</i>)</div>

The policy then operates over `Gₛ` instead of the complete capability registry:

<div class="equation"><i>a</i><sub>t</sub> ~ π(<i>a</i> | <i>S</i>, <i>G</i><sub>S</sub>, <i>o</i><sub>1</sub> ... <i>o</i><sub>t</sub>)</div>

This does not make planning free or fully deterministic. It reduces the candidate action space and makes invalid actions easier to reject structurally.

### Research Context

This proposal combines ideas that have appeared in several lines of agent research. These papers do not prove that the complete architecture described here is always better, but they provide evidence for its main components.

<table class="result-table">
  <thead>
    <tr>
      <th>Work</th>
      <th>Main contribution</th>
      <th>Connection to this architecture</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="https://arxiv.org/abs/2403.00839">ToolNet</a></td>
      <td>Organizes large tool libraries as weighted directed graphs learned from tool-use trajectories.</td>
      <td>Supports graph-based tool navigation and limiting each step to relevant neighboring tools.</td>
    </tr>
    <tr>
      <td><a href="https://arxiv.org/abs/2310.17796">ControlLLM</a></td>
      <td>Searches a prebuilt tool graph using a Thoughts-on-Graph planning process.</td>
      <td>Supports separating graph search and toolchain selection from execution.</td>
    </tr>
    <tr>
      <td><a href="https://arxiv.org/abs/2509.01560">In-N-Out</a></td>
      <td>Models parameter-level API dependencies and reports large gains over documentation-only retrieval.</td>
      <td>Supports representing when the output of one API can provide an input to another.</td>
    </tr>
    <tr>
      <td><a href="https://arxiv.org/abs/2603.01548">Graph-Based Self-Healing Tool Routing</a></td>
      <td>Uses a cost-weighted tool graph and deterministic rerouting when tools fail.</td>
      <td>Supports reserving LLM reasoning for cases where structural routing cannot find a valid path.</td>
    </tr>
  </tbody>
</table>

The important pattern across this work is that tool use becomes easier to manage when dependencies are represented explicitly. My formulation adds a symbolic problem layer before graph retrieval:

<div class="flow" role="img" aria-label="Research synthesis">
  <div class="flow-step"><strong>Language reasoning</strong><small>Interpret an ambiguous request</small></div>
  <span class="flow-arrow">+</span>
  <div class="flow-step"><strong>Symbolic problem</strong><small>State what must become true</small></div>
  <span class="flow-arrow">+</span>
  <div class="flow-step"><strong>Capability graph</strong><small>State what actions are possible</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Bounded execution</strong><small>Act and validate within the graph</small></div>
</div>

Agent skills fit naturally into this formulation. A skill can be treated as a reusable graph fragment with activation conditions, typed inputs and outputs, and a validated trajectory. The agent selects and instantiates the fragment instead of generating an entire procedure from scratch.

---

## 2. Symbolize, Ground, Solve

### Phase 1: Symbolize

The first phase converts a natural-language request into a symbolic task representation.

For example:

> "Jordan Lee emailed us with a new phone number. Find the email and update her contact in Salesforce."

can be represented as:

```json
{
  "goal": "Update Jordan Lee's Salesforce phone number using her email",
  "entities": [
    "Jordan Lee: contact",
    "email from Jordan Lee",
    "Salesforce contact record"
  ],
  "relations": [
    "email sender matches Salesforce contact",
    "phone number belongs to contact"
  ],
  "constraints": [
    "use the value contained in Jordan Lee's email",
    "update only the matching Salesforce contact"
  ],
  "desired_effects": [
    "Salesforce phone field contains the new phone number"
  ],
  "unknowns": [
    "email message",
    "new phone number",
    "Salesforce contact identifier"
  ],
  "success_conditions": [
    "the matching Salesforce contact has the new phone number"
  ]
}
```

This representation is not the execution plan. It describes what must become true.

### Phase 2: Ground

The second phase maps the symbols onto a reusable capability graph.

The graph can contain several node types:

- services, such as Gmail and Salesforce;
- tools, such as `gmail_find_email`;
- entities, such as email messages and contacts;
- operations, such as find, query, create, and update;
- parameters, such as `contact_id`, `email`, and `phone`.

It can also contain several edge types:

- a tool belongs to a service;
- a tool operates on an entity;
- a tool performs an operation;
- a tool accepts a parameter type;
- one tool frequently appears with another tool;
- the output of one capability can satisfy the input of another.

For the example above, grounding should retrieve a subgraph containing capabilities such as:

<div class="flow" role="img" aria-label="Grounded tool sequence">
  <div class="flow-step"><strong>gmail_find_email</strong><small>Find the source message</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>salesforce_find_records</strong><small>Resolve the contact ID</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>salesforce_contact_update</strong><small>Write the new value</small></div>
</div>

The full graph may contain hundreds of tools. The model receives only the bounded candidate subgraph.

### Phase 3: Solve

The model now solves the symbolic problem using the grounded capabilities.

A possible execution is:

1. Search Gmail for Jordan Lee's email.
2. Extract the new phone number.
3. Find Jordan Lee's Salesforce contact.
4. Update the phone field.
5. Verify that the final record contains the expected value.

The executor permits only tools included in the grounded plan and validates their arguments against registered schemas.

If a tool fails or returns an unexpected result, the model can revise the symbolic task and ground it again.

---

## 3. Additional Examples

### Example 1: Create a sales follow-up

User request:

> "The Acme opportunity moved to proposal stage. Create a follow-up task for the account owner and notify the sales channel."

Symbolic task:

```text
Goal: CreateFollowUpAndNotify
Entities: Acme opportunity, account owner, sales channel
Relations: opportunity belongs to account; account has owner
Constraints: opportunity stage must be Proposal
Desired effects: follow-up task exists; notification is posted
Unknowns: opportunity ID, owner ID, channel ID
```

Grounded capabilities:

<div class="flow" role="img" aria-label="Sales follow-up capability sequence">
  <div class="flow-step"><strong>Find opportunity</strong><small>Resolve the opportunity and account</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Resolve owner</strong><small>Find the responsible user</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Create task</strong><small>Schedule the follow-up</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Notify channel</strong><small>Post the update</small></div>
</div>

### Example 2: Route a customer issue

User request:

> "Find urgent Jira issues reported by enterprise customers and send a summary to the support channel."

Symbolic task:

```text
Goal: SummarizeUrgentEnterpriseIssues
Entities: Jira issues, customers, support channel
Relations: issue reported by customer; customer has account tier
Constraints: priority is urgent; account tier is enterprise
Desired effect: one support-channel summary is posted
Unknowns: matching issues, customer tiers, channel ID
```

The same graph nodes can support many related requests:

- summarize urgent issues;
- assign urgent issues;
- notify account owners;
- create escalation tasks;
- update issue labels.

This is the main reuse opportunity. The natural-language requests are numerous, but the underlying capability patterns repeat.

### Example 3: Reconcile a spreadsheet with CRM records

User request:

> "Compare the approved leads spreadsheet with Salesforce and create any missing leads."

The symbolic problem contains:

- a source collection in Google Sheets;
- a target collection in Salesforce;
- an identity relation based on email or another key;
- an exclusion condition for existing records;
- a desired effect for each missing record.

The graph can connect:

<div class="flow" role="img" aria-label="Spreadsheet reconciliation capability sequence">
  <div class="flow-step"><strong>Read rows</strong><small>Load approved leads</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Find leads</strong><small>Match existing CRM records</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Create missing</strong><small>Insert unmatched leads</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Verify</strong><small>Confirm final CRM state</small></div>
</div>

---

## 4. Applying the Idea to AutomationBench

### 4.1 What is AutomationBench?

[AutomationBench](https://github.com/zapier/AutomationBench), introduced in its
[benchmark paper](https://arxiv.org/abs/2604.18934), evaluates AI agents on realistic business workflows.

It provides simulated environments for 47 SaaS services and evaluates whether an agent leaves those environments in the correct final state.

The public benchmark contains:

- 600 scored tasks across sales, marketing, operations, support, finance, and HR;
- 200 additional simple tasks;
- 549 Zapier-style callable tools;
- 757 REST-style API endpoints;
- initialized world state for each task;
- programmatic assertions over the final state;
- strict pass/fail and partial-credit metrics.

An example task may require the agent to:

- read an email;
- extract an updated value;
- find a related CRM record;
- update the record;
- send a notification;
- satisfy several final-state assertions.

This makes AutomationBench useful for testing graph-grounded agents. The environment has high request diversity, but its capabilities are structured and reusable.

### 4.2 The existing baseline

The existing Zapier tool mode exposes two meta-tools:

- `search_tools`, which uses BM25 retrieval over the tool registry;
- `execute_tool`, which executes a selected tool.

The model repeatedly searches for tools using natural-language keywords. Search results include descriptions and parameter schemas.

This is a strong and practical baseline, but each search is independent. It does not explicitly model:

- which tools operate on the same entity;
- which tools belong to the same service;
- which operations commonly appear together;
- how a symbolic goal maps to a reusable workflow structure.

### 4.3 The graph-grounded implementation

The graph-grounded version adds a `SymbolicTask` representation and two meta-tools:

- `ground_task`, which maps the symbolic task to a bounded capability subgraph;
- `execute_graph_tool`, which executes only tools included in the grounded plan.

The capability graph contains:

- tool nodes;
- service nodes;
- entity nodes;
- operation nodes;
- parameter concept nodes;
- typed schema edges;
- weighted tool co-occurrence edges learned from training tasks.

At runtime, grounding combines:

- lexical anchors;
- service aliases;
- matching entities and operations;
- graph-neighbor expansion;
- weighted training co-occurrence.

The result includes a plan identifier, selected tools, compact schemas, graph relations, and the original symbolic task.

<div class="flow" role="img" aria-label="AutomationBench graph-grounded execution">
  <div class="flow-step"><strong>Benchmark task</strong><small>Natural-language workflow request</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>SymbolicTask</strong><small>Typed problem representation</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>ground_task</strong><small>Retrieve a bounded subgraph</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>execute_graph_tool</strong><small>Validate and run selected tools</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Assertions</strong><small>Check the final environment state</small></div>
</div>

The implementation is available in
[Graph-Grounded AutomationBench](https://github.com/masoudhashemi/graph-grounded-automationbench).

---

## 5. Experiment

I ran two pilot comparisons using the same model and execution environment.

### Common configuration

- Model: `qwen/qwen3.5-9b:exacto`
- API: OpenRouter Chat Completions
- Maximum steps: 50
- Concurrency: 6
- Rollouts: one per task and condition
- Baseline: existing AutomationBench Zapier/BM25 agent
- Treatment: symbolic graph-grounded agent
- Evaluation data: deterministic held-out tasks

The model, task prompts, underlying tool implementations, and tool-call recovery logic were held constant.

### Experiment 1: In-domain evaluation

The graph used task-derived co-occurrence edges from 300 training tasks:

- 50 sales tasks;
- 50 marketing tasks;
- 50 operations tasks;
- 50 support tasks;
- 50 finance tasks;
- 50 HR tasks.

It was evaluated on 24 different held-out tasks, with four tasks from each of the same six domains.

The resulting graph contained:

- 1,750 nodes;
- 9,446 edges.

### Experiment 2: Cross-domain evaluation

The cross-domain graph used task-derived co-occurrence edges only from:

- sales;
- marketing;
- operations.

It was then evaluated on held-out tasks from:

- support;
- finance;
- HR.

The cross-domain graph used 150 training tasks and contained:

- 1,750 nodes;
- 6,858 edges.

All registered tool schemas remained available as platform metadata. The withheld information was target-domain task co-occurrence.

This experiment asks a different question:

> Can the symbolic and structural graph representation remain useful when the graph has not observed task trajectories from the evaluation domains?

---

## 6. Results

<div class="result-highlights">
  <div class="result-highlight"><strong>-67%</strong><span>in-domain input tokens</span></div>
  <div class="result-highlight"><strong>+5.18 pp</strong><span>in-domain partial credit</span></div>
  <div class="result-highlight"><strong>-53%</strong><span>cross-domain input tokens</span></div>
  <div class="result-highlight"><strong>+13.78 pp</strong><span>cross-domain partial credit</span></div>
</div>

### 6.1 In-Domain Results

<div class="chart">
  <h4>In-domain resource usage</h4>
  <div class="chart-row">
    <span class="chart-label">Baseline tokens</span>
    <div class="bar-track"><div class="bar baseline" style="width:100%"></div></div>
    <span class="chart-value">19.47M</span>
  </div>
  <div class="chart-row">
    <span class="chart-label">Graph tokens</span>
    <div class="bar-track"><div class="bar graph" style="width:32.94%"></div></div>
    <span class="chart-value">6.41M</span>
  </div>
  <div class="chart-row">
    <span class="chart-label">Baseline time</span>
    <div class="bar-track"><div class="bar baseline" style="width:100%"></div></div>
    <span class="chart-value">8,044 s</span>
  </div>
  <div class="chart-row">
    <span class="chart-label">Graph time</span>
    <div class="bar-track"><div class="bar graph" style="width:40.78%"></div></div>
    <span class="chart-value">3,280 s</span>
  </div>
</div>

<table class="result-table">
  <thead>
    <tr>
      <th>Metric</th>
      <th>Baseline</th>
      <th>Graph-grounded</th>
      <th>Difference</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Strict pass rate</td><td>0%</td><td>8.33%</td><td class="good">+8.33 pp</td></tr>
    <tr><td>Mean partial credit</td><td>16.61%</td><td>21.79%</td><td class="good">+5.18 pp</td></tr>
    <tr><td>Input tokens</td><td>19,473,274</td><td>6,414,803</td><td class="good">-67.06%</td></tr>
    <tr><td>Tool calls</td><td>767</td><td>532</td><td class="good">-235</td></tr>
    <tr><td>Model calls</td><td>455</td><td>371</td><td class="good">-84</td></tr>
    <tr><td>Accumulated model time</td><td>8,044 s</td><td>3,280 s</td><td class="good">-59.23%</td></tr>
  </tbody>
</table>

The graph-grounded agent completed two tasks that the baseline did not:

- `finance.commission_calculation`;
- `marketing.facebook_photo_highlight`.

### 6.2 Cross-Domain Results

<div class="chart">
  <h4>Cross-domain resource usage</h4>
  <div class="chart-row">
    <span class="chart-label">Baseline tokens</span>
    <div class="bar-track"><div class="bar baseline" style="width:100%"></div></div>
    <span class="chart-value">8.35M</span>
  </div>
  <div class="chart-row">
    <span class="chart-label">Graph tokens</span>
    <div class="bar-track"><div class="bar graph" style="width:47.37%"></div></div>
    <span class="chart-value">3.96M</span>
  </div>
  <div class="chart-row">
    <span class="chart-label">Baseline time</span>
    <div class="bar-track"><div class="bar baseline" style="width:100%"></div></div>
    <span class="chart-value">2,828 s</span>
  </div>
  <div class="chart-row">
    <span class="chart-label">Graph time</span>
    <div class="bar-track"><div class="bar graph" style="width:66.30%"></div></div>
    <span class="chart-value">1,875 s</span>
  </div>
</div>

<table class="result-table">
  <thead>
    <tr>
      <th>Metric</th>
      <th>Baseline</th>
      <th>Graph-grounded</th>
      <th>Difference</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Strict pass rate</td><td>0%</td><td>8.33%</td><td class="good">+8.33 pp</td></tr>
    <tr><td>Mean partial credit</td><td>11.65%</td><td>25.43%</td><td class="good">+13.78 pp</td></tr>
    <tr><td>Input tokens</td><td>8,352,843</td><td>3,956,981</td><td class="good">-52.63%</td></tr>
    <tr><td>Tool calls</td><td>368</td><td>453</td><td class="cost">+85</td></tr>
    <tr><td>Model calls</td><td>218</td><td>265</td><td class="cost">+47</td></tr>
    <tr><td>Accumulated model time</td><td>2,828 s</td><td>1,875 s</td><td class="good">-33.71%</td></tr>
  </tbody>
</table>

The cross-domain graph completed `finance.commission_calculation`, which the baseline did not.

### 6.3 Updating the Graph Over Time

The capability graph does not need to remain static. As users complete tasks with the agent, successful and validated trajectories can be used to update tool co-occurrence, ordering, aliases, and data-flow edges.

<div class="flow" role="img" aria-label="Continuous capability graph improvement">
  <div class="flow-step"><strong>New requests</strong><small>Users introduce new domains and workflows</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Validated execution</strong><small>Keep successful, policy-compliant trajectories</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Graph update</strong><small>Add or reweight capability relations</small></div>
  <span class="flow-arrow">→</span>
  <div class="flow-step"><strong>Better grounding</strong><small>Retrieve stronger subgraphs for later requests</small></div>
</div>

This provides a practical way to expand beyond the original graph domains. When users start using the agent for a new domain, the system can initially rely on stable tool schemas and general structural relations. As more validated tasks are completed, the graph accumulates domain-specific knowledge. Keeping these relations current can help preserve performance and efficiency as the SaaS environment and its usage patterns evolve.

The cross-domain experiment is an early version of this situation. The graph had no task-derived co-occurrence from support, finance, or HR, but it still improved partial credit and reduced tokens and model time. In a deployed system, validated usage from those domains could then be incorporated into later graph versions.

This update process should not learn from every attempted trajectory. Failed executions, policy violations, and unverified outputs should not strengthen graph edges. Updates should be based on successful outcomes and should retain schema, permission, and safety constraints.

### 6.4 What Do These Results Suggest?

The strongest result is efficiency.

The graph-grounded architecture reduced input-token use by 67% in the in-domain experiment and 53% in the cross-domain experiment. It also reduced accumulated model time in both conditions.

The likely reason is that the baseline repeatedly retrieves and carries large independent tool descriptions. The graph-grounded system first creates a structured problem representation, then retrieves a bounded capability set.

Strict completion also improved, but the absolute pass rate remains low. These are difficult multi-step tasks for a 9B model.

The cross-domain result is especially interesting. The graph had not learned task co-occurrence from support, finance, or HR, but it still retained useful grounding behavior. This suggests that part of the benefit comes from reusable symbolic and structural relationships, not only memorized task combinations.

However, the cross-domain agent used more tool and model calls than the baseline. It reduced tokens and time, but it performed more steps. This may indicate less confident traversal when domain-specific co-occurrence edges are missing.

<div class="note">
<strong>MVP scope:</strong> This is intentionally a simple implementation of the idea, not an optimal graph-grounded architecture. The goal was to test whether even a basic symbolic representation, capability graph, and guarded executor could create a meaningful improvement. The substantial reductions in tokens and model time, together with better task completion and partial credit, suggest that the idea is useful before applying more advanced graph construction, retrieval, planning, or training methods.
</div>

---

## 7. Conclusion

The main idea is simple:

> Symbolize the request, ground it in a reusable capability graph, and solve it within the resulting bounded space.

Enterprise requests may be linguistically diverse, but they often reuse the same entities, operations, dependencies, and workflows.

A symbolic task representation describes what must become true. A capability graph describes what the environment makes possible. Grounding connects the two.

The AutomationBench pilot provides early evidence that this architecture can improve both task progress and efficiency, even when evaluated on task domains that were not used to learn graph co-occurrence.

The graph can then improve with use. Validated trajectories from new workflows and domains can update its relations, allowing the system to accumulate capability knowledge without asking the model to rediscover the whole environment for every request.

Even this MVP produced substantial measured improvements. That is a strong reason to continue toward a more complete implementation and a larger evaluation.

---

## References

1. Liu et al. [ToolNet: Connecting Large Language Models with Massive Tools via Tool Graph](https://arxiv.org/abs/2403.00839), 2024.
2. Liu et al. [ControlLLM: Augment Language Models with Tools by Searching on Graphs](https://arxiv.org/abs/2310.17796), ECCV 2024.
3. Lee et al. [In-N-Out: A Parameter-Level API Graph Dataset for Tool Agents](https://arxiv.org/abs/2509.01560), 2025.
4. [Graph-Based Self-Healing Tool Routing for Cost-Efficient LLM Agents](https://arxiv.org/abs/2603.01548), preprint, 2026.
5. Zapier. [AutomationBench: A Benchmark for AI Agents on Realistic Business Workflows](https://arxiv.org/abs/2604.18934), 2026.
