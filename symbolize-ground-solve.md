---
layout: post
title: "Symbolize, Ground, Solve: A Graph-Grounded Architecture for Enterprise AI Agents"
date: 2026-07-25
author: Masoud Hashemi
description: "A neuro-symbolic architecture that maps natural-language enterprise tasks to a reusable capability graph, then solves them within a bounded action space."
permalink: /symbolize-ground-solve/
---

## Executive Summary

Many enterprise AI agent use cases involve a small number of structured SaaS applications such as Salesforce, Jira, Gmail, Slack, Google Sheets, and HubSpot.

Users can express requests in many different ways:

- "Update Jordan's phone number using the email she sent."
- "Jordan gave us a new phone number. Please change it in the CRM."
- "Find Jordan's latest contact details and update her customer record."

The language is different, but the underlying problem is almost the same:

- find the person;
- find the message;
- extract the new value;
- find the corresponding CRM record;
- update the correct field;
- verify the result.

This creates an important asymmetry:

> Enterprise requests have high linguistic diversity, but comparatively low problem and capability diversity.

Instead of asking an LLM to rediscover the available tools and their dependencies for every request, we can represent the problem symbolically, map it to a reusable capability graph, and solve it while grounded on the relevant part of that graph.

The architecture can be summarized as:

```text
Natural-language request
        |
        v
Symbolic task representation
(goals, entities, relations, constraints, desired effects)
        |
        v
Map symbols onto a reusable capability graph
(tools, APIs, tables, schemas, dependencies, policies)
        |
        v
Extract a task-specific subgraph
        |
        v
Plan and execute within the subgraph
        |
        v
Validate the result and replan if needed
```

I call this approach **Symbolize, Ground, Solve**.

---

## 1. The Idea

### 1.1 Why open-ended agents are inefficient for structured SaaS applications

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

### 1.2 A neuro-symbolic formulation

The proposed architecture combines neural reasoning with symbolic and graph-based representations.

The responsibilities are divided as follows:

- **The LLM interprets language.** It identifies the user's goal, entities, relations, constraints, unknown values, desired effects, and success conditions.
- **The symbolic representation describes the problem.** It converts variable language into a structured task.
- **The capability graph describes the environment.** It contains the available tools, APIs, entities, operations, parameters, and relationships.
- **The grounded subgraph bounds the solution space.** It contains only the capabilities relevant to the current task.
- **The executor validates and performs actions.** It enforces tool membership, parameter schemas, permissions, and runtime conditions.

The graph does not replace the LLM. The LLM still performs semantic interpretation, parameter filling, and context-sensitive reasoning. The graph gives that reasoning a smaller and more explicit space in which to operate.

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

```text
gmail_find_email
        |
        v
salesforce_find_records
        |
        v
salesforce_contact_update
```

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

```text
Find Opportunity
      |
      +--> Resolve Account Owner
      |          |
      |          v
      +--> Create Follow-Up Task
                 |
                 v
          Post Slack Message
```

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

```text
Read Spreadsheet Rows
        |
        v
Find Salesforce Leads
        |
        v
Create Missing Leads
        |
        v
Verify Created Records
```

---

## 4. Applying the Idea to AutomationBench

### 4.1 What is AutomationBench?

[AutomationBench](https://github.com/zapier/AutomationBench) is a benchmark for evaluating AI agents on realistic business workflows.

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

### 6.1 In-domain results

The baseline produced:

- strict pass rate: 0%;
- mean partial credit: 16.61%;
- input tokens: 19,473,274;
- tool calls: 767;
- model calls: 455;
- accumulated model time: 8,044 seconds.

The graph-grounded system produced:

- strict pass rate: 8.33%;
- mean partial credit: 21.79%;
- input tokens: 6,414,803;
- tool calls: 532;
- model calls: 371;
- accumulated model time: 3,280 seconds.

The differences were:

- strict pass rate: +8.33 percentage points;
- mean partial credit: +5.18 percentage points;
- input tokens: -67.06%;
- tool calls: -235;
- model calls: -84;
- accumulated model time: -59.23%.

The graph-grounded agent completed two tasks that the baseline did not:

- `finance.commission_calculation`;
- `marketing.facebook_photo_highlight`.

### 6.2 Cross-domain results

On the 12 support, finance, and HR tasks, the baseline produced:

- strict pass rate: 0%;
- mean partial credit: 11.65%;
- input tokens: 8,352,843;
- tool calls: 368;
- model calls: 218;
- accumulated model time: 2,828 seconds.

The cross-domain graph produced:

- strict pass rate: 8.33%;
- mean partial credit: 25.43%;
- input tokens: 3,956,981;
- tool calls: 453;
- model calls: 265;
- accumulated model time: 1,875 seconds.

The differences were:

- strict pass rate: +8.33 percentage points;
- mean partial credit: +13.78 percentage points;
- input tokens: -52.63%;
- tool calls: +85;
- model calls: +47;
- accumulated model time: -33.71%.

The cross-domain graph completed `finance.commission_calculation`, which the baseline did not.

### 6.3 What do these results suggest?

The strongest result is efficiency.

The graph-grounded architecture reduced input-token use by 67% in the in-domain experiment and 53% in the cross-domain experiment. It also reduced accumulated model time in both conditions.

The likely reason is that the baseline repeatedly retrieves and carries large independent tool descriptions. The graph-grounded system first creates a structured problem representation, then retrieves a bounded capability set.

Strict completion also improved, but the absolute pass rate remains low. These are difficult multi-step tasks for a 9B model.

The cross-domain result is especially interesting. The graph had not learned task co-occurrence from support, finance, or HR, but it still retained useful grounding behavior. This suggests that part of the benefit comes from reusable symbolic and structural relationships, not only memorized task combinations.

However, the cross-domain agent used more tool and model calls than the baseline. It reduced tokens and time, but it performed more steps. This may indicate less confident traversal when domain-specific co-occurrence edges are missing.

---

## 7. Limitations

This is a pilot experiment, not a final statistical conclusion.

Important limitations include:

1. Only one rollout was performed per task.
2. The in-domain sample contained 24 tasks.
3. The cross-domain sample contained 12 tasks.
4. OpenRouter routing and model generation are stochastic.
5. The baseline passed no task, which makes strict pass-rate comparison coarse.
6. Symbolic formulation and graph retrieval are combined in the treatment.
7. The benchmark uses simulated SaaS applications.
8. The public benchmark is a development benchmark.

A stronger experiment should use:

- all held-out tasks;
- at least three rollouts per task;
- paired statistical analysis;
- a separate symbolic-only baseline;
- graph ablations;
- a private or independent evaluation set.

---

## 8. Conclusion

The main idea is simple:

> Symbolize the request, ground it in a reusable capability graph, and solve it within the resulting bounded space.

Enterprise requests may be linguistically diverse, but they often reuse the same entities, operations, dependencies, and workflows.

A symbolic task representation describes what must become true. A capability graph describes what the environment makes possible. Grounding connects the two.

The AutomationBench pilot provides early evidence that this architecture can improve both task progress and efficiency, even when evaluated on task domains that were not used to learn graph co-occurrence.

The results are not yet conclusive, but they are strong enough to justify a larger and more controlled experiment.
