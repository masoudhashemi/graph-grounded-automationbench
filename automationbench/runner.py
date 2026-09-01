# Copyright 2026 Zapier, Inc.
# SPDX-License-Identifier: MIT

"""AutomationBench environment based on verifiers StatefulToolEnv."""

from __future__ import annotations

import copy
import inspect
import json
import time
from typing import Any, Callable, cast

import verifiers as vf
from datasets import Dataset
from pydantic import TypeAdapter
from verifiers.types import AssistantMessage, ToolMessage

from automationbench.schema.world import WorldState
from automationbench.task_contract import TASK_CONTRACT_SCHEMA, task_contract_sha256
from automationbench.tools import ALL_TOOLS
from automationbench.tools.api import API_TOOLS


_GRAPH_SYSTEM_SUFFIX = (
    "\n\nGRAPH TOOL PROTOCOL: Call ground_task first and use only exact tool names it returns. "
    "Never invent a tool name. If the current plan lacks a required capability, call "
    "expand_graph_plan with the same plan_id and a focused request, then use an exact added tool "
    "name. Grounding and plan expansion are not completion; perform every requested action."
)

_GRAPH_DIRECT_SUFFIX = (
    "\n\nYou have been given tools pre-selected for this task. "
    "Use them directly by calling them with the correct arguments. "
    "If you need a tool that is not available, use search_tools to discover it, "
    "then call it via execute_tool. Prefer the direct tools when possible."
)
_MESSAGE_ADAPTER = TypeAdapter(vf.Messages)


def _append_system_suffix(prompt: list[Any], suffix: str, marker: str) -> vf.Messages:
    """Append a suffix to the system message in the prompt."""
    updated = copy.deepcopy(prompt)
    for index, message in enumerate(updated):
        if isinstance(message, dict) and message.get("role") == "system":
            content = str(message.get("content", ""))
            if marker not in content:
                message["content"] = content + suffix
            break
        if isinstance(message, vf.SystemMessage):
            content = message.content if isinstance(message.content, str) else ""
            if marker not in content:
                updated[index] = message.model_copy(
                    update={"content": content + suffix}
                )
            break
    else:
        updated.insert(0, {"role": "system", "content": suffix.strip()})
    return _MESSAGE_ADAPTER.validate_python(updated)


def _append_graph_system_prompt(prompt: list[Any]) -> vf.Messages:
    updated = copy.deepcopy(prompt)
    for index, message in enumerate(updated):
        if isinstance(message, dict) and message.get("role") == "system":
            content = str(message.get("content", ""))
            if "GRAPH TOOL PROTOCOL:" not in content:
                message["content"] = content + _GRAPH_SYSTEM_SUFFIX
            break
        if isinstance(message, vf.SystemMessage):
            content = message.content if isinstance(message.content, str) else ""
            if "GRAPH TOOL PROTOCOL:" not in content:
                updated[index] = message.model_copy(
                    update={"content": content + _GRAPH_SYSTEM_SUFFIX}
                )
            break
    else:
        updated.insert(0, {"role": "system", "content": _GRAPH_SYSTEM_SUFFIX.strip()})
    return _MESSAGE_ADAPTER.validate_python(updated)


def strip_none_values(obj):
    """
    Recursively strip None values from nested dicts and lists.

    HuggingFace Dataset normalizes schemas across rows, adding all possible keys
    and setting missing values to None. This breaks Pydantic's default_factory
    since None is passed instead of the field being omitted.
    """
    if isinstance(obj, dict):
        return {k: strip_none_values(v) for k, v in obj.items() if v is not None}
    elif isinstance(obj, list):
        return [strip_none_values(item) for item in obj if item is not None]
    else:
        return obj


# Service field names on WorldState, longest first so prefix matching prefers
# "google_sheets" over a hypothetical "google".
_SERVICE_FIELDS = sorted(
    (str(f) for f in WorldState.model_fields if f != "meta"), key=len, reverse=True
)


def _service_for_name(name: str) -> str | None:
    """Map an assertion type or tool name to its WorldState service field."""
    for field in _SERVICE_FIELDS:
        field = str(field)
        if name == field or name.startswith(field + "_"):
            return field
    return None


def compute_allowed_services(
    initial_state: dict, assertions: list[dict], zapier_tools: list[str]
) -> list[str]:
    """Derive the set of services a task's world is subscribed to.

    A service is in-scope when the task seeds it (key present in initial_state,
    even if empty — presence signals intent), asserts on it, or grants one of its
    Zapier tools. api_fetch rejects calls to out-of-scope services with a
    credentials error, closing the silent-diversion hole where writes to an
    unrelated vendor (e.g. Xero in a Wave-only world) succeeded into untracked
    state.
    """
    allowed: set[str] = set()
    for key in initial_state:
        if key != "meta" and key in WorldState.model_fields:
            allowed.add(key)
    for a in assertions or []:
        service = _service_for_name(str(a.get("type", "")))
        if service:
            allowed.add(service)
    for tool_name in zapier_tools or []:
        service = _service_for_name(tool_name)
        if service:
            allowed.add(service)
    return sorted(allowed)


class AutomationBenchEnv(vf.StatefulToolEnv):
    """
    StatefulToolEnv for AutomationBench tasks.

    Each task provides:
    - prompt: The trigger message (e.g., email notification)
    - info.initial_state: WorldState dict to initialize from
    - info.zapier_tools: List of Zapier tool names available for this task (used with toolset=limited_zapier)
    - info.invariants: List of invariant checks for verification
    """

    def __init__(
        self,
        dataset: Dataset,
        rubric: vf.Rubric,
        tools: list[Callable] | None = None,
        max_turns: int = 25,
        allow_all_tools: bool = False,  # Enforce per-task tool restrictions
        toolset: str = "zapier",
        use_meta_tools: bool | None = None,  # None = infer from toolset
        search_top_k: int | None = None,  # Hard cap on search_tools top_k (None = no cap)
        graph_system_prompt: bool = True,
        **kwargs,
    ):
        # Initialize parent with empty tools (we'll add them with args_to_skip)
        super().__init__(
            dataset=dataset,
            rubric=rubric,
            tools=[],
            max_turns=max_turns,
            **kwargs,
        )

        # Store flags
        self.allow_all_tools = allow_all_tools
        self.toolset = toolset
        self.graph_system_prompt = graph_system_prompt
        # Meta-tools are used by discovery-oriented Zapier toolsets.
        if use_meta_tools is None:
            self.use_meta_tools = toolset == "zapier"
        else:
            self.use_meta_tools = use_meta_tools and toolset not in (
                "api",
                "limited_zapier",
                "graph_zapier",
                "graph_direct",
                "graph_guided",
                "trajectory_guided",
                "recipe_guided",
                "recipe_compact",
                "graph_orchestrated",
                "graph_constrained",
            )

        if toolset == "graph_zapier":
            from automationbench.graph.meta import (
                expand_graph_plan,
                execute_graph_tool,
                ground_task,
            )

            self.add_tool(ground_task)
            self.add_tool(expand_graph_plan)
            self.add_tool(execute_graph_tool, args_to_skip=["world"])
        elif toolset == "graph_direct":
            # Register all Zapier tools (graph retrieval filters per-task in setup_state)
            # plus search_tools + execute_tool as fallback for tools the graph misses.
            from automationbench.tools.zapier.meta import execute_tool, search_tools

            for tool in ALL_TOOLS:
                sig = inspect.signature(tool)
                args_to_skip = ["world"] if "world" in sig.parameters else []
                self.add_tool(tool, args_to_skip=args_to_skip)
            self.add_tool(search_tools)
            self.add_tool(execute_tool, args_to_skip=["world"])
        elif self.use_meta_tools:
            from automationbench.tools.zapier.meta import (
                execute_tool,
                make_search_tools,
                search_tools,
            )

            # Register only the 2 meta-tools for tool discovery
            actual_search = (
                make_search_tools(max_top_k=search_top_k)
                if search_top_k is not None
                else search_tools
            )
            self.add_tool(actual_search)
            self.add_tool(execute_tool, args_to_skip=["world"])
        elif toolset in ("graph_guided", "trajectory_guided", "recipe_guided", "recipe_compact", "graph_orchestrated", "graph_constrained"):
            # Same tools as api; guidance injected in setup_state
            for tool in API_TOOLS:
                sig = inspect.signature(tool)
                args_to_skip = ["world"] if "world" in sig.parameters else []
                self.add_tool(tool, args_to_skip=args_to_skip)
        else:
            # Register tools based on toolset selection
            tool_list = (
                API_TOOLS if toolset == "api" else ALL_TOOLS
            )  # limited_zapier also uses ALL_TOOLS (filtered per-task in setup_state)
            for tool in tool_list:
                # Auto-detect args_to_skip: skip 'world' only if the function accepts it
                sig = inspect.signature(tool)
                args_to_skip = ["world"] if "world" in sig.parameters else []
                self.add_tool(tool, args_to_skip=args_to_skip)

        # Add any additional custom tools
        if tools:
            for tool in tools:
                self.add_tool(tool)

        # Store full tool registry for per-task filtering
        self._all_tool_defs = list(self.tool_defs)

    @property
    def _all_oai_tools(self) -> list[dict]:
        """Return full tool registry in OAI function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._all_tool_defs
        ]

    def update_tool_args(
        self,
        tool_name: str,
        tool_args: dict,
        messages: vf.Messages,
        state: vf.State,
        **kwargs,
    ) -> dict:
        """Auto-inject skipped args into tool calls."""
        # Treat an empty object {} as the "no value" sentinel: some models reliably
        # emit {} for an optional argument but fumble JSON null. Dropping the key lets
        # the parameter's own default (None, or e.g. "plain", 100) apply, exactly as
        # if the model had omitted it. No tool parameter takes a meaningful empty dict
        # (object-shaped inputs like request bodies are passed as JSON strings), so
        # this is collision-free. Use a type check so values like 0/False/"" are kept.
        updated_args = {
            k: v for k, v in tool_args.items() if not (isinstance(v, dict) and len(v) == 0)
        }

        # Auto-inject any skipped args that exist in state
        skipped = self.skipped_args.get(tool_name, [])
        if "world" in skipped:
            updated_args["world"] = state["world"]

        return updated_args

    async def setup_state(self, state: vf.State, **kwargs) -> vf.State:
        """Initialize per-task world state and filter tools."""
        initialized_state = await super().setup_state(state, **kwargs)
        if initialized_state is None:
            raise RuntimeError("verifiers returned no state during benchmark setup")
        state = initialized_state

        # Get task info (deserialize from JSON if it's a string)
        info = state.get("info", {})
        if isinstance(info, str):
            info = json.loads(info)
            state["info"] = info

        prompt = state.get("prompt")
        if self.toolset == "graph_zapier" and self.graph_system_prompt and isinstance(prompt, list):
            prompt = _append_graph_system_prompt(prompt)
            state["prompt"] = prompt
        elif self.toolset == "graph_direct" and isinstance(prompt, list):
            prompt = _append_system_suffix(
                prompt, _GRAPH_DIRECT_SUFFIX, "pre-selected for this task"
            )
            state["prompt"] = prompt
        elif self.toolset == "graph_guided" and isinstance(prompt, list):
            guidance = self._build_graph_guidance(state)
            if guidance:
                prompt = _append_system_suffix(
                    prompt, guidance, "TOOL GUIDANCE"
                )
                state["prompt"] = prompt
        elif self.toolset == "trajectory_guided" and isinstance(prompt, list):
            guidance = self._build_trajectory_guidance(state)
            if guidance:
                prompt = _append_system_suffix(
                    prompt, guidance, "EXECUTION GUIDANCE"
                )
                state["prompt"] = prompt
        elif self.toolset == "recipe_guided" and isinstance(prompt, list):
            guidance = self._build_recipe_guidance(state)
            if guidance:
                prompt = _append_system_suffix(
                    prompt, guidance, "EXECUTION PLAN"
                )
                state["prompt"] = prompt
        elif self.toolset == "recipe_compact" and isinstance(prompt, list):
            guidance = self._build_recipe_compact_guidance(state)
            if guidance:
                prompt = _append_system_suffix(
                    prompt, guidance, "TASK PLAN"
                )
                state["prompt"] = prompt
        elif self.toolset == "graph_orchestrated" and isinstance(prompt, list):
            orch_plan, guidance = self._build_orchestrator_plan(state)
            if orch_plan is not None:
                from automationbench.graph.orchestrator import OrchestratorState
                state["_orch_plan"] = orch_plan
                state["_orch_state"] = OrchestratorState()
            if guidance:
                prompt = _append_system_suffix(
                    prompt, guidance, "EXECUTION ORDER"
                )
                state["prompt"] = prompt
        elif self.toolset == "graph_constrained" and isinstance(prompt, list):
            orch_plan, guidance = self._build_orchestrator_plan(state)
            if orch_plan is not None:
                from automationbench.graph.orchestrator import OrchestratorState
                state["_orch_plan"] = orch_plan
                state["_orch_state"] = OrchestratorState()
            if guidance:
                prompt = _append_system_suffix(
                    prompt, guidance, "EXECUTION ORDER"
                )
                state["prompt"] = prompt

        # Capture the immutable rollout contract before the normalization below
        # strips HuggingFace-added None values from the task info in place.  The
        # normalized copy is correct for runtime validation, but hashing it after
        # evaluation would describe a different task than the model received.
        example_id = state.get("example_id")
        if (
            example_id is not None
            and isinstance(prompt, list)
            and isinstance(info.get("assertions"), list)
            and isinstance(info.get("initial_state"), dict)
            and isinstance(info.get("zapier_tools"), list)
        ):
            state["_task_contract_schema"] = TASK_CONTRACT_SCHEMA
            state["_task_contract_sha256"] = task_contract_sha256(
                example_id=example_id, prompt=prompt, info=info
            )

        # Runtime normalization must not mutate the dataset/caller-owned task
        # contract that the fingerprint above describes.
        info = copy.deepcopy(info)
        state["info"] = info

        # Initialize world state
        # Strip None values recursively - HuggingFace Dataset normalizes schemas and sets missing fields to None
        # Pydantic's default_factory should handle those fields instead
        normalized_initial_state = strip_none_values(info.get("initial_state", {}))
        if not isinstance(normalized_initial_state, dict):
            raise TypeError("info['initial_state'] must be a dictionary")
        initial_state_dict = cast(dict[str, Any], normalized_initial_state)

        # Also strip None values from assertions (same HuggingFace normalization issue)
        if "assertions" in info:
            info["assertions"] = [strip_none_values(a) for a in info["assertions"]]
        world = WorldState(**initial_state_dict)
        world.meta.allowed_services = compute_allowed_services(
            initial_state_dict, info.get("assertions", []), info.get("zapier_tools", [])
        )
        state["world"] = world
        state["initial_state"] = copy.deepcopy(initial_state_dict)

        # Filter tools based on task specification
        if self.use_meta_tools or self.toolset == "graph_zapier":
            # Meta-tools mode: model always gets the discovery tools
            filtered_tools = self._all_tool_defs
        elif self.toolset == "graph_direct":
            # Graph retrieval selects tools; model calls them directly
            filtered_tools = self._graph_select_tools(state)
        elif self.allow_all_tools or self.toolset in ("api", "graph_guided", "trajectory_guided", "recipe_guided", "recipe_compact", "graph_orchestrated", "graph_constrained"):
            filtered_tools = self._all_tool_defs
        else:
            # If tools not specified, model gets NO tools (empty array)
            allowed_tools = info.get("zapier_tools", [])

            # Validate tool names - fail loudly if unknown tool specified
            all_tool_names = {t.name for t in self._all_tool_defs}
            unknown_tools = set(allowed_tools) - all_tool_names
            if unknown_tools:
                raise ValueError(
                    f"Unknown tools specified in task: {unknown_tools}. Available: {all_tool_names}"
                )

            filtered_tools = [tool for tool in self._all_tool_defs if tool.name in allowed_tools]

        # Override state["tool_defs"] with per-task filtered tools
        state["tool_defs"] = filtered_tools

        return state

    @staticmethod
    def _extract_goal(state: vf.State) -> str:
        """Extract the user goal text from the prompt in state."""
        prompt = state.get("prompt", [])
        for msg in (prompt if isinstance(prompt, list) else []):
            content = ""
            if isinstance(msg, dict):
                if msg.get("role") == "user":
                    content = str(msg.get("content", ""))
            elif hasattr(msg, "role") and msg.role == "user":
                content = msg.content if isinstance(msg.content, str) else ""
            if content:
                return content
        return ""

    def _graph_select_tools(self, state: vf.State) -> list:
        """Use graph retrieval to select tools, plus search/execute fallback."""
        from automationbench.graph.meta import _get_retriever
        from automationbench.graph.types import SymbolicTask

        goal = self._extract_goal(state)
        if not goal:
            return self._all_tool_defs

        retriever = _get_retriever()
        result = retriever.retrieve(SymbolicTask(goal=goal), top_k=20)
        retrieved_names = {tool["name"] for tool in result["tools"]}

        meta_tools = {"search_tools", "execute_tool"}
        return [
            t for t in self._all_tool_defs
            if t.name in retrieved_names or t.name in meta_tools
        ]

    def _build_graph_guidance(self, state: vf.State) -> str:
        """Build contextual guidance from graph retrieval.

        The guidance serves two purposes:
        1. Search context: what tools to look for with api_search
        2. Selection context: which tool to pick when results come back,
           and in what order to call them (dataflow, workflow pattern)
        """
        from automationbench.graph.meta import _get_retriever
        from automationbench.graph.types import SymbolicTask

        goal = self._extract_goal(state)
        if not goal:
            return ""

        retriever = _get_retriever()
        result = retriever.retrieve(SymbolicTask(goal=goal), top_k=20)

        tools = result.get("tools", [])
        relations = result.get("relations", [])
        patterns = result.get("workflow_patterns", [])
        coverage = result.get("coverage", {})

        if not tools:
            return ""

        lines = ["\n\nTOOL GUIDANCE (based on similar workflows):"]

        # Workflow pattern
        if patterns:
            stages = " -> ".join(patterns[0].get("stages", []))
            if stages:
                lines.append(f"Workflow: {stages}")

        # Group tools by role (lookup vs action)
        lookup_tools = []
        action_tools = []
        for tool in tools:
            access = tool.get("access", "")
            name = tool["name"]
            effect = tool.get("effect", "")
            if access in ("read", "read_bulk", "search"):
                lookup_tools.append((name, effect))
            elif access in ("write", "search_or_write"):
                action_tools.append((name, effect))

        if lookup_tools:
            items = ", ".join(name for name, _ in lookup_tools[:5])
            lines.append(f"Lookup: {items}")
        if action_tools:
            items = ", ".join(
                f"{name} ({effect})" if effect else name
                for name, effect in action_tools[:5]
            )
            lines.append(f"Action: {items}")

        # Cross-service dataflow only (within-service flows are obvious)
        def _service(tool_name: str) -> str:
            return tool_name.rsplit("_", 1)[0].split("_")[0]

        dataflow_lines = []
        for rel in relations:
            if rel.get("kind") == "DATAFLOW_TO":
                if _service(rel["source"]) != _service(rel["target"]):
                    dataflow_lines.append(f"{rel['source']} -> {rel['target']}")
        if dataflow_lines:
            lines.append(f"Data flow: {'; '.join(dataflow_lines[:3])}")

        return "\n".join(lines)

    def _build_recipe_guidance(self, state: vf.State) -> str:
        """Build step-by-step execution recipe from passing trajectories.

        Composes service-level recipes (mined from passing tasks) into a
        concrete step-by-step plan with API call patterns and parameter hints.
        """
        from automationbench.graph.recipe_library import get_recipe_library

        info = state.get("info", {})
        if isinstance(info, str):
            info = json.loads(info)
        oracle_tools = set(info.get("zapier_tools", []))

        if not oracle_tools:
            return ""

        goal = self._extract_goal(state)
        library = get_recipe_library()
        return library.build_guidance(oracle_tools, task_description=goal)

    def _build_recipe_compact_guidance(self, state: vf.State) -> str:
        """Build compact task decomposition guidance.

        Higher-level than _build_recipe_guidance: lists service operations
        with only the most critical API pattern hints. Less prescriptive,
        less likely to mislead on unusual tasks.
        """
        from automationbench.graph.recipe_library import get_recipe_library

        info = state.get("info", {})
        if isinstance(info, str):
            info = json.loads(info)
        oracle_tools = set(info.get("zapier_tools", []))

        if not oracle_tools:
            return ""

        goal = self._extract_goal(state)
        library = get_recipe_library()
        return library.build_guidance_compact(oracle_tools, task_description=goal)

    def _build_trajectory_guidance(self, state: vf.State) -> str:
        """Build guidance from a similar successful trajectory.

        Finds the most similar passing task (by oracle tool overlap) and
        injects its reasoning/plan as business logic guidance.
        """
        from automationbench.graph.trajectory_library import get_trajectory_library

        info = state.get("info", {})
        if isinstance(info, str):
            info = json.loads(info)
        oracle_tools = set(info.get("zapier_tools", []))

        if not oracle_tools:
            return ""

        library = get_trajectory_library()
        return library.build_guidance(oracle_tools)

    def _build_orchestrator_plan(self, state: vf.State) -> tuple[Any, str]:
        """Build orchestrator execution plan and initial system-prompt guidance.

        Returns (plan, guidance_text). The plan is stored in state for
        dynamic per-turn guidance in env_response.
        """
        from automationbench.graph.orchestrator import (
            build_initial_guidance,
            build_plan,
        )
        from automationbench.graph.recipe_library import get_recipe_library

        info = state.get("info", {})
        if isinstance(info, str):
            info = json.loads(info)
        oracle_tools = set(info.get("zapier_tools", []))

        if not oracle_tools:
            return None, ""

        library = get_recipe_library()
        plan = build_plan(oracle_tools, recipe_library=library)
        guidance = build_initial_guidance(plan)
        return plan, guidance

    def _extract_usage_and_debug(self, state: vf.State) -> None:
        """Extract token usage and debug info from the latest trajectory step.

        Called at env_response time to process the most recent model response.
        Reads from state["trajectory"][-1]["response"] (a vf.Response object).
        """
        trajectory = state.get("trajectory", [])
        if not trajectory:
            return

        step = trajectory[-1]
        response = step.get("response")
        if response is None:
            return

        # Extract usage from vf.Response
        usage = getattr(response, "usage", None)
        if usage is not None:
            if "_usage" not in state:
                state["_usage"] = {"input_tokens": 0, "output_tokens": 0}
            state["_usage"]["input_tokens"] += getattr(usage, "prompt_tokens", 0)
            state["_usage"]["output_tokens"] += getattr(usage, "completion_tokens", 0)

        # Capture finish_reason and detect empty responses for debugging
        msg = getattr(response, "message", None)
        finish_reason = getattr(msg, "finish_reason", None) if msg else None
        content = getattr(msg, "content", None) if msg else None
        tool_calls = getattr(msg, "tool_calls", None) if msg else None
        completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0

        if "_debug" not in state:
            state["_debug"] = {"finish_reasons": [], "empty_responses": [], "errors": []}

        state["_debug"]["finish_reasons"].append(finish_reason)

        if not content and not tool_calls:
            import sys

            task_name = (state.get("info") or {}).get("task_name", "unknown")
            empty_info = {
                "finish_reason": finish_reason,
                "completion_tokens": completion_tokens,
            }
            state["_debug"]["empty_responses"].append(empty_info)
            print(
                f"[DEBUG] Empty response for {task_name}: finish_reason={finish_reason}, completion_tokens={completion_tokens}",
                file=sys.stderr,
            )

    def _compress_meta_messages(
        self,
        messages: vf.Messages,
        tool_messages: vf.Messages,
        state: vf.State,
    ) -> vf.Messages:
        """Compress old search_tools results after execute_tool is called.

        Once the model acts on search results by calling execute_tool, the verbose
        search results (full descriptions + parameter schemas) are dead weight.
        Replace them with a brief tool name list to save tokens on future turns.

        Only compresses search results from PREVIOUS turns, never the current turn.
        This ensures schemas remain available for tools searched in the same turn
        as an execute_tool call, preventing argument-name hallucination when the
        model searches and executes in parallel.
        """
        last_msg = messages[-1]
        if not isinstance(last_msg, AssistantMessage):
            return tool_messages
        tool_calls = last_msg.tool_calls or []
        if not tool_calls:
            return tool_messages

        current_search_ids: set[str] = set()
        has_execute = False
        for tc in tool_calls:
            if tc.name == "search_tools":
                current_search_ids.add(tc.id)
            elif tc.name == "execute_tool":
                has_execute = True

        # Accumulate this turn's search IDs for potential compression next turn
        state.setdefault("_search_call_ids", set()).update(current_search_ids)

        if not has_execute:
            return tool_messages

        # Only compress searches from PREVIOUS turns (exclude current turn)
        compressible_ids = state["_search_call_ids"] - current_search_ids
        if not compressible_ids:
            return tool_messages

        for msg in messages:
            if not isinstance(msg, ToolMessage):
                continue
            if msg.tool_call_id not in compressible_ids:
                continue
            content = msg.content
            if not isinstance(content, str) or len(content) < 200:
                continue
            try:
                results = json.loads(content)
                if isinstance(results, list):
                    names = [r.get("name", "") for r in results if isinstance(r, dict)]
                    msg.content = f"[Previously found: {', '.join(names)}]"
            except (json.JSONDecodeError, TypeError):
                pass

        state["_search_call_ids"] -= compressible_ids
        return tool_messages

    async def env_response(
        self,
        messages: vf.Messages,
        state: vf.State,
        **kwargs: Any,
    ) -> vf.Messages:
        """Process tool calls. In meta-tools mode, compress old search results."""
        # Extract usage/debug from the latest model response before processing tool calls
        self._extract_usage_and_debug(state)

        # Count the tool calls in this turn and time their execution. super()
        # runs the turn's tool calls (sequentially) inside env_response, so wall
        # time around it is tool-execution time. Accumulated per task into _perf.
        perf = state.setdefault(
            "_perf",
            {
                "model_time_s": 0.0,
                "model_calls": 0,
                "cached_input_tokens": 0,
                "reasoning_tokens": 0,
                "tool_time_s": 0.0,
                "tool_calls": 0,
            },
        )
        last_msg = messages[-1] if messages else None
        tool_calls = getattr(last_msg, "tool_calls", None)
        if tool_calls is None and isinstance(last_msg, dict):
            tool_calls = last_msg.get("tool_calls")
        perf["tool_calls"] += len(tool_calls) if tool_calls else 0

        t0 = time.monotonic()
        if self.toolset == "graph_constrained":
            # Constrained mode: process tool calls individually so we can
            # BLOCK invalid transitions before they execute (no side effects).
            tool_messages = await self._constrained_env_response(
                messages, state, tool_calls, **kwargs,
            )
        else:
            tool_messages = await super().env_response(messages, state, **kwargs)
        perf["tool_time_s"] += time.monotonic() - t0

        # Dynamic orchestrator: observe tool calls and inject next-step guidance
        if self.toolset in ("graph_orchestrated", "graph_constrained"):
            tool_messages = self._orchestrator_step(
                messages, tool_messages, state, tool_calls,
            )

        return tool_messages

    async def _constrained_env_response(
        self,
        messages: vf.Messages,
        state: vf.State,
        tool_calls: Any,
        **kwargs: Any,
    ) -> vf.Messages:
        """Process tool calls with binding symbolic constraints.

        For each api_fetch call, validates the transition against the
        orchestrator's execution plan BEFORE executing. Invalid transitions
        (e.g. writing before all reads are done) are blocked — the tool
        returns a structured error instead of executing, preventing side
        effects in the world state.
        """
        from automationbench.graph.orchestrator import validate_transition

        orch_plan = state.get("_orch_plan")
        orch_state = state.get("_orch_state")

        if not tool_calls:
            return []

        tool_messages: list[ToolMessage] = []
        for tc in tool_calls:
            tool_call_id = getattr(tc, "id", "") or (tc.get("id", "") if isinstance(tc, dict) else "")
            try:
                tool_name = getattr(tc, "name", "") or tc.get("name", "")
                args_raw = getattr(tc, "arguments", "{}") or (tc.get("arguments", "{}") if isinstance(tc, dict) else "{}")
                parsed_args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                if not isinstance(parsed_args, dict):
                    raise ValueError(f"Expected dict, got {type(parsed_args).__name__}")
                tool_args = self.update_tool_args(
                    tool_name, parsed_args, messages, state, **kwargs,
                )
            except Exception as e:
                tool_messages.append(ToolMessage(
                    role="tool", content=str(e), tool_call_id=tool_call_id,
                ))
                continue

            # BINDING CONSTRAINT: validate before execution
            if (
                tool_name == "api_fetch"
                and orch_plan is not None
                and orch_state is not None
            ):
                violation = validate_transition(
                    orch_plan, orch_state,
                    method=tool_args.get("method", "GET"),
                    url=tool_args.get("url", ""),
                )
                if violation:
                    tool_messages.append(ToolMessage(
                        role="tool", content=violation, tool_call_id=tool_call_id,
                    ))
                    continue

            # Valid call — execute normally
            try:
                result = await self.call_tool(tool_name, tool_args, tool_call_id)
                tool_messages.append(result)
            except Exception as e:
                tool_messages.append(ToolMessage(
                    role="tool", content=str(e), tool_call_id=tool_call_id,
                ))

        return tool_messages

    def _orchestrator_step(
        self,
        messages: vf.Messages,
        tool_messages: vf.Messages,
        state: vf.State,
        tool_calls: Any,
    ) -> vf.Messages:
        """Observe tool calls and inject dynamic next-step guidance.

        Called after each turn for graph_orchestrated toolset. Updates the
        symbolic state machine and appends focused guidance to the last
        tool result message.
        """
        from automationbench.graph.orchestrator import (
            compute_step_guidance,
            observe_tool_calls,
        )

        orch_plan = state.get("_orch_plan")
        orch_state = state.get("_orch_state")
        if orch_plan is None or orch_state is None or not tool_calls:
            return tool_messages

        # Extract tool call info (name + parsed arguments)
        parsed_calls: list[dict[str, Any]] = []
        for tc in tool_calls:
            # Handle both object and dict formats
            if isinstance(tc, dict):
                fn = tc.get("function", {})
                name = fn.get("name", "") if isinstance(fn, dict) else ""
                args_raw = fn.get("arguments", "{}") if isinstance(fn, dict) else "{}"
            else:
                fn = getattr(tc, "function", None)
                if fn is None:
                    name = getattr(tc, "name", "")
                    args_raw = getattr(tc, "arguments", "{}")
                else:
                    name = getattr(fn, "name", "")
                    args_raw = getattr(fn, "arguments", "{}")

            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
            except (json.JSONDecodeError, TypeError):
                args = {}

            parsed_calls.append({"name": name, "arguments": args})

        # Extract tool result content (matched by position with tool_calls)
        result_contents: list[str] = []
        for tm in tool_messages:
            if isinstance(tm, dict):
                result_contents.append(str(tm.get("content", "")))
            elif isinstance(tm, ToolMessage):
                result_contents.append(
                    tm.content if isinstance(tm.content, str) else str(tm.content)
                )
            else:
                result_contents.append(str(getattr(tm, "content", "")))

        # Update orchestrator state
        observe_tool_calls(orch_state, parsed_calls, result_contents)

        # Compute next-step guidance
        guidance = compute_step_guidance(orch_plan, orch_state)

        # Append guidance to the last tool message
        if guidance and tool_messages:
            last_tm = tool_messages[-1]
            if isinstance(last_tm, dict):
                last_tm["content"] = str(last_tm.get("content", "")) + guidance
            elif isinstance(last_tm, ToolMessage):
                content = last_tm.content if isinstance(last_tm.content, str) else str(last_tm.content)
                last_tm.content = content + guidance
            else:
                content = str(getattr(last_tm, "content", ""))
                last_tm.content = content + guidance  # type: ignore[attr-defined]

        return tool_messages
