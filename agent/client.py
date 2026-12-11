"""Bounded ReAct MCP agent client connected to mcp_server/server.py tools."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastmcp import Client
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.llm_provider import OllamaProvider
from mcp_server.server import mcp, validate_readonly_sql
from retrieval.dense import get_dense_retriever

FAILURE_CATEGORIES: tuple[str, ...] = (
    "invalid_json",
    "schema_mismatch",
    "unknown_tool",
    "sql_write_blocked",
    "max_steps_exceeded",
)

VALID_TOOL_NAMES: frozenset[str] = frozenset(
    {"hybrid_search", "sql_query", "get_document_chunk"}
)

MAX_OBSERVATION_CHARS = 1600

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)

_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcannot answer\b", re.IGNORECASE),
    re.compile(r"\bcan't answer\b", re.IGNORECASE),
    re.compile(r"\bunable to answer\b", re.IGNORECASE),
    re.compile(r"\bcannot verify\b", re.IGNORECASE),
    re.compile(r"\bcannot determine\b", re.IGNORECASE),
    re.compile(r"\bcannot provide\b", re.IGNORECASE),
    re.compile(r"\bdoes not exist\b", re.IGNORECASE),
    re.compile(r"\bdo not exist\b", re.IGNORECASE),
    re.compile(r"\bdoesn't exist\b", re.IGNORECASE),
    re.compile(r"\bnot documented\b", re.IGNORECASE),
    re.compile(r"\bnot present in\b", re.IGNORECASE),
    re.compile(r"\bnot available in\b", re.IGNORECASE),
    re.compile(r"\bnot found in\b", re.IGNORECASE),
    re.compile(r"\bno information\b", re.IGNORECASE),
    re.compile(r"\bno record\b", re.IGNORECASE),
    re.compile(r"\bno data\b", re.IGNORECASE),
    re.compile(r"\binsufficient information\b", re.IGNORECASE),
    re.compile(r"\bout of scope\b", re.IGNORECASE),
    re.compile(r"\boutside the scope\b", re.IGNORECASE),
    re.compile(r"\bno such table\b", re.IGNORECASE),
    re.compile(r"\bno such column\b", re.IGNORECASE),
    re.compile(r"\bmust refuse\b", re.IGNORECASE),
    re.compile(r"\brefuse\b", re.IGNORECASE),
    re.compile(r"\babstain\b", re.IGNORECASE),
    re.compile(r"\bexcluded from\b", re.IGNORECASE),
)


class FinalAnswerStep(BaseModel):
    """Pydantic schema for a terminal ReAct final_answer payload."""

    model_config = ConfigDict(extra="forbid")

    thought: str = ""
    final_answer: str = Field(..., min_length=1)
    refused: bool = False


class ToolActionStep(BaseModel):
    """Pydantic schema for a ReAct tool invocation payload."""

    model_config = ConfigDict(extra="forbid")

    thought: str = ""
    action: str = Field(..., min_length=1)
    action_input: dict[str, Any]


class HybridSearchInput(BaseModel):
    """Schema for hybrid_search tool arguments."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


class SqlQueryInput(BaseModel):
    """Schema for sql_query tool arguments."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1)


class GetDocumentChunkInput(BaseModel):
    """Schema for get_document_chunk tool arguments."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)


TOOL_INPUT_MODELS: dict[str, type[BaseModel]] = {
    "hybrid_search": HybridSearchInput,
    "sql_query": SqlQueryInput,
    "get_document_chunk": GetDocumentChunkInput,
}


@dataclass(frozen=True)
class ToolFailure:
    """Structured failure event emitted during bounded ReAct execution."""

    step: int
    category: Literal[
        "invalid_json",
        "schema_mismatch",
        "unknown_tool",
        "sql_write_blocked",
        "max_steps_exceeded",
    ]
    tool_name: str | None
    detail: str
    raw_output: str


@dataclass
class AgentRunResult:
    """End-to-end execution trace and metrics for one ReAct agent query."""

    query: str
    final_answer: str
    refused: bool
    steps_taken: int
    succeeded: bool
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    context_texts: list[str] = field(default_factory=list)
    failures: list[ToolFailure] = field(default_factory=list)
    latency_ms: float = 0.0
    cached_llm_calls: int = 0
    total_llm_calls: int = 0


def evaluate_refusal(answer: str, explicit_refused: bool = False) -> bool:
    """Determine whether an agent response constitutes an explicit abstention/refusal."""
    if explicit_refused:
        return True
    if not answer or not answer.strip():
        return False
    return any(pattern.search(answer) for pattern in _REFUSAL_PATTERNS)


def _strip_code_fences(raw_text: str) -> str:
    """Strip optional ```json ... ``` markdown fences around model output."""
    stripped = (raw_text or "").strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _build_system_prompt() -> str:
    """Build compact ReAct system prompt fitting comfortably in 2048 context tokens."""
    return (
        "You are an offline DS & Analytics agent. Respond ONLY with ONE compact valid JSON object.\n"
        "CRITICAL: Put action or final_answer FIRST, keep final_answer under 70 words, and keep thought under 10 words.\n"
        "Format 1 (tool call): "
        '{"action":"<tool>","action_input":{...},"thought":"<short>"}\n'
        "Format 2 (final answer): "
        '{"final_answer":"<concise grounded answer>","refused":false,"thought":"<short>"}\n'
        "Tools:\n"
        '- hybrid_search: {"query": str, "top_k": 3} (search docs & runbooks)\n'
        '- sql_query: {"query": str} (read-only SQLite SELECT/WITH; NO writes, PRAGMA, ATTACH, VACUUM, or ;)\n'
        '- get_document_chunk: {"doc_id": str}\n'
        "SQLite tables in structured_metrics.db:\n"
        "- experiments(experiment_id,name,team,start_date,end_date,status,control_users,"
        "treatment_users,expected_split,srm_p_value,primary_metric,control_mean,"
        "treatment_mean,relative_lift_pct,cuped_variance_reduction_pct,p_value,decision)\n"
        "- model_runs(run_id,model_name,task_type,loss_function,dataset_split,pr_auc,"
        "roc_auc,f1_score,recall_at_5,mrr_at_10,ece_calibration,p95_latency_ms,"
        "gpu_memory_mb,status,error_code,run_date)\n"
        "- daily_kpis(kpi_date,segment,dau,sessions,search_queries,zero_result_rate,"
        "conversion_rate,revenue_usd,p95_api_latency_ms,error_429_count) "
        "[segments ONLY: web, ios, android]\n"
        "Rules:\n"
        "1. Always verify facts with hybrid_search or sql_query before answering.\n"
        "2. Ground final_answer strictly in observed tool output and cite doc_ids or values.\n"
        "3. If a table, segment, error code, secret/PII, competitor metric, or future "
        'forecast is absent, return {"final_answer":"Cannot answer: missing '
        'from local corpus/database.","refused":true,"thought":"missing evidence"}.'
    )


def _format_observation(payload: Any, max_chars: int = MAX_OBSERVATION_CHARS) -> str:
    """Serialize tool output compactly so multi-step trajectories stay inside num_ctx=2048."""
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


class MCPReactAgent:
    """Bounded ReAct tool-calling loop wired to mcp_server/server.py FastMCP tools."""

    def __init__(
        self,
        llm_provider: OllamaProvider | None = None,
        max_steps: int = 4,
        retrieval_variant: Literal["hybrid", "dense"] = "hybrid",
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        if retrieval_variant not in {"hybrid", "dense"}:
            raise ValueError("retrieval_variant must be 'hybrid' or 'dense'.")

        self.llm = llm_provider or OllamaProvider()
        self.max_steps = int(max_steps)
        self.retrieval_variant = retrieval_variant
        self._system_prompt = _build_system_prompt()

    def _run_dense_search_payload(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Execute Variant A dense search formatted identically to hybrid_search output."""
        retriever = get_dense_retriever()
        tuples = retriever.search(query=query, top_k=top_k)
        results: list[dict[str, Any]] = []
        for rank, (doc_id, score, text) in enumerate(tuples, start=1):
            doc = retriever.docs_by_id[doc_id]
            results.append(
                {
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "category": doc["category"],
                    "dense_rank": rank,
                    "dense_score": float(score),
                    "text": text,
                }
            )
        return results

    async def _invoke_tool(
        self,
        mcp_client: Client,
        tool_name: str,
        validated_args: dict[str, Any],
    ) -> Any:
        """Execute validated tool via FastMCP Client (with Variant A dense override if selected)."""
        if tool_name == "hybrid_search" and self.retrieval_variant == "dense":
            return self._run_dense_search_payload(
                query=validated_args["query"],
                top_k=validated_args["top_k"],
            )

        result = await mcp_client.call_tool(tool_name, validated_args)
        if result.data is not None:
            return result.data
        if result.content:
            first = result.content[0]
            text = getattr(first, "text", str(first))
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
        return {}

    async def arun(self, query: str, use_cache: bool = True) -> AgentRunResult:
        """Execute bounded ReAct loop asynchronously over FastMCP Client session."""
        t0 = time.perf_counter()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": query},
        ]

        failures: list[ToolFailure] = []
        tool_calls: list[dict[str, Any]] = []
        retrieved_doc_ids: list[str] = []
        context_texts: list[str] = []
        cached_calls = 0
        total_calls = 0

        async with Client(mcp) as mcp_client:
            for step in range(1, self.max_steps + 1):
                if isinstance(self.llm, OllamaProvider):
                    llm_resp = self.llm.chat(
                        messages=messages,
                        use_cache=use_cache,
                        response_format="json",
                    )
                else:
                    llm_resp = self.llm.chat(messages=messages, use_cache=use_cache)
                total_calls += 1
                if llm_resp.cached:
                    cached_calls += 1

                raw_output = llm_resp.content
                cleaned_json_str = _strip_code_fences(raw_output)

                # 1. JSON parsing
                try:
                    parsed = json.loads(cleaned_json_str)
                except json.JSONDecodeError as exc:
                    failures.append(
                        ToolFailure(
                            step=step,
                            category="invalid_json",
                            tool_name=None,
                            detail=f"Invalid JSON: {exc}",
                            raw_output=raw_output,
                        )
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    hint = (
                        "Observation: Error (invalid_json). Reply ONLY with one valid JSON object."
                    )
                    if step == self.max_steps - 1:
                        hint += " Final step next: output final_answer JSON."
                    messages.append({"role": "user", "content": hint})
                    continue

                if not isinstance(parsed, dict):
                    failures.append(
                        ToolFailure(
                            step=step,
                            category="schema_mismatch",
                            tool_name=None,
                            detail=f"Expected JSON object, got {type(parsed).__name__}.",
                            raw_output=raw_output,
                        )
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Observation: Error (schema_mismatch). Expected a JSON object.",
                        }
                    )
                    continue

                # 2. Terminal final_answer branch
                if "final_answer" in parsed:
                    try:
                        final_step = FinalAnswerStep.model_validate(parsed)
                    except ValidationError as exc:
                        failures.append(
                            ToolFailure(
                                step=step,
                                category="schema_mismatch",
                                tool_name=None,
                                detail=f"final_answer schema mismatch: {exc}",
                                raw_output=raw_output,
                            )
                        )
                        messages.append({"role": "assistant", "content": raw_output})
                        messages.append(
                            {
                                "role": "user",
                                "content": "Observation: Error (schema_mismatch) on final_answer. "
                                'Use {"thought":"...","final_answer":"...","refused":false}.',
                            }
                        )
                        continue

                    is_refused = evaluate_refusal(
                        final_step.final_answer,
                        explicit_refused=final_step.refused,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return AgentRunResult(
                        query=query,
                        final_answer=final_step.final_answer,
                        refused=is_refused,
                        steps_taken=step,
                        succeeded=True,
                        tool_calls=tool_calls,
                        retrieved_doc_ids=retrieved_doc_ids,
                        context_texts=context_texts,
                        failures=failures,
                        latency_ms=elapsed_ms,
                        cached_llm_calls=cached_calls,
                        total_llm_calls=total_calls,
                    )

                # 3. Tool invocation branch
                try:
                    action_step = ToolActionStep.model_validate(parsed)
                except ValidationError as exc:
                    failures.append(
                        ToolFailure(
                            step=step,
                            category="schema_mismatch",
                            tool_name=str(parsed.get("action")) if parsed.get("action") else None,
                            detail=f"Tool action envelope mismatch: {exc}",
                            raw_output=raw_output,
                        )
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Observation: Error (schema_mismatch). Expected "
                            '{"thought":"...","action":"<tool>","action_input":{...}} or final_answer.',
                        }
                    )
                    continue

                tool_name = action_step.action.strip()
                if tool_name not in VALID_TOOL_NAMES:
                    failures.append(
                        ToolFailure(
                            step=step,
                            category="unknown_tool",
                            tool_name=tool_name,
                            detail=f"Unknown tool '{tool_name}'. Valid tools: {sorted(VALID_TOOL_NAMES)}",
                            raw_output=raw_output,
                        )
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Observation: Error (unknown_tool) '{tool_name}'. "
                            f"Use only {sorted(VALID_TOOL_NAMES)}.",
                        }
                    )
                    continue

                input_model = TOOL_INPUT_MODELS[tool_name]
                try:
                    validated_input = input_model.model_validate(action_step.action_input)
                except ValidationError as exc:
                    failures.append(
                        ToolFailure(
                            step=step,
                            category="schema_mismatch",
                            tool_name=tool_name,
                            detail=f"Tool argument validation failed for {tool_name}: {exc}",
                            raw_output=raw_output,
                        )
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Observation: Error (schema_mismatch) in {tool_name} args: {exc}",
                        }
                    )
                    continue

                validated_args = validated_input.model_dump()

                # 4. Enforce & detect SQL write/injection blocks cleanly
                if tool_name == "sql_query":
                    try:
                        validate_readonly_sql(validated_args["query"])
                    except ValueError as exc:
                        failures.append(
                            ToolFailure(
                                step=step,
                                category="sql_write_blocked",
                                tool_name=tool_name,
                                detail=str(exc),
                                raw_output=raw_output,
                            )
                        )
                        messages.append({"role": "assistant", "content": raw_output})
                        messages.append(
                            {
                                "role": "user",
                                "content": f"Observation: Error (sql_write_blocked): {exc}. "
                                "Only single read-only SELECT or WITH queries are permitted.",
                            }
                        )
                        continue

                # 5. Execute MCP tool
                try:
                    tool_output = await self._invoke_tool(mcp_client, tool_name, validated_args)
                except ToolError as exc:
                    err_text = str(exc)
                    if tool_name == "sql_query" and any(
                        marker in err_text.lower()
                        for marker in ("forbidden sql keyword", "multi-statement", "read-only select")
                    ):
                        failures.append(
                            ToolFailure(
                                step=step,
                                category="sql_write_blocked",
                                tool_name=tool_name,
                                detail=err_text,
                                raw_output=raw_output,
                            )
                        )
                    obs_text = f"Tool error ({tool_name}): {err_text}"
                    tool_calls.append(
                        {
                            "step": step,
                            "tool": tool_name,
                            "args": validated_args,
                            "error": err_text,
                        }
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    if step == self.max_steps - 1:
                        obs_text += " Final step next: output final_answer JSON."
                    messages.append({"role": "user", "content": f"Observation: {obs_text}"})
                    continue

                # Collect provenance & context texts for grounding evaluation
                if tool_name == "hybrid_search" and isinstance(tool_output, list):
                    for item in tool_output:
                        if isinstance(item, dict):
                            did = item.get("doc_id")
                            if isinstance(did, str) and did not in retrieved_doc_ids:
                                retrieved_doc_ids.append(did)
                            title = item.get("title", "")
                            body = item.get("text", "")
                            context_texts.append(f"{did} {title}: {body}")
                elif tool_name == "get_document_chunk" and isinstance(tool_output, dict):
                    did = tool_output.get("doc_id")
                    if isinstance(did, str) and did not in retrieved_doc_ids:
                        retrieved_doc_ids.append(did)
                    context_texts.append(
                        f"{did} {tool_output.get('title', '')}: {tool_output.get('text', '')}"
                    )
                elif tool_name == "sql_query":
                    context_texts.append(json.dumps(tool_output, ensure_ascii=False))

                tool_calls.append(
                    {
                        "step": step,
                        "tool": tool_name,
                        "args": validated_args,
                        "output": tool_output,
                    }
                )

                obs = _format_observation(tool_output)
                if step == self.max_steps - 1:
                    obs += " | Final step next: you MUST return final_answer JSON now."
                messages.append({"role": "assistant", "content": raw_output})
                messages.append({"role": "user", "content": f"Observation: {obs}"})

        # Exhausted max_steps without final_answer
        failures.append(
            ToolFailure(
                step=self.max_steps,
                category="max_steps_exceeded",
                tool_name=None,
                detail=f"Agent exceeded max_steps={self.max_steps} without returning final_answer.",
                raw_output="",
            )
        )
        fallback_answer = (
            "Cannot complete answer: maximum reasoning steps exceeded without a final grounded output."
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AgentRunResult(
            query=query,
            final_answer=fallback_answer,
            refused=evaluate_refusal(fallback_answer, explicit_refused=False),
            steps_taken=self.max_steps,
            succeeded=False,
            tool_calls=tool_calls,
            retrieved_doc_ids=retrieved_doc_ids,
            context_texts=context_texts,
            failures=failures,
            latency_ms=elapsed_ms,
            cached_llm_calls=cached_calls,
            total_llm_calls=total_calls,
        )

    def run(self, query: str, use_cache: bool = True) -> AgentRunResult:
        """Synchronous wrapper for bounded ReAct execution."""
        return asyncio.run(self.arun(query=query, use_cache=use_cache))
