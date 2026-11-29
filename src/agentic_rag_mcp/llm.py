"""
A thin agent loop over the Anthropic SDK. Not a framework - just enough to run
"system prompt + tools + a loop until the model stops calling tools."

The loop is written by hand rather than with the SDK's tool runner because the
point is to see the control flow: every tool call goes through one place, so
the demos can print the trace. For a real app the built-in runner is less code;
this is for legibility.

What every request sends:
  - model claude-opus-5-5, overridable with AGENTIC_RAG_MODEL;
  - adaptive thinking, with the effort level set explicitly. Opus 5.5 defaults
    to "medium", a notch below Opus 5, so leaving it implicit would quietly
    change behaviour across a model upgrade (AGENTIC_RAG_EFFORT overrides);
  - top-level automatic prompt caching. Each turn resends every turn before
    it, so the growing conversation is the prefix worth caching. A breakpoint
    on the system prompt alone caches nothing here: the prompt is shorter than
    the model's minimum cacheable length;
  - server-side refusal fallbacks, on the models that support them;
  - the assistant's full content appended back, thinking blocks included, so
    the conversation stays valid from turn to turn.

It stops loudly. A refusal, running out of output tokens, or hitting the turn
limit raises AgentStopped. An earlier version returned a placeholder string at
the turn limit, which the multi-agent pipeline then passed on as if it were
evidence.

The Anthropic SDK is an optional dependency (pip install agentic-rag-mcp[agents])
and is imported only when a request is actually made, so the MCP server and the
retrieval code work without it.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Models that accept fallbacks="default"; on anything else it would be a 400.
_FALLBACK_MODELS = frozenset({
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
    "claude-sonnet-5-5",
})

_STOP_MESSAGES = {
    "refusal": "the model declined the request",
    "max_tokens": "the model ran out of output tokens before finishing",
    "max_turns": "the agent hit its turn limit without a final answer",
    "no_output": "the model returned no structured result",
}


class AgentStopped(RuntimeError):
    """The model stopped without producing a usable answer."""

    def __init__(self, reason: str, partial: str = "", detail: str = "") -> None:
        self.reason = reason
        self.partial = partial
        self.detail = detail
        message = _STOP_MESSAGES.get(reason, f"unexpected stop reason {reason!r}")
        super().__init__(f"{message} ({detail})" if detail else message)


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]  # called with **input; a non-string result is JSON-encoded

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": self.input_schema}


def model_name() -> str:
    return os.environ.get("AGENTIC_RAG_MODEL") or MODEL


def have_credentials() -> bool:
    """Best-effort check for any credential the Anthropic SDK would pick up.

    An unset ANTHROPIC_API_KEY does not mean there is no credential: the SDK
    also reads an auth token, a named profile, workload identity federation,
    and the profile that `ant auth login` writes to disk.
    """
    env = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
           "ANTHROPIC_FEDERATION_RULE_ID")
    if any(os.environ.get(name) for name in env):
        return True
    if os.environ.get("ANTHROPIC_CONFIG_DIR"):
        base = Path(os.environ["ANTHROPIC_CONFIG_DIR"])
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Anthropic"
    else:
        base = Path.home() / ".config" / "anthropic"
    creds = base / "credentials"
    return creds.is_dir() and any(creds.glob("*.json"))


def make_client() -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError(
            "The agents need the Anthropic SDK: pip install 'agentic-rag-mcp[agents]'"
        ) from exc
    return anthropic.Anthropic()


def request_options(model: str | None = None) -> dict:
    model = model or model_name()
    opts: dict[str, Any] = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "thinking": {"type": "adaptive"},
    }
    effort = os.environ.get("AGENTIC_RAG_EFFORT", EFFORT)
    if effort:
        opts["output_config"] = {"effort": effort}
    if model in _FALLBACK_MODELS:
        opts["betas"] = [FALLBACK_BETA]
        opts["fallbacks"] = "default"
    return opts


def response_text(resp: Any) -> str:
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def usage(resp: Any) -> dict:
    u = resp.usage
    return {
        "input_tokens": getattr(u, "input_tokens", 0) or 0,
        "output_tokens": getattr(u, "output_tokens", 0) or 0,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }


def check_stop(resp: Any) -> None:
    """Raise AgentStopped if the response cannot be used as an answer."""
    reason = resp.stop_reason
    if reason == "refusal":
        details = getattr(resp, "stop_details", None)
        # A typed object on SDKs that know the field, a dict on ones that don't.
        if isinstance(details, dict):
            category = details.get("category")
        else:
            category = getattr(details, "category", None)
        raise AgentStopped("refusal", response_text(resp),
                           f"category: {category}" if category else "")
    if reason == "max_tokens":
        raise AgentStopped("max_tokens", response_text(resp))
    if reason not in ("end_turn", "stop_sequence", "tool_use"):
        raise AgentStopped(str(reason), response_text(resp))


def _run_tool(tool: Tool | None, name: str, args: Any) -> tuple[str, bool]:
    if tool is None:
        return f"unknown tool {name!r}", True
    if not isinstance(args, dict):
        return f"tool input must be an object, got {type(args).__name__}", True
    try:
        out = tool.fn(**args)
    except Exception as exc:  # noqa: BLE001 - any failure goes back to the model to correct
        return f"tool error: {exc}", True
    return (out if isinstance(out, str) else json.dumps(out)), False


def run_agent(
    system: str,
    tools: list[Tool],
    user: str,
    *,
    client: Any = None,
    model: str | None = None,
    max_turns: int = 8,
    on_event: Callable[[str, dict], None] | None = None,
) -> str:
    """Run one agent to completion and return its final text.

    `on_event(kind, payload)` is called with "response" (stop reason and token
    usage), "tool_call" and "tool_result", so callers can print a trace or
    count the cost.
    """
    client = client or make_client()
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    messages: list[dict] = [{"role": "user", "content": user}]

    for _ in range(max_turns):
        resp = client.beta.messages.create(
            **request_options(model),
            cache_control={"type": "ephemeral"},
            system=system,
            tools=specs,
            messages=messages,
        )
        if on_event:
            on_event("response", {"stop_reason": resp.stop_reason, "usage": usage(resp)})
        check_stop(resp)
        if resp.stop_reason != "tool_use":
            return response_text(resp)

        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            if on_event:
                on_event("tool_call", {"name": block.name, "input": block.input})
            payload, is_error = _run_tool(by_name.get(block.name), block.name, block.input)
            if on_event:
                on_event("tool_result", {"name": block.name, "output": payload,
                                         "is_error": is_error})
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": payload, "is_error": is_error})
        # Every result goes back in one message: splitting parallel results
        # across messages teaches the model to stop calling tools in parallel.
        messages.append({"role": "user", "content": results})

    raise AgentStopped("max_turns", detail=f"limit is {max_turns}")


def complete(system: str, user: str, *, client: Any = None, model: str | None = None) -> str:
    """One request, no tools: the text of the answer."""
    client = client or make_client()
    resp = client.beta.messages.create(
        **request_options(model), system=system,
        messages=[{"role": "user", "content": user}],
    )
    check_stop(resp)
    return response_text(resp)


def complete_parsed(
    system: str,
    user: str,
    output_format: type,
    *,
    client: Any = None,
    model: str | None = None,
) -> Any:
    """One request whose answer is validated against a Pydantic model."""
    client = client or make_client()
    resp = client.beta.messages.parse(
        **request_options(model), system=system,
        messages=[{"role": "user", "content": user}],
        output_format=output_format,
    )
    check_stop(resp)
    if resp.parsed_output is None:
        raise AgentStopped("no_output", response_text(resp))
    return resp.parsed_output
