"""
A thin agent loop over the Anthropic SDK. Not a framework -- just enough to run
"system prompt + tools + a manual loop until the model stops calling tools."

I wrote the loop by hand rather than using the SDK's tool_runner because the
whole point of the repo is to see the control flow: every tool call goes through
one place, so the demos can log the trace. For a real app the built-in tool runner
is less code; this is for legibility.

Conventions (from the Anthropic API guidance):
  - model claude-opus-4-8,
  - adaptive thinking (the model decides how much to reason),
  - the system prompt carries a cache_control breakpoint so the stable
    tools+system prefix is cached across loop turns,
  - tool results are fed back as a user turn, and we append the assistant's full
    content (including thinking blocks) so the loop stays valid.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

import anthropic

MODEL = "claude-opus-4-8"


def have_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]      # called with **input; return value is JSON-encoded

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": self.input_schema}


def run_agent(
    system: str,
    tools: list[Tool],
    user: str,
    *,
    client: Optional[anthropic.Anthropic] = None,
    max_turns: int = 8,
    max_tokens: int = 4096,
    on_event: Optional[Callable[[str, dict], None]] = None,
) -> str:
    """Run one agent to completion. Returns the final text.

    `on_event(kind, payload)` is called for "tool_call" and "tool_result" so
    callers can print the trace.
    """
    client = client or anthropic.Anthropic()
    by_name = {t.name: t for t in tools}
    tool_specs = [t.spec() for t in tools]
    system_blocks = [{"type": "text", "text": system,
                      "cache_control": {"type": "ephemeral"}}]
    messages: list[dict] = [{"role": "user", "content": user}]

    for _ in range(max_turns):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            system=system_blocks,
            tools=tool_specs,
            messages=messages,
        )

        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text").strip()

        # Append the assistant turn verbatim (keeps thinking + tool_use blocks).
        messages.append({"role": "assistant", "content": resp.content})

        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            if on_event:
                on_event("tool_call", {"name": block.name, "input": block.input})
            tool = by_name.get(block.name)
            try:
                output = tool.fn(**block.input) if tool else {"error": "unknown tool"}
                payload = output if isinstance(output, str) else json.dumps(output)
                is_error = False
            except Exception as e:                     # surface errors to the model
                payload, is_error = f"tool error: {e}", True
            if on_event:
                on_event("tool_result", {"name": block.name, "output": payload})
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": payload, "is_error": is_error})

        messages.append({"role": "user", "content": results})

    return "(stopped: hit max_turns without a final answer)"
