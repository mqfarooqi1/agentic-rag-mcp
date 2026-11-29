"""A real Anthropic client whose HTTP layer replays scripted responses.

The SDK builds and parses every request for real; only the network is
replaced. So the tests check the request bodies and headers the agent loop
actually sends, without credentials or cost.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2


def message(content: list[dict], stop_reason: str = "end_turn", **extra: Any) -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20,
                  "cache_read_input_tokens": 40, "cache_creation_input_tokens": 0},
        **extra,
    }


def text(t: str) -> dict:
    return {"type": "text", "text": t}


def tool_use(name: str, args: dict, id: str = "toolu_1") -> dict:
    return {"type": "tool_use", "id": id, "name": name, "input": args}


class Scripted:
    def __init__(self, *responses: dict) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("the agent made more requests than were scripted")
        return httpx2.Response(200, json=self.responses.pop(0))

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(
            api_key="sk-test",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self._handle)),
        )
