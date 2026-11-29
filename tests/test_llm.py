"""The agent loop, against the real SDK with a scripted HTTP layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("anthropic")

from pydantic import BaseModel

from agentic_rag_mcp.llm import (
    FALLBACK_BETA,
    AgentStopped,
    Tool,
    complete,
    complete_parsed,
    have_credentials,
    request_options,
    run_agent,
)

from .scripted import Scripted, message, text, tool_use

SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


def search_tool(calls: list[str]) -> Tool:
    def fn(query: str, k: int = 4) -> dict:
        calls.append(query)
        return {"found": query}

    return Tool("kb_search", "search the docs", SCHEMA, fn)


def test_runs_a_tool_then_answers() -> None:
    s = Scripted(
        message([text("Searching."), tool_use("kb_search", {"query": "auth"})], "tool_use"),
        message([text("Use connect() (api.md#0).")]),
    )
    calls: list[str] = []
    answer = run_agent("system", [search_tool(calls)], "how?", client=s.client())

    assert answer == "Use connect() (api.md#0)."
    assert calls == ["auth"]
    first, second = s.bodies
    assert first["model"] == "claude-opus-5-5"
    assert first["max_tokens"] == 16000
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "medium"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["fallbacks"] == "default"
    assert FALLBACK_BETA in s.requests[0].headers["anthropic-beta"]

    # The assistant turn goes back whole, and the result answers its tool_use id.
    assert [b["type"] for b in second["messages"][1]["content"]] == ["text", "tool_use"]
    assert second["messages"][2]["content"] == [{
        "type": "tool_result", "tool_use_id": "toolu_1",
        "content": json.dumps({"found": "auth"}), "is_error": False,
    }]


def test_parallel_tool_calls_come_back_in_one_message() -> None:
    s = Scripted(
        message([tool_use("kb_search", {"query": "a"}, "t1"),
                 tool_use("kb_search", {"query": "b"}, "t2")], "tool_use"),
        message([text("done")]),
    )
    run_agent("system", [search_tool([])], "q", client=s.client())
    last = s.bodies[1]["messages"][-1]
    assert last["role"] == "user"
    assert [r["tool_use_id"] for r in last["content"]] == ["t1", "t2"]


def test_failing_and_unknown_tools_are_reported_to_the_model() -> None:
    def broken(query: str) -> str:
        raise RuntimeError("index offline")

    s = Scripted(
        message([tool_use("kb_search", {"query": "x"}, "t1"),
                 tool_use("web_search", {}, "t2")], "tool_use"),
        message([text("I could not search.")]),
    )
    run_agent("system", [Tool("kb_search", "s", SCHEMA, broken)], "q", client=s.client())
    failed, unknown = s.bodies[1]["messages"][-1]["content"]
    assert failed["is_error"] is True and "index offline" in failed["content"]
    assert unknown["is_error"] is True and "unknown tool" in unknown["content"]


def test_a_refusal_raises_with_its_category() -> None:
    s = Scripted(message([], "refusal",
                         stop_details={"type": "refusal", "category": "cyber",
                                       "explanation": "declined"}))
    with pytest.raises(AgentStopped) as stopped:
        run_agent("system", [], "q", client=s.client())
    assert stopped.value.reason == "refusal"
    assert "cyber" in str(stopped.value)


def test_running_out_of_tokens_raises_and_keeps_the_partial_text() -> None:
    s = Scripted(message([text("The answer is")], "max_tokens"))
    with pytest.raises(AgentStopped) as stopped:
        run_agent("system", [], "q", client=s.client())
    assert stopped.value.reason == "max_tokens"
    assert stopped.value.partial == "The answer is"


def test_the_turn_limit_raises_instead_of_returning_a_placeholder() -> None:
    s = Scripted(*[message([tool_use("kb_search", {"query": "again"}, f"t{i}")], "tool_use")
                   for i in range(3)])
    with pytest.raises(AgentStopped) as stopped:
        run_agent("system", [search_tool([])], "q", client=s.client(), max_turns=3)
    assert stopped.value.reason == "max_turns"


def test_events_report_usage_and_the_trace() -> None:
    s = Scripted(message([tool_use("kb_search", {"query": "x"})], "tool_use"),
                 message([text("ok")]))
    events: list[tuple[str, dict]] = []
    run_agent("system", [search_tool([])], "q", client=s.client(),
              on_event=lambda kind, payload: events.append((kind, payload)))
    assert [k for k, _ in events] == ["response", "tool_call", "tool_result", "response"]
    assert events[0][1]["usage"]["cache_read_input_tokens"] == 40


def test_models_without_fallback_support_are_not_sent_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_RAG_MODEL", "claude-opus-4-8")
    s = Scripted(message([text("ok")]))
    run_agent("system", [], "q", client=s.client())
    assert s.bodies[0]["model"] == "claude-opus-4-8"
    assert "fallbacks" not in s.bodies[0]
    assert "server-side-fallback" not in s.requests[0].headers.get("anthropic-beta", "")


def test_effort_can_be_left_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_RAG_EFFORT", "")
    assert "output_config" not in request_options()


def test_complete_returns_the_text() -> None:
    s = Scripted(message([text("hello")]))
    assert complete("system", "q", client=s.client()) == "hello"
    assert "tools" not in s.bodies[0]


class Verdict(BaseModel):
    supported: bool
    issues: str


def test_structured_output_carries_effort_and_schema_together() -> None:
    s = Scripted(message([text('{"supported": true, "issues": ""}')]))
    out = complete_parsed("system", "check this", Verdict, client=s.client())
    assert out == Verdict(supported=True, issues="")
    config = s.bodies[0]["output_config"]
    assert config["effort"] == "medium"
    assert config["format"]["type"] == "json_schema"


def test_structured_output_raises_on_refusal() -> None:
    s = Scripted(message([], "refusal"))
    with pytest.raises(AgentStopped):
        complete_parsed("system", "check", Verdict, client=s.client())


CREDENTIAL_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
                   "ANTHROPIC_FEDERATION_RULE_ID")


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "anthropic"
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(path))
    return path


def test_no_credentials_anywhere(config_dir: Path) -> None:
    assert have_credentials() is False


def test_an_api_key_counts(config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert have_credentials() is True


def test_an_ant_login_profile_counts(config_dir: Path) -> None:
    # `ant auth login` stores credentials/<profile>.json, with no env var set.
    (config_dir / "credentials").mkdir(parents=True)
    (config_dir / "credentials" / "default.json").write_text("{}", encoding="utf-8")
    assert have_credentials() is True
