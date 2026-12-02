from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_rag_mcp import __version__
from agentic_rag_mcp.cli import main

from .conftest import HashEmbedder


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv), embedder=HashEmbedder())
    out, err = capsys.readouterr()
    return code, out, err


def no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentic_rag_mcp.llm.have_credentials", lambda: False)


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--version"])
    assert exited.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_search(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "search", "signing keys", "--docs", str(docs), "-k", "1")
    assert code == 0
    assert "alpha.md#0" in out


def test_search_json(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "search", "database migration", "--docs", str(docs), "--json")
    assert code == 0
    assert json.loads(out)[0]["source"] == "guides/beta.txt"


def test_search_with_source_scopes_results(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(
        capsys, "search", "signing keys", "--docs", str(docs),
        "--source", "guides/beta.txt", "--json",
    )
    assert code == 0
    assert [hit["chunk_id"] for hit in json.loads(out)] == ["guides/beta.txt#0"]


def test_search_with_unknown_source_explains_how_to_find_paths(
    docs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, "search", "release", "--docs", str(docs), "--source", "beta.txt")
    assert code == 2 and out == ""
    assert "unknown indexed source" in err and "agentic-rag-mcp index" in err


def test_index_builds_then_reuses_the_cache(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "index", "--docs", str(docs))
    assert code == 0 and "3 documents" in out and "guides/beta.txt" in out
    assert "embedded and cached" in out
    _, out, _ = run(capsys, "index", "--docs", str(docs))
    assert "loaded from cache" in out


def test_docs_folder_from_the_environment(
    docs: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTIC_RAG_DOCS", str(docs))
    _, out, _ = run(capsys, "search", "gamma caches responses")
    assert "notes.rst#0" in out


def test_a_missing_folder_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, "search", "x", "--docs", str(tmp_path / "nope"))
    assert code == 2 and out == "" and "not found" in err


def test_serve_rejects_a_bad_folder_without_touching_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # On stdio, stdout is the protocol channel: text there corrupts the stream.
    code, out, err = run(capsys, "serve", "--docs", str(tmp_path / "nope"))
    assert code == 2 and out == "" and "not found" in err


def test_serve_rejects_a_folder_with_nothing_to_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "csv-only").mkdir()
    (tmp_path / "csv-only" / "data.csv").write_text("a,b", encoding="utf-8")
    code, out, err = run(capsys, "serve", "--docs", str(tmp_path / "csv-only"))
    assert code == 2 and out == "" and ".md" in err


def test_k_must_be_positive(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, "search", "x", "--docs", str(docs), "-k", "0")
    assert code == 2 and "-k" in err


def test_ask_without_credentials_shows_one_search(
    docs: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_credentials(monkeypatch)
    code, out, err = run(capsys, "ask", "how often are keys rotated", "--docs", str(docs),
                         "-k", "1")
    assert code == 0
    assert "alpha.md#0" in out
    assert "No Anthropic credentials" in err


def test_ask_pipeline_without_credentials_uses_the_stub_roles(
    docs: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_credentials(monkeypatch)
    code, out, err = run(capsys, "ask", "how often are keys rotated", "--docs", str(docs),
                         "--pipeline")
    assert code == 0
    assert out.startswith("[stub answer")
    assert "[retriever]" in err  # the trace goes to stderr, the answer to stdout


def test_eval_prints_the_table(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "eval", "-k", "2")
    assert code == 0 and "single-2x" in out and "planned" in out


def test_eval_json(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "eval", "--json")
    assert code == 0
    assert {r["strategy"] for r in json.loads(out)["results"]} == {
        "single", "single-2x", "split", "planned"}


def test_eval_with_the_agent_needs_credentials(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_credentials(monkeypatch)
    code, _, err = run(capsys, "eval", "--agent")
    assert code == 2 and "credentials" in err
