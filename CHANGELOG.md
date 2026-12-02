# Changelog

## 0.2.0

- Scope semantic search to one indexed document with the optional `source`
  parameter on `kb_search` or `search --source PATH` on the command line.
  Search ranks within the selected document and returns its original citation
  IDs. The same search without a source still ranks the full corpus.
- The MCP tools describe their input and output fields, including how to find
  an indexed path, pass a citation ID back, and interpret a similarity score.
- Indexing continues when an obsolete cache file cannot be removed.

## 0.1.0

The first packaged release. The original weekend build is still here, module
for module, but it now installs as a package, runs on your own documents, and
measures the claim it was built to illustrate.

### Fixed

- **The MCP server failed on import for anyone installing it fresh.** It used
  `mcp.server.fastmcp`, which `mcp` 2.x removed, and `requirements.txt` did not
  pin a version, so a clean install pulled 2.x and the server raised
  `ModuleNotFoundError` before serving anything. It now uses the 2.x
  `MCPServer` API, with `mcp>=2.3,<3` declared.
- **The verifier could be cut off before giving its verdict.** It ran with
  `max_tokens=1500` while thinking was on, and thinking counts against that
  limit, so the model could spend the budget reasoning and return no
  structured output. The synthesizer had the same problem at 2000. Both now get
  the same 16,000-token budget as the agent loop.
- **Hitting the turn limit returned a placeholder string as if it were an
  answer**, which the multi-agent pipeline then passed on as evidence. A
  refusal, running out of tokens, or the turn limit now raises `AgentStopped`.
- **An unknown tool name was reported to the model as a success.** It is now
  flagged `is_error`.
- **The chunker could emit a duplicate final chunk** lying wholly inside the
  one before it whenever a document's tail was shorter than the overlap,
  crowding a real result out of the top k.
- **The embedding model was cached in the system temp folder** (fastembed's
  default), which many Linux systems wipe on reboot, so the 90 MB model would
  re-download and the first search after a restart could stall long enough for
  an MCP client to time out. It now lives in a persistent per-user cache.
- **The README claimed Python 3.9+.** The dependencies need 3.11 or later.

### Changed

- **Embeddings run on fastembed (ONNX Runtime) instead of
  sentence-transformers.** Same all-MiniLM-L6-v2 weights and identical vectors
  (cosine similarity 1.000000 on the same sentences), without PyTorch: a fresh
  install is 308 MB, where PyTorch and transformers alone took 644 MB.
- **Models.** The agents use Claude Opus 5.5 with adaptive thinking and an
  explicit effort level (`medium`, overridable), since Opus 5.5 changed its
  default effort. Refusal fallbacks are on for the models that support them.
- **Prompt caching now caches something.** The breakpoint sat on the system
  prompt alone, which is shorter than the model's minimum cacheable length, so
  nothing was cached. The loop now uses automatic caching of the growing
  conversation, which is the prefix each turn actually resends.
- **Tools return typed results.** Each MCP tool publishes an output schema and
  returns structured content, and mistakes an agent can fix come back as
  `ToolError` with an explanation rather than a bare "error executing tool".
- **The Anthropic SDK is optional** (`pip install agentic-rag-mcp[agents]`).
  The MCP server needs no API key, because through MCP the client is the agent.
- **Credentials from `ant auth login` are recognised**, not only
  `ANTHROPIC_API_KEY`.

### Added

- **Your own documents**: `--docs DIR` or `AGENTIC_RAG_DOCS` indexes every
  `.md`, `.markdown`, `.txt` and `.rst` file in a folder. The Halyard documents
  are bundled as the demo corpus.
- **An embedding cache** keyed by a hash of the model and every chunk, so an
  unchanged corpus loads instantly and an edited one can never serve a stale
  vector. A corrupt or unwritable cache costs a re-embed, never a crash.
- **A command-line tool**: `serve`, `index`, `search`, `ask` and `eval`.
- **`naive_answer()`**, the fair baseline for agentic RAG: one search, then the
  same model under the same rules. The original naive mode only returned the
  retrieved text, so the two could not be compared answer to answer.
- **A recall measurement** (`agentic-rag-mcp eval`) comparing one search,
  one search with twice the chunks, mechanically split questions, and planned
  sub-queries, with `--agent` to score a real agent's searches.
- **Tests**: 86, including the real model over the real stdio protocol, and
  the agent loop driven through the real Anthropic SDK against scripted HTTP
  responses.
- CI on Linux, Windows and macOS, a website, and release automation for PyPI
  and the MCP Registry.
