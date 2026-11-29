# Halyard — API reference (selected)

## Pipeline(stages, checkpoint=None)
Construct a pipeline. `stages` is a list of callables/`Stage` objects.
`checkpoint` is an optional `Checkpoint` backend; if omitted, no checkpointing.

- `pipeline.run(source, *, batch_size=256, max_retries=3)` — run the pipeline over
  a source. Returns a `RunResult` with `.records_in`, `.records_out`, `.failed`.
- `max_retries` applies per stage, per batch. Backoff is exponential, base 0.5s.

## connect(dsn, *, pool_size=5, timeout=30)
Open a database connection for `SqlSource`. `dsn` is a connection string. Returns a
`Connection`. **As of 3.0 this is the only supported way to authenticate a
`SqlSource`** — see the migration guide.

## SqlSource(connection, query)
A source that streams rows from a SQL query. Requires a `Connection` from
`connect()`. Added in 3.0.

## FileSource(path, *, format="jsonl")
Stream records from a file. Supported formats: `jsonl`, `csv`.

## Checkpoint backends
- `FileCheckpoint(dir)` — stores progress on local disk.
- `MemoryCheckpoint()` — in-process only; useful for tests, lost on exit.

Checkpointing records the index of the last completed stage and the offset within
the source. On resume, completed stages are skipped.
