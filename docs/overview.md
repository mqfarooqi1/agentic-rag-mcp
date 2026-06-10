# Halyard — overview

Halyard is a (fictional) Python library for building small data pipelines. A
pipeline is a list of *stages*; each stage takes a batch of records and returns a
batch of records. Halyard runs stages in order and handles batching, retries, and
checkpointing between them.

Core concepts:

- **Pipeline**: the top-level object. You construct it with `Pipeline(stages=[...])`
  and run it with `pipeline.run(source)`.
- **Stage**: a callable (or a `Stage` subclass) that transforms a batch. Stages are
  pure by convention — given the same input batch they should return the same
  output, which is what makes retries and checkpointing safe.
- **Source**: anything iterable that yields records. Halyard ships with
  `FileSource`, `MemorySource`, and (since 3.0) `SqlSource`.
- **Checkpoint**: after each stage, Halyard can persist progress so a failed run
  resumes from the last completed stage instead of restarting.

Halyard is deliberately small. It does not do scheduling, distributed execution,
or a DAG of arbitrary dependencies — stages are a straight line. If you need a DAG,
use something heavier.

Auth for `SqlSource` is configured separately; see the API reference for
`connect()` and the migration guide if you are coming from 2.x.
