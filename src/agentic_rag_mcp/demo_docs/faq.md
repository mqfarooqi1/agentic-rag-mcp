# Halyard — FAQ

**Q: A run failed halfway. Do I lose everything?**
Only if you ran without a checkpoint. With a `FileCheckpoint`, re-running resumes
from the last completed stage and the last source offset. With `MemoryCheckpoint`,
progress is lost when the process exits, so it only helps within a single run.

**Q: Why are some records in `RunResult.failed`?**
A record lands in `.failed` when a stage raised on it for every retry attempt
(`max_retries`, default 3, exponential backoff). Failed records do not stop the
run; they are collected so you can inspect or replay them.

**Q: My SqlSource code broke after upgrading to 3.0.**
Almost certainly the auth change. `SqlSource` no longer takes `dsn=` or `auth=`;
create a `Connection` with `connect(dsn)` first and pass that. See the migration
guide.

**Q: Can stages run in parallel?**
No. Stages run in order, one after another. Within a stage you can do whatever you
like (including your own threading), but Halyard itself does not parallelise across
stages — it is a straight line, not a DAG.

**Q: How big should batch_size be?**
Bigger batches amortise per-batch overhead but use more memory and make retries
coarser (a whole batch retries together). The 3.0 default is 256; 1000 was the old
default.
