# Halyard — changelog

## 3.1
- Added `SqlSource` streaming with server-side cursors (lower memory on big queries).
- `RunResult` now includes `.failed`, a list of records that exhausted retries.

## 3.0 (breaking)
- **Breaking:** `SqlSource` no longer accepts a raw `dsn=` argument. You must now
  pass a `Connection` created with `connect(dsn)`. This was done so connection
  pooling and timeouts are configured in one place.
- **Breaking:** the old `auth=` keyword on `SqlSource` was removed. Credentials now
  live in the DSN passed to `connect()`.
- Added `connect()`, connection pooling, and `pool_size` / `timeout` options.
- `Pipeline.run` default `batch_size` changed from 1000 to 256.

## 2.4
- Added `MemoryCheckpoint`.
- Deprecated the `auth=` keyword on `SqlSource` (removed in 3.0).

## 2.3
- A bug in `FileCheckpoint` could double-process the final batch after a resume.
  Fixed in 2.3.1. If you are on 2.3.0, upgrade.
