# Halyard — migrating from 2.x to 3.0

The one breaking change most people hit is `SqlSource` authentication.

## Before (2.x)
```python
source = SqlSource(dsn="postgres://user:pw@host/db", query="select * from events")
```

## After (3.0+)
```python
conn = connect("postgres://user:pw@host/db", pool_size=5, timeout=30)
source = SqlSource(conn, query="select * from events")
```

Notes:
- The `auth=` keyword is gone. Put credentials in the DSN string you pass to
  `connect()`. There is no backwards-compatible shim — code using `dsn=` or `auth=`
  on `SqlSource` will raise `TypeError` on 3.0.
- `connect()` is also where you set `pool_size` and `timeout`; these used to be
  per-source and are now per-connection.
- If you were relying on the old default `batch_size=1000`, note it is now 256.
  Pass `batch_size=1000` explicitly to `run()` to keep the old behaviour.

If you cannot migrate yet, 2.4 is still supported for critical fixes but gets no
new features.
