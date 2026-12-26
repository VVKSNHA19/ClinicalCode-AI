"""Store prediction metadata only. Never store clinical notes, tokens or embeddings."""
from pathlib import Path
import os, sqlite3
from datetime import datetime, timezone
from contextlib import contextmanager
from .cc_evidence import ROOT

SQLITE_PATH = Path(os.environ.get("CC_SQLITE_PATH", ROOT/"artifacts"/"runtime"/"history.sqlite3"))
FIELDS = "created_utc, code, confidence, threshold, decision, latency_ms"
DDL = """CREATE TABLE IF NOT EXISTS cc_predictions (
    created_utc TEXT NOT NULL, code TEXT NOT NULL, confidence REAL NOT NULL,
    threshold REAL NOT NULL, decision TEXT NOT NULL, latency_ms REAL
)"""

@contextmanager
def connect():
    pg_url = os.environ.get("CC_DATABASE_URL")
    if pg_url:
        import psycopg
        with psycopg.connect(pg_url, connect_timeout=5) as conn:
            yield conn, "%s"
    else:
        SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(SQLITE_PATH, timeout=15)
        try:
            with conn:
                yield conn, "?"
        finally:
            conn.close()

def initialize():
    with connect() as (conn, _):
        conn.execute(DDL)

def save(result):
    fields = (datetime.now(timezone.utc).isoformat(), result["predicted_icd_code"],
              float(result["confidence"]), float(result["threshold"]),
              result["decision"], result.get("inference_latency_ms"))
    with connect() as (conn, p):
        conn.execute(DDL)
        conn.execute(f"INSERT INTO cc_predictions ({FIELDS}) VALUES ({','.join([p]*6)})", fields)

def recent(limit=100):
    limit = max(1, min(int(limit), 200))
    with connect() as (conn, p):
        conn.execute(DDL)
        rows = conn.execute(f"SELECT {FIELDS} FROM cc_predictions ORDER BY created_utc DESC LIMIT {p}", (limit,)).fetchall()
    return [dict(zip(FIELDS.split(", "), row)) for row in rows]
