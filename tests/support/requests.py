"""Request rows for the Postgres tests: the schema and the retention tests insert them the same
way."""


def insert_request(conn, request_id, ts=None, judge_status=None):
    """Insert a request with every column a request needs. `ts` is left out of the INSERT when
    None, so the column default (now()) applies; `judge_status` is written as given, NULL
    included."""
    columns = {
        "id": request_id,
        "question": "q",
        "retrieved": "[]",
        "answer": "a",
        "citations": "[]",
        "checks": "{}",
        "generated": True,
        "latency_ms": 1.0,
        "variant": "stable",
        "release": "dev",
        "prompt_version": "answer/v1",
        "index_version": "v1",
        "judge_status": judge_status,
    }
    if ts is not None:
        columns["ts"] = ts
    names = ", ".join(columns)
    placeholders = ", ".join(["%s"] * len(columns))
    conn.execute(f"INSERT INTO requests ({names}) VALUES ({placeholders})", tuple(columns.values()))
