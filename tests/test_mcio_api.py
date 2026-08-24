from __future__ import annotations

import json

from fastapi.testclient import TestClient

import src.mcio_runtime.mysql_api as mysql_api


class _Cursor:
    def __init__(self, rows):
        self.rows = rows
        self.sql = ""

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, sql, _params=None):
        self.sql = sql

    def fetchone(self):
        if "SELECT 1" in self.sql:
            return {"ok": 1}
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows


class _Connection:
    def __init__(self, rows):
        self.rows = rows

    def cursor(self):
        return _Cursor(self.rows)

    def close(self):
        pass


def test_public_api_never_returns_reference_or_stale(monkeypatch):
    row = {
        "task_json": json.dumps(
            {"question_id": "JSS-1", "domain": "scheduling", "scenario": "static", "question": "public"}
        ),
        "v0_json": json.dumps({"view_id": "v0", "secret": "not-gold"}),
        "v1_json": json.dumps({"view_id": "v1"}),
        "event_json": json.dumps({"event_id": "e1", "event_type": "public"}),
        "reference_json": json.dumps({"oracle": "hidden"}),
        "stale_json": json.dumps({"stale": "hidden"}),
    }
    monkeypatch.setattr(mysql_api, "_connect", lambda: _Connection([row]))
    client = TestClient(mysql_api.create_mysql_domain_app("jobshop"))

    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/tasks").json() == [
        {"question_id": "JSS-1", "domain": "scheduling", "scenario": "static", "question": "public"}
    ]
    assert client.get("/tasks/JSS-1/view").json()["view_id"] == "v1"
    assert client.get("/tasks/JSS-1/view?version=0").json()["view_id"] == "v0"
    assert client.get("/tasks/JSS-1/events").json()["event_id"] == "e1"
    assert client.get("/tasks/JSS-1/reference").status_code == 404
    static_row = dict(row)
    static_row["event_json"] = None
    monkeypatch.setattr(mysql_api, "_connect", lambda: _Connection([static_row]))
    static_client = TestClient(mysql_api.create_mysql_domain_app("jobshop"))
    assert static_client.get("/tasks/JSS-1/events").json() == {}
