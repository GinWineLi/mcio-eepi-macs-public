"""MySQL-backed public MCIO environment APIs.

Reference and stale JSON is stored for evaluator-side bookkeeping but is never
returned by these public routes. Candidates only receive tasks, views, and
public events.
"""

from __future__ import annotations

import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException


DOMAIN_TABLES = {
    "jobshop": "mcio_scheduling_tasks",
    "binpacking": "mcio_binpacking_tasks",
}


def _connect():
    import pymysql

    return pymysql.connect(
        host=os.getenv("DB_HOST", "mysql"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "mcio"),
        password=os.getenv("DB_PASSWORD", "mcio"),
        database=os.getenv("DB_NAME", "mcio"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=True,
    )


def _decode_json(value: Any) -> Any:
    if isinstance(value, (dict, list)) or value is None:
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    return json.loads(value)


def _row_public_task(row: dict[str, Any]) -> dict[str, Any]:
    task = _decode_json(row["task_json"])
    if not isinstance(task, dict):
        raise RuntimeError("task_json is not an object")
    return {
        "question_id": str(task["question_id"]),
        "domain": task.get("domain"),
        "scenario": task.get("scenario"),
        "question": task.get("question", ""),
    }


def create_mysql_domain_app(domain: str) -> FastAPI:
    try:
        table = DOMAIN_TABLES[domain]
    except KeyError as exc:
        raise ValueError(f"unsupported public MCIO domain: {domain}") from exc

    app = FastAPI(title=f"Public MCIO {domain} environment API")

    @app.get("/health")
    def health() -> dict[str, str]:
        connection = _connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1 AS ok")
                cursor.fetchone()
            return {"status": "ok", "domain": domain}
        finally:
            connection.close()

    @app.get("/tasks")
    def tasks() -> list[dict[str, Any]]:
        connection = _connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(f"SELECT task_json FROM {table} ORDER BY task_id")
                return [_row_public_task(row) for row in cursor.fetchall()]
        finally:
            connection.close()

    def _get(task_id: str) -> dict[str, Any]:
        connection = _connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"SELECT task_json, v0_json, v1_json, event_json FROM {table} WHERE task_id=%s",
                    (task_id,),
                )
                row = cursor.fetchone()
        finally:
            connection.close()
        if row is None:
            raise HTTPException(status_code=404, detail=f"unknown task: {task_id}")
        return row

    @app.get("/tasks/{task_id}/view")
    def view(task_id: str, version: int | None = None) -> dict[str, Any]:
        row = _get(task_id)
        if version is None:
            version = 1 if row["v1_json"] is not None else 0
        if version not in (0, 1):
            raise HTTPException(status_code=400, detail="version must be 0 or 1")
        value = row["v0_json"] if version == 0 else row["v1_json"]
        if value is None:
            raise HTTPException(status_code=404, detail=f"version {version} unavailable: {task_id}")
        return _decode_json(value)
    @app.get("/tasks/{task_id}/events")
    def events(task_id: str) -> dict[str, Any]:
        row = _get(task_id)
        if row["event_json"] is None:
            return {}
        return _decode_json(row["event_json"])

    return app
