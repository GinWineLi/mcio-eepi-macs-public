"""SQL-backed public MCIO data loader used by the expanded-domain runner.

The public API exposes only task/view/event data.  This loader is used by the
local evaluator/runner to read the hidden reference and stale records from the
same MySQL instance without adding reference routes to the public APIs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

TABLES = {
    "scheduling": "mcio_scheduling_tasks",
    "binpacking": "mcio_binpacking_tasks",
}


def _decode(value: Any) -> Any:
    if value is None or isinstance(value, (dict, list, int, float, bool)):
        return value
    return json.loads(value)


def _connect():
    import pymysql

    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", "public-review-root"),
        database=os.getenv("MCIO_DB_NAME", os.getenv("DB_NAME", "mcio")),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )


class MySQLDomainDataset:
    def __init__(self, domain: str):
        if domain not in TABLES:
            raise ValueError(f"unsupported MCIO domain: {domain}")
        self.domain = domain
        self.table = TABLES[domain]

    def task_ids(self) -> list[str]:
        conn = _connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(f"SELECT task_id FROM `{self.table}` ORDER BY task_id")
                return [str(row["task_id"]) for row in cursor.fetchall()]
        finally:
            conn.close()

    def record(self, task_id: str) -> dict[str, Any]:
        conn = _connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"SELECT task_json,v0_json,v1_json,event_json,reference_json,stale_json "
                    f"FROM `{self.table}` WHERE task_id=%s",
                    (task_id,),
                )
                row = cursor.fetchone()
        finally:
            conn.close()
        if row is None:
            raise FileNotFoundError(f"MCIO task is not in MySQL: {self.domain}/{task_id}")
        task = _decode(row["task_json"])
        episode = {
            "episode_id": task_id,
            "v0": _decode(row["v0_json"]),
            "v1": _decode(row["v1_json"]),
            "public_event": _decode(row["event_json"]),
        }
        return {
            "task": task,
            "episode": episode,
            "reference": _decode(row["reference_json"]),
            "stale": _decode(row["stale_json"]),
        }


def load_domain_record(frozen_root: Path, domain: str, task_id: str) -> dict[str, Any]:
    """Load a legacy fixture when supplied, otherwise use the SQL package.

    The fallback keeps the adapter compatible with the original MCIO fixture
    layout while the public package's source of truth is ``mcio_extensions.sql``.
    """
    episode_path = frozen_root / "episodes" / f"{task_id}.json"
    reference_path = frozen_root / "references" / f"{task_id}.json"
    stale_path = frozen_root / "stale" / f"{task_id}.json"
    tasks_path = frozen_root / "tasks.json"
    if episode_path.exists() and reference_path.exists() and tasks_path.exists():
        episode = json.loads(episode_path.read_text(encoding="utf-8"))
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        stale = json.loads(stale_path.read_text(encoding="utf-8")) if stale_path.exists() else None
        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        task = next(item for item in tasks if str(item["question_id"]) == task_id)
        return {"task": task, "episode": episode, "reference": reference, "stale": stale}
    return MySQLDomainDataset(domain).record(task_id)
