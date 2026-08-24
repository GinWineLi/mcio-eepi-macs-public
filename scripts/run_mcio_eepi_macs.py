#!/usr/bin/env python3
"""Run the EEPI+MACS method on one expanded MCIO domain.

The domain data are read from the MySQL instance initialized by Docker Compose;
no hidden reference data are served through the public API.  ``rules.md`` is
always supplied explicitly so the same method core can be used for both domains.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.config import get_config
from src.llm.client import LLMClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EEPI+MACS on expanded MCIO")
    parser.add_argument("--domain", choices=("scheduling", "binpacking"), required=True)
    parser.add_argument("--rules-path", required=True, help="domain rules.md")
    parser.add_argument("--api-url", required=True, help="public domain API base URL")
    parser.add_argument("--bases", default=None, help="comma-separated base IDs; default all 15 task records")
    parser.add_argument("--output", default=None, help="output directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--data-root", default="data/cross_domain_30")
    parser.add_argument("--db-host", default=os.getenv("MCIO_DB_HOST", "127.0.0.1"))
    parser.add_argument("--db-port", type=int, default=int(os.getenv("MCIO_DB_PORT", os.getenv("MYSQL_PORT", "3407"))))
    parser.add_argument("--db-user", default=os.getenv("MCIO_DB_USER", "root"))
    parser.add_argument("--db-password", default=os.getenv("MYSQL_ROOT_PASSWORD", "public-review-root"))
    parser.add_argument("--db-name", default=os.getenv("MCIO_DB_NAME", "mcio"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["MCIO_RULES_PATH"] = str(Path(args.rules_path).resolve())
    os.environ["MCIO_ENV_API"] = args.api_url.rstrip("/")
    os.environ["DB_HOST"] = args.db_host
    os.environ["DB_PORT"] = str(args.db_port)
    os.environ["DB_USER"] = args.db_user
    os.environ["DB_PASSWORD"] = args.db_password
    os.environ["DB_NAME"] = args.db_name
    os.environ["MCIO_DB_NAME"] = args.db_name
    config = get_config()
    config["run"].max_rounds = args.max_rounds
    if args.output:
        output_root = Path(args.output)
    else:
        output_root = Path("output/mcio") / args.domain
    if args.bases:
        bases = tuple(item.strip().upper() for item in args.bases.split(",") if item.strip())
    elif args.domain == "scheduling":
        bases = ("FT06", "LA01", "LA02")
    else:
        bases = ("BP01", "BP02", "BP03")

    if args.domain == "scheduling":
        from src.scheduling2.runner import run_all
    else:
        from src.binpacking.runner import run_all

    def client_factory(_method: str, base_id: str) -> LLMClient:
        client = LLMClient(config["llm"], config["run"])
        client.set_consumption_log(str(output_root / "llm_consumption.jsonl"))
        return client

    run_all(
        client_factory,
        frozen_root=Path(args.data_root),
        output_root=output_root,
        bases=bases,
        methods=("eepi_macs",),
        max_workers=args.workers,
        max_rounds=args.max_rounds,
    )


if __name__ == "__main__":
    main()
