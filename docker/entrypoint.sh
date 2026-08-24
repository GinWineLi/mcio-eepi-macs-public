#!/bin/bash
set -euo pipefail

# 从环境变量读取数据库连接参数（由 docker-compose 注入）
exec python baseConsultApi.py \
    --host "${DB_HOST:?DB_HOST required}" \
    --user "${DB_USER:?DB_USER required}" \
    --password "${DB_PASSWORD:?DB_PASSWORD required}" \
    --port "${DB_PORT:?DB_PORT required}" \
    --database "${DB_NAME:?DB_NAME required}" \
    --api_server_port "${API_PORT:-8011}"