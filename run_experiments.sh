#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -f exp_config.local ]]; then
  # shellcheck disable=SC1091
  source exp_config.local
else
  echo "[INFO] exp_config.local not found; loading placeholders from exp_config.example.sh" >&2
  # shellcheck disable=SC1091
  source exp_config.example.sh
fi

UP_ONLY=0
RUN_TRAVEL_ARG=0
for arg in "$@"; do
  case "$arg" in
    --up-only) UP_ONLY=1 ;;
    --run-travel) RUN_TRAVEL_ARG=1 ;;
    -h|--help)
      cat <<'EOF'
Usage: ./run_experiments.sh [--up-only] [--run-travel]

  --up-only       build/start MySQL and the three APIs, then stop
  --run-travel    run the public 60-task EEPI+MACS sample after the API check

Configuration is read from exp_config.local (copy exp_config.example.sh).
No LLM request is made unless RUN_TRAVEL=1 or --run-travel is supplied.
EOF
      exit 0
      ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [[ "$RUN_TRAVEL_ARG" == 1 ]]; then
  RUN_TRAVEL=1
fi

: "${MYSQL_PORT:=3407}"
: "${TRAVEL_API_PORT:=8012}"
: "${SCHEDULING_API_PORT:=8021}"
: "${BINPACKING_API_PORT:=8022}"
: "${MYSQL_ROOT_PASSWORD:=public-review-root}"
: "${TRAVEL_API_URL:=http://localhost:${TRAVEL_API_PORT}}"

export MYSQL_PORT TRAVEL_API_PORT SCHEDULING_API_PORT BINPACKING_API_PORT MYSQL_ROOT_PASSWORD

if command -v uv >/dev/null 2>&1; then
  uv sync
else
  echo "[FATAL] uv is required; install it from https://docs.astral.sh/uv/" >&2
  exit 1
fi

MYSQL_PORT="$MYSQL_PORT" \
TRAVEL_API_PORT="$TRAVEL_API_PORT" \
SCHEDULING_API_PORT="$SCHEDULING_API_PORT" \
BINPACKING_API_PORT="$BINPACKING_API_PORT" \
MYSQL_ROOT_PASSWORD="$MYSQL_ROOT_PASSWORD" \
docker compose up -d --build

wait_for() {
  local name="$1" url="$2"
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 5 "$url" >/dev/null 2>&1; then
      echo "[OK] $name: $url"
      return 0
    fi
    sleep 2
done
  echo "[FATAL] service did not become ready: $name ($url)" >&2
  docker compose ps >&2 || true
  exit 1
}

wait_for "travel API" "${TRAVEL_API_URL}/all-cities"
wait_for "Job-Shop API" "http://localhost:${SCHEDULING_API_PORT}/health"
wait_for "Bin Packing API" "http://localhost:${BINPACKING_API_PORT}/health"

if [[ "$UP_ONLY" == 1 || "${RUN_TRAVEL:-0}" != 1 ]]; then
  echo "[OK] environment is ready; no LLM generation requested"
  exit 0
fi

if [[ -z "${DASHSCOPE_API_KEY:-}" || "${DASHSCOPE_API_KEY}" == "replace-me" ]]; then
  echo "[FATAL] set DASHSCOPE_API_KEY in exp_config.local before running the sample" >&2
  exit 1
fi

: "${SEEDS:=42}"
: "${TRAVEL_WORKERS:=1}"
: "${EEPI_ROUNDS:=10}"
: "${MACS_ROUNDS:=10}"
: "${EARLY_STOP:=1}"
: "${TRAVEL_TASKS:=data/travel_public_60/tasks.json}"
: "${TRAVEL_RULES:=domains/travel/rules.md}"
: "${TRAVEL_OUTPUT_DIR:=output/public_review}"

for seed in $SEEDS; do
  seed_dir="${TRAVEL_OUTPUT_DIR}/seed-${seed}"
  early_args=()
  if [[ "$EARLY_STOP" == 1 ]]; then
    early_args+=(--early-stop)
  else
    early_args+=(--no-early-stop)
  fi
  echo "[RUN] travel seed=${seed} ids=60 eepi=${EEPI_ROUNDS} macs=${MACS_ROUNDS}"
  DIAG_SEED="$seed" TRAVEL_GENERATE_DIR="$seed_dir" \
    uv run python -m src.main generate \
      --pipeline paper \
      --tasks-path "$TRAVEL_TASKS" \
      --rules-path "$TRAVEL_RULES" \
      --api-url "$TRAVEL_API_URL" \
      --workers "$TRAVEL_WORKERS" \
      --eepi-rounds "$EEPI_ROUNDS" \
      --macs-rounds "$MACS_ROUNDS" \
      "${early_args[@]}"
done

echo "[OK] travel generation finished; inspect ${TRAVEL_OUTPUT_DIR}/"
