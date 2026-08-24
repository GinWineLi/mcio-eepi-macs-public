# EEPI+MACS public-review package

This repository is the **public-review release** of our method. It contains
only **EEPI+MACS**; ReAct, CoE, OptiMUS and other baseline implementations are
not included.

The release has two reproducible parts:

1. a fixed, stratified **60-question travel-planning sample** with its public
   task text, evaluator, and gold-reference JSON;
2. the complete **expanded MCIO** environment: 15 Job-Shop tasks and 15 Bin
   Packing tasks, served through the same one-click deployment.

The 60 travel questions are provided as a **partial evaluation sample**.

## 1. Quick start

Requirements:

- Docker with Compose;
- Python 3.11 and [uv](https://docs.astral.sh/uv/);
- an OpenAI-compatible LLM endpoint for EEPI+MACS;
- an external SCIP 10.x executable for executing generated travel programs.
  `uv sync` installs `PySCIPOpt`, but does not install the native `scip`
  executable.

```bash
cp exp_config.example.sh exp_config.local
# edit exp_config.local: DASHSCOPE_API_KEY, LLM_BASE_URL, LLM_MODEL
./run_experiments.sh --up-only
```

`--up-only` builds the image, starts MySQL, loads the SQL data, and starts all
three APIs. It makes no LLM request. To run the 60-task travel sample, set
`RUN_TRAVEL=1` in `exp_config.local` or use:

```bash
./run_experiments.sh --run-travel
```

Generation artifacts are written below `TRAVEL_OUTPUT_DIR/seed-<seed>/`.
The launcher passes `DIAG_SEED`, the task file, the runtime `rules.md`, the API
URL, EEPI/MACS round limits, and early-stop configuration explicitly.

Stop the deployment with:

```bash
./scripts/stop_experiments.sh
```

## 2. One deployment, three APIs

`docker-compose.yml` starts one MySQL instance and three independent FastAPI
services:

| Service | Default host port | Data |
|---|---:|---|
| Travel API | `8012` | the complete travel POI SQL environment |
| Job-Shop API | `8021` | 15 expanded MCIO tasks |
| Bin Packing API | `8022` | 15 expanded MCIO tasks |
| MySQL | `3407` | travel database plus `mcio` database |

The expanded-domain records are fully materialized in
`data/mcio_extensions.sql`. The SQL stores public task/view/event JSON and
separate evaluator-side `reference_json` and `stale_json` columns. The public
routes never return those two columns. A separate idempotent `mcio-init`
Compose service loads the expanded SQL after MySQL is reachable, so a fresh
clone does not depend on MySQL init-file ordering.

Public expanded routes are:

```text
GET /health
GET /tasks
GET /tasks/{task_id}/view          # current v1; static tasks fall back to v0
GET /tasks/{task_id}/view?version=0
GET /tasks/{task_id}/events
```

## 3. Travel 60-task sample and evaluation

The authoritative sample task table is:

```text
data/travel_public_60/tasks.json
```

It preserves the original benchmark question IDs. The corresponding gold
reference records are in:

```text
data/travel_public_60/gold_reference/id_<question_id>.json
```

The evaluation implementation is included in
`benchmark/evaluate/evaluate.py`. It validates all 60 task IDs and gold
schemas, performs API preflight, and records missing/failed predictions rather
than silently changing the denominator. Example:

```bash
uv run python benchmark/evaluate/evaluate.py \
  --pred_path output/public_review/seed-42/<run>/predict.json \
  --tasks_path data/travel_public_60/tasks.json \
  --gold_path data/travel_public_60/gold_reference \
  --url http://localhost:8012 \
  --save_path output/public_review/seed-42/evaluation
```

The released evaluator is the runnable gold **evaluation code**. It does not
execute or require a hidden gold solution program. Current repository metrics
use the documented travel evaluator protocol; this review package is intended
to make code, data, environment, and scoring inspectable, not to claim a new
benchmark score from only 60 tasks.

## 4. Expanded MCIO: Job-Shop and Bin Packing

The original MCIO-style method entry point is:

```bash
uv run python scripts/run_mcio_eepi_macs.py \
  --domain scheduling \
  --api-url http://localhost:8021 \
  --rules-path domains/scheduling/rules.md

uv run python scripts/run_mcio_eepi_macs.py \
  --domain binpacking \
  --api-url http://localhost:8022 \
  --rules-path domains/binpacking/rules.md
```

The runner follows the MCIO input convention: domain background and output
requirements are supplied through a `rules.md` file. It writes one isolated
artifact directory per task under the selected `--output` directory, including
request logs, feedback, code, and terminal status. It reads evaluator-side
records from the local MySQL port (`3407` by default; override with
`--db-port`) while candidates receive only the public API task/view/event
data. It does not read local reference/stale files; the evaluator-side API
loader keeps those records out of candidate feedback.

- Job-Shop: `FT06`, `LA01`, and `LA02`, each with static and event views
  where applicable (15 task records total);
- Bin Packing: `BP01`, `BP02`, and `BP03`, each with static and event views
  where applicable (15 task records total).

## 5. License

Python source code is released under the MIT License in [`LICENSE`](LICENSE).
The public sample data, SQL, gold references, evaluation specs, and domain
rules are released under CC BY 4.0 in
[`LICENSE-DATA.md`](LICENSE-DATA.md). Third-party dependencies and container
images keep their own licenses. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
for dependency, SCIP, and container-image attribution boundaries.

## 6. Repository layout

```text
src/                         EEPI+MACS and public MCIO adapters
src/prompts/common_core.md   shared method prompt
benchmark/evaluate/          60-task travel evaluator
data/travel_public_60/       partial travel task/gold package
data/mcio_extensions.sql     complete 30-task MCIO SQL seed
domains/*/rules.md           runtime domain rules
benchmark/env/server/        travel FastAPI environment
Dockerfile                   API image
docker-compose.yml           MySQL + three APIs
run_experiments.sh           one-click deployment/sample launcher
```

The public repository is a research-review artifact. Credentials, generated
outputs, and local configuration must remain untracked.
