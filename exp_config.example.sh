# Copy to exp_config.local and edit. Never commit exp_config.local.

# OpenAI-compatible endpoint for EEPI+MACS. The key stays local.
export DASHSCOPE_API_KEY="replace-me"
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_MODEL="replace-me"

# Reproducibility and launcher defaults.
export SEEDS="42"
export TRAVEL_WORKERS="1"
export EEPI_ROUNDS="10"
export MACS_ROUNDS="10"
export EARLY_STOP="1"
export TRAVEL_TASKS="data/travel_public_60/tasks.json"
export TRAVEL_RULES="domains/travel/rules.md"
export TRAVEL_API_URL="http://localhost:8012"
export TRAVEL_OUTPUT_DIR="output/public_review"

# Deployment ports. The expanded APIs use one MySQL instance internally.
export MYSQL_PORT="3407"
export TRAVEL_API_PORT="8012"
export SCHEDULING_API_PORT="8021"
export BINPACKING_API_PORT="8022"
export MYSQL_ROOT_PASSWORD="public-review-root"

# Set RUN_TRAVEL=1 to launch the 60-task sample after the API preflight.
export RUN_TRAVEL="0"
