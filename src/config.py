"""全局配置：模型、路径、运行参数。

设计约定：
- 所有可调参数集中在此，避免像旧版那样硬编码在脚本头部。
- 通过环境变量覆盖（如 DASHSCOPE_API_KEY），未设置时使用默认值。
- 运行时用 `--config`/环境变量覆盖，本文件作为默认值来源。
- Diagnostic/在线运行可使用 `KEY`/`BASE_URL`/`MODEL_NAME`，并兼容原有 `DASHSCOPE_API_KEY`/`LLM_BASE_URL`/`LLM_MODEL`。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# 项目根目录
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class LLMConfig:
    """LLM 调用配置。"""

    api_key: str = field(default_factory=lambda: os.getenv("KEY") or os.getenv("DASHSCOPE_API_KEY", ""))
    # 兼容 DashScope OpenAI 接口；或内网 vLLM 端点
    base_url: str = field(
        default_factory=lambda: os.getenv(
            "BASE_URL", os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        )
    )
    model: str = field(default_factory=lambda: os.getenv("MODEL_NAME") or os.getenv("LLM_MODEL", "deepseek-v3.2"))
    temperature: float = 0.1  # 论文设置：评估时温度 0.1 以获得确定性输出
    max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "65536")))  # 单次请求输出上限；本地 vLLM 需运行时覆盖 LLM_MAX_TOKENS（默认 65536=dashscope）
    timeout: int = 6000


@dataclass
class PathConfig:
    """关键路径。"""

    root: Path = PROJECT_ROOT
    benchmark_dir: Path = PROJECT_ROOT / "benchmark"
    data_dir: Path = PROJECT_ROOT / "data"
    prompts_dir: Path = PROJECT_ROOT / "src" / "prompts"
    # 输出目录（运行期自动创建，加入 .gitignore）
    output_dir: Path = PROJECT_ROOT / "output"
    log_dir: Path = PROJECT_ROOT / "output" / "logs"
    result_dir: Path = PROJECT_ROOT / "output" / "results"
    generate_dir: Path = field(
        default_factory=lambda: Path(os.getenv(
            "TRAVEL_GENERATE_DIR", str(PROJECT_ROOT / "output" / "generate")
        ))
    )  # 生成流水线产物（可由每个诊断 run 隔离覆盖）
    # 数据文件
    tasks_file: Path = data_dir / "travel_public_60" / "tasks.json"  # fixed public 60-task sample
    rule_file: Path = PROJECT_ROOT / "domains" / "travel" / "rules.md"  # runtime travel rules
    gold_entities_dir: Path = data_dir / "travel_public_60" / "gold_reference"
    sql_file: Path = data_dir / "poi_base.sql"  # complete travel environment SQL


@dataclass
class RunConfig:
    """运行参数。"""

    max_rounds: int = 10          # EEPI / MACS 最大迭代轮数（论文：5 与 10）
    max_workers: int = 10         # 并发线程数
    max_retry_on_overflow: int = 3  # 上下文超限重试次数
    max_llm_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "8")))  # 429/5xx/超时的指数退避重试次数（本地 vLLM 并发下 502 偶发，8 次更稳）
    llm_retry_base: float = 2.0   # 指数退避基数（等待 = base^attempt 秒）
    # 共同紧急阈值（仅防失控，不是 matched-compute 预算）
    emergency_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_EMERGENCY_MAX_TOKENS", "500000")))  # provider token 累计紧急阈值（默认 500k，可用 LLM_EMERGENCY_MAX_TOKENS 覆盖）
    emergency_code_processes: int = 20    # 单任务 algorithm code-process launch 上限
    ea_timeout: int = 300         # EA 单次执行超时（秒），SCIP 单次求解秒级
    max_prompt_chars: int = 90000
    preserve_full_code_on_overflow: bool = True
    # 评估权重（论文：alpha = 0.7）
    eval_ar_weight: float = 0.7
    eval_ecr_weight: float = 0.3


def get_config() -> dict:
    """返回一组默认配置（供入口读取）。"""
    return {
        "llm": LLMConfig(),
        "paths": PathConfig(),
        "run": RunConfig(),
    }