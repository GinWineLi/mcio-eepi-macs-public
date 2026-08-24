"""主入口：CLI 解析、资源加载、流水线分发（无抽象层）。

用法：
    python -m src.main generate --pipeline paper --eepi-rounds 5 --early-stop --ids 1,4
    python -m src.main eval --pred_path <dir> --gold_path <dir> --api_url <url>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import get_config
from .eepi.ablation import TERMINATION_CHOICES, VARIANT_CHOICES


def load_resources(conf):
    """加载公开任务和运行时规则。"""
    tasks = json.loads(conf.tasks_file.read_text(encoding="utf-8"))
    rule = conf.rule_file.read_text(encoding="utf-8") if conf.rule_file.exists() else ""
    return tasks, rule



def cmd_generate(args):
    conf = get_config()
    paths = conf["paths"]
    if args.tasks_path:
        paths.tasks_file = Path(args.tasks_path)
    if args.rules_path:
        paths.rule_file = Path(args.rules_path)
    if args.output_dir:
        paths.generate_dir = Path(args.output_dir)
    tasks, rule = load_resources(paths)
    if args.pipeline == "paper":
        from .pipelines import paper
        paper.run(args, conf, tasks, rule)
    else:
        raise SystemExit("公开评审包只包含 EEPI+MACS paper 流水线")


def cmd_eval(args):
    """评估入口 -> 委托 benchmark/evaluate 的评估器。"""
    print("评估入口已就绪。请使用 benchmark/evaluate/evaluate.py 运行评估。")
    print(f"  --pred_path {args.pred_path} --gold_path {args.gold_path} --url {args.api_url}")


def parse_args():
    p = argparse.ArgumentParser(prog="src", description="EEPI+MACS 端到端生成")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="生成求解代码")
    g.add_argument("--pipeline", choices=("paper",), default="paper",
                   help="论文版 EEPI+MACS")
    g.add_argument("--ids", default=None, help="任务 ID 列表，逗号分隔（如 1,4,15；默认全部）")
    g.add_argument("--rounds", type=int, default=10, help="OA 修复最大轮数")
    g.add_argument("--eepi-rounds", type=int, default=10, choices=(1, 3, 5, 10),
                   help="EEPI 最大交互轮数（支持 1/3/5/10 轮 checkpoint）")
    g.add_argument("--eepi-variant", choices=VARIANT_CHOICES, default="full",
                   help="EEPI 消融变体：full/no-feedback-to-llm/no-history")
    g.add_argument("--eepi-termination", choices=TERMINATION_CHOICES, default="adaptive",
                   help="EEPI 停止策略：adaptive/force-to-max/exact-n")
    g.add_argument("--early-stop", action="store_true", help="EEPI/MACS 允许提前停止（默认关）")
    g.add_argument("--no-early-stop", dest="early_stop", action="store_false")
    g.add_argument("--workers", type=int, default=None, help="并发数（默认 3）")
    g.add_argument("--tasks-path", default=None, help="任务 JSON（默认公开旅行 60 题样本）")
    g.add_argument("--rules-path", default=None, help="运行时 rules.md；也可通过 MCIO_RULES_PATH 指定")
    g.add_argument("--output-dir", default=None, help="生成结果根目录")
    g.add_argument("--api-url", default=None, help="环境 POI API 地址（默认 http://localhost:8012）")
    g.add_argument("--macs-rounds", type=int, default=None,
                   help="MACS 最大迭代轮数（默认 RunConfig.max_rounds=10）")
    g.add_argument("--ablation",
                  choices=("none", "full_macs", "no_cpa", "no_ea", "no_oa",
                           "cpa_no_implicit", "cpa_entity_only", "no_structured_messages",
                           "oa_no_advice", "shared_system_prompt", "p3_off",
                           "minimal_macs", "no_cpa_no_entities",
                           "unstructured_shared_prompt", "shared_full",
                           "no_p3_no_oa", "no_execution_feedback",
                           "shared_full_k1", "shared_full_k3"),
                  default="none",
                  help="MACS 消融（论文表 3）：none=完整 MACS（默认）；full_macs=none 的显式别名（语义完全相同）；"
                       "no_cpa/no_ea/no_oa=旧消融；"
                       "cpa_no_implicit=CPA 只输出题面明确约束+实体，禁止语义推断；"
                       "cpa_entity_only=CPA 只输出实体（约束/目标/评分/预算由 env_state+EEPI 兜底）；"
                       "no_structured_messages=CPA 约束/OA 建议改自由文本（OA stop 保留结构化布尔）；"
                       "oa_no_advice=OA 仍判 stop 但不给优化建议；"
                       "shared_system_prompt=CPA/MA/OA 共用 system prompt；"
                       "p3_off=关闭 env_state P3/实体安全网与代码注入；"
                       "no_p3_no_oa=联合关闭 P3/OA；no_execution_feedback=隐藏详细 EA 反馈；"
                       "shared_full/shared_full_k1/shared_full_k3=统一 Agent 固定迭代消融")
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("eval", help="评估")
    e.add_argument("--pred_path", required=True)
    e.add_argument("--gold_path", default="data/travel_public_60/gold_reference")
    e.add_argument("--api_url", default="http://localhost:8012")
    e.set_defaults(func=cmd_eval)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.func(args)
