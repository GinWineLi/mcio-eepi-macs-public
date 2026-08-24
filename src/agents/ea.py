"""EA：执行智能体。

论文对应：Log^(q) = EA(Y^(q))，在沙箱中执行代码并收集
可行性状态、求解器收敛信号、目标值、约束违反诊断与运行统计。
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field


@dataclass
class ExecutionResult:
    """EA 执行结果。"""

    ok: bool = False              # 是否可执行且求解成功
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    feedback: str = ""            # 结构化失败反馈（供 OA 使用）
    cost_time: float = 0.0


class ExecutionAgent:
    """执行智能体：在本地沙箱运行生成代码并给出反馈。"""

    def __init__(self, timeout: int = 6000):
        self.timeout = timeout

    def execute(self, code_path: str) -> ExecutionResult:
        """运行代码。

        判定标准（与旧版一致）：Python 退出码 0 且输出含
        "optimal solution found"。
        """
        import time

        t0 = time.time()
        try:
            result = subprocess.run(
                [sys.executable, code_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(ok=False, feedback="执行超时", returncode=-1)
        except Exception as e:  # noqa: BLE001
            return ExecutionResult(ok=False, feedback=f"系统执行异常: {e}", returncode=-1)

        cost = time.time() - t0
        stdout_low = result.stdout.lower()
        stderr = result.stderr

        if result.returncode == 0 and "optimal solution found" in stdout_low:
            return ExecutionResult(
                ok=True, returncode=result.returncode,
                stdout=result.stdout, stderr=stderr, cost_time=cost,
            )

        feedback = f"【执行状态】: 退出码 {result.returncode}\n"
        if stderr:
            feedback += f"【错误堆栈Stderr】:\n{stderr}\n"
        if "infeasible" in stdout_low:
            feedback += "【求解状态】: Infeasible (无解)。请检查约束是否冲突或过于苛刻。\n"
        elif "optimal solution found" not in stdout_low:
            feedback += "【求解状态】: 未找到最优解。请检查输出日志。\n"
        return ExecutionResult(
            ok=False, returncode=result.returncode,
            stdout=result.stdout, stderr=stderr, feedback=feedback, cost_time=cost,
        )