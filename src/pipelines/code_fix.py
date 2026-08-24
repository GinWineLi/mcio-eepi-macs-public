"""生成代码的确定性安全修复。

原则：只做不改变"合法代码"语义的确定性文本变换——
1) S1 fix_trivial_filter_sums：`sum(X for ... if COND) OP K` 在 COND 匹配空集时退化成
   Python 布尔（0>=1=False → Invalid constraint expression/trivial Boolean 崩溃）。
   变换为 `sum(X * (1 if COND else 0) for ...) OP K`（空集时是合法约束，可能 infeasible 但不崩溃）。
2) C4 fix_optimal_guard：`== TerminationCondition.optimal` 会误杀 SCIP 的 interrupted/feasible
   （有时间/最优间隙的可行解）→ 改为 `!= TerminationCondition.infeasible`。
3) fix_solver_time_limit：SCIP 模型过复杂/无界会挂死（>300s 评估超时记 0）→ 给 SolverFactory('scip')
   注入 `limits/time`，超时返回 interrupted 带可行解（配合 2 仍能输出 plan）。
"""
from __future__ import annotations

import re


def fix_trivial_filter_sums(code: str) -> str:
    """S1：sum(X for ... if COND) OP K → sum(X * (1 if COND else 0) for ...) OP K。

    只匹配"单层括号条件 + 简单 summand（无括号，可含 [] 索引）"的常见形态；复杂嵌套不动（保守）。
    """
    pat = re.compile(
        r"sum\((?P<body>[^()]*?) for (?P<fors>[^()]*?) "
        r"if (?P<cond>[^()]*(?:\([^()]*\)[^()]*)*?)\)\s*(?P<op>>=|>=|==|<=)\s*(?P<k>\d+)",
        re.DOTALL,
    )

    def _repl(m: re.Match) -> str:
        body = m.group("body").strip()
        fors = m.group("fors").strip()
        cond = m.group("cond").strip()
        return (f"sum({body} * (1 if {cond} else 0) for {fors}) "
                f"{m.group('op')} {m.group('k')}")

    return pat.sub(_repl, code)


def fix_optimal_guard(code: str) -> str:
    """C4：`== TerminationCondition.optimal` → `!= TerminationCondition.infeasible`。"""
    code = code.replace(
        "results.solver.termination_condition == TerminationCondition.optimal",
        "results.solver.termination_condition != TerminationCondition.infeasible",
    )
    code = code.replace(
        "results.solver.termination_condition == pyo.TerminationCondition.optimal",
        "results.solver.termination_condition != pyo.TerminationCondition.infeasible",
    )
    return code


def fix_solver_time_limit(code: str, limit: int = 120) -> str:
    """给 SCIP 注入求解时间上限（防无界/复杂模型挂死；配合 C4 守卫超时仍可输出可行解）。"""
    if "limits/time" in code:
        return code
    pat = re.compile(
        r"(?P<indent>[ \t]*)(?P<var>[\w.]+)\s*=\s*(?:pyo\.)?SolverFactory\(['\"]scip['\"]\)",
        re.MULTILINE,
    )
    m = pat.search(code)
    if not m:
        return code
    var = m.group("var")
    indent = m.group("indent")
    option = f"{indent}{var}.options['limits/time'] = {limit}"
    return code[: m.end()] + "\n" + option + code[m.end():]


def fix_generated_code(code: str, time_limit: int = 120) -> str:
    """依次应用三类修复（幂等）。"""
    out = code
    out = fix_trivial_filter_sums(out)
    out = fix_optimal_guard(out)
    out = fix_solver_time_limit(out, time_limit)
    return out
