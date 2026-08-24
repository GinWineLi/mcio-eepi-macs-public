from __future__ import annotations

"""Solver entry used by generated candidates; parameters are intentionally fixed."""

from ortools.sat.python import cp_model

SOLVER_TIME_LIMIT_SECONDS = 60.0
SOLVER_WORKERS = 1
SOLVER_SEED = 42


def solve_cp_model(model: cp_model.CpModel) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = SOLVER_TIME_LIMIT_SECONDS
    solver.parameters.num_search_workers = SOLVER_WORKERS
    solver.parameters.random_seed = SOLVER_SEED
    solver.Solve(model)
    return solver
