# lp_tools.py
#
# Linear programming: HiGHS wrapper, two-phase simplex with full trace, and a
# solution validator.

import time
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel  # required by fastmcp for structured output
from scipy.optimize import linprog

from .core import serve


@dataclass
class LPResult:
    x: np.ndarray
    objective: float
    status: str
    message: str
    duals_ineqlin: Optional[np.ndarray] = None
    duals_eqlin: Optional[np.ndarray] = None
    reduced_costs: Optional[np.ndarray] = None
    slacks: Optional[np.ndarray] = None
    basis: Optional[np.ndarray] = None
    iterations: Optional[int] = None
    runtime: Optional[float] = None


@dataclass
class SimplexIteration:
    iteration: int
    phase: int
    basis: list
    entering: Optional[int]
    leaving: Optional[int]
    pivot_element: Optional[float]
    objective: float
    degenerate: bool


@dataclass
class SimplexTrace:
    iterations: list
    status: str
    x: Optional[np.ndarray]
    objective: Optional[float]
    total_iterations: int
    degenerate_pivots: int
    cycling_detected: bool
    phase1_iterations: int
    phase2_iterations: int


@dataclass
class ValidationReport:
    feasible: bool
    objective: float
    inequality_residuals: Optional[np.ndarray]
    equality_residuals: Optional[np.ndarray]
    bound_violations: np.ndarray
    max_violation: float
    dual_feasible: Optional[bool]
    duality_gap: Optional[float]
    is_vertex: Optional[bool]
    checks: dict = field(default_factory=dict)
    passed: bool = False


# =============================================================================
#  Pydantic output models for tool return types
# =============================================================================
# FastMCP derives `outputSchema` and `structuredContent` from Pydantic models.
# Using a concrete BaseModel (instead of a bare `-> dict`) guarantees that the
# server emits a `structuredContent` payload matching the advertised schema,
# which avoids the "has an output schema but did not return structured content"
# error.

class SimplexIterationModel(BaseModel):
    iteration: int
    phase: int
    basis: list[int]
    entering: Optional[int] = None
    leaving: Optional[int] = None
    pivot_element: Optional[float] = None
    objective: float
    degenerate: bool


class SimplexTraceModel(BaseModel):
    iterations: list[SimplexIterationModel]
    status: str
    x: Optional[list[float]] = None
    objective: Optional[float] = None
    total_iterations: int
    degenerate_pivots: int
    cycling_detected: bool
    phase1_iterations: int
    phase2_iterations: int


def _tolist(arr):
    """JSON-safe conversion: numpy arrays -> list, None -> None."""
    if arr is None:
        return None
    if isinstance(arr, np.ndarray):
        return arr.tolist()
    return list(arr)


# =============================================================================
#  lp_solve
# =============================================================================
@serve.tool
def lp_solve(
    c: list[float],
    A_ub: Optional[list[list[float]]] = None,
    b_ub: Optional[list[float]] = None,
    A_eq: Optional[list[list[float]]] = None,
    b_eq: Optional[list[float]] = None,
    bounds: Optional[list] = None,
    sense: Literal["min", "max"] = "min",
    solver: Literal["highs", "highs-ds", "highs-ipm"] = "highs",
    options: Optional[dict] = None,
) -> dict:
    """Solve a linear program via scipy/HiGHS.

    Minimize (or maximize, if `sense == "max"`) `c @ x` subject to
    `A_ub @ x <= b_ub`, `A_eq @ x == b_eq`, and `bounds`.

    Returns a JSON-serializable dict with keys:
        x, objective, status, message, duals_ineqlin, duals_eqlin,
        reduced_costs (lower bounds), reduced_costs_upper (upper bounds),
        slacks, iterations, runtime.
    """
    c_arr = np.asarray(c, dtype=float).ravel()
    n = len(c_arr)
    sign = 1.0 if sense == "min" else -1.0
    c_eff = sign * c_arr

    def _prep(A, b):
        if A is None or b is None:
            return None, None
        return np.atleast_2d(np.asarray(A, dtype=float)), np.asarray(b, dtype=float).ravel()

    A_ub_, b_ub_ = _prep(A_ub, b_ub)
    A_eq_, b_eq_ = _prep(A_eq, b_eq)
    if bounds is None:
        bounds = [(0.0, None)] * n
    else:
        bounds = [tuple(b) if b is not None else (0.0, None) for b in bounds]

    t0 = time.perf_counter()
    res = linprog(
        c_eff, A_ub=A_ub_, b_ub=b_ub_, A_eq=A_eq_, b_eq=b_eq_,
        bounds=bounds, method=solver, options=options or {},
    )
    rt = time.perf_counter() - t0

    status_map = {0: "optimal", 1: "iteration_limit", 2: "infeasible",
                  3: "unbounded", 4: "numerical_difficulty"}
    status = status_map.get(res.status, "unknown")

    x = np.asarray(res.x, dtype=float) if res.x is not None else np.full(n, np.nan)
    obj = float(sign * res.fun) if res.fun is not None else float("nan")

    duals_ineq = None
    if getattr(res, "ineqlin", None) is not None and res.ineqlin.marginals is not None:
        duals_ineq = sign * np.asarray(res.ineqlin.marginals, dtype=float)
    duals_eq = None
    if getattr(res, "eqlin", None) is not None and res.eqlin.marginals is not None:
        duals_eq = sign * np.asarray(res.eqlin.marginals, dtype=float)

    rc = None
    rc_upper = None
    try:
        lower = getattr(res, "lower", None)
        if lower is not None and lower.marginals is not None:
            rc = sign * np.asarray(lower.marginals, dtype=float)
    except Exception:
        rc = None
    try:
        upper = getattr(res, "upper", None)
        if upper is not None and upper.marginals is not None:
            rc_upper = sign * np.asarray(upper.marginals, dtype=float)
    except Exception:
        rc_upper = None

    slacks = None
    if getattr(res, "slack", None) is not None:
        slacks = np.asarray(res.slack, dtype=float)

    return {
        "x": x.tolist(),
        "objective": obj,
        "status": status,
        "message": res.message,
        "duals_ineqlin": _tolist(duals_ineq),
        "duals_eqlin": _tolist(duals_eq),
        "reduced_costs": _tolist(rc),
        "reduced_costs_upper": _tolist(rc_upper),
        "slacks": _tolist(slacks),
        "iterations": getattr(res, "nit", None),
        "runtime": rt,
    }


# =============================================================================
#  lp_simplex_trace
# =============================================================================
@serve.tool
def lp_simplex_trace(
    c: list[float],
    A_ub: list[list[float]],
    b_ub: list[float],
    A_eq: Optional[list[list[float]]] = None,
    b_eq: Optional[list[float]] = None,
    bounds: Optional[list] = None,
    sense: Literal["min", "max"] = "min",
    pivot_rule: Literal["dantzig", "bland", "first"] = "dantzig",
    tol: float = 1e-9,
    max_iter: int = 10_000,
) -> SimplexTraceModel:
    """Run a two-phase simplex on the given LP and return a full iteration
    trace.

    Minimize (or maximize, if `sense == "max"`) `c @ x` subject to
    `A_ub @ x <= b_ub`, `A_eq @ x == b_eq`, and `bounds`.

    Handles general bound tuples `(lo, hi)` including:
      - `(lo, hi)`  with both finite
      - `(lo, None)` lower-bounded only
      - `(None, hi)` upper-bounded only
      - `(None, None)` free variable (split into y+ - y-)

    Returns a `SimplexTraceModel` with fields: iterations, status, x,
    objective, total_iterations, degenerate_pivots, cycling_detected,
    phase1_iterations, phase2_iterations.

    Per-iteration ``objective`` values are reported in the caller's sense.
    During Phase 1 they are the sum of artificial variables still in the
    basis (a pure feasibility measure). During Phase 2 they are ``c @ x``
    evaluated at the current basic feasible solution, so the final
    iteration's value matches the returned ``objective`` field.
    """
    if pivot_rule not in ("dantzig", "bland", "first"):
        raise ValueError(f"unknown pivot_rule: {pivot_rule}")
    if sense not in ("min", "max"):
        raise ValueError(f"unknown sense: {sense}")

    c = np.asarray(c, dtype=float).ravel()
    n_orig = len(c)
    sign = 1.0 if sense == "min" else -1.0
    c_eff = sign * c

    A_ub = np.atleast_2d(np.asarray(A_ub, dtype=float)) if A_ub is not None else np.zeros((0, n_orig))
    b_ub = np.asarray(b_ub, dtype=float).ravel() if b_ub is not None else np.zeros(0)
    if A_eq is not None:
        A_eq = np.atleast_2d(np.asarray(A_eq, dtype=float))
        b_eq = np.asarray(b_eq, dtype=float).ravel()
    else:
        A_eq = np.zeros((0, n_orig))
        b_eq = np.zeros(0)
    if A_ub.ndim == 1:
        A_ub = A_ub.reshape(1, -1)
    if A_eq.ndim == 1:
        A_eq = A_eq.reshape(1, -1)

    if bounds is None:
        bounds = [(0.0, None)] * n_orig
    if len(bounds) != n_orig:
        raise ValueError("bounds length must match len(c)")

    # --- variable transform: x = T_mat @ y + shift,  y >= 0 ------------------
    shift = np.zeros(n_orig)
    cols = []
    for j, (l, u) in enumerate(bounds):
        e = np.zeros(n_orig)
        if l is None and u is None:
            # free variable -> split into y+ - y-
            e[j] = 1.0; cols.append(e.copy())
            e[j] = -1.0; cols.append(e.copy())
        elif l is None:
            # (None, u): shift by u, column = -e_j so y_j = u - x_j >= 0
            shift[j] = float(u)
            e[j] = -1.0; cols.append(e)
        else:
            # (l, .) or (l, u): shift by l, column = +e_j
            shift[j] = float(l)
            e[j] = 1.0; cols.append(e)
    T_mat = np.array(cols).T if cols else np.zeros((n_orig, 0))
    n = T_mat.shape[1]

    c_std = T_mat.T @ c_eff
    A_ub_std = A_ub @ T_mat
    b_ub_std = b_ub - A_ub @ shift
    A_eq_std = A_eq @ T_mat
    b_eq_std = b_eq - A_eq @ shift

    # Extra <= rows to encode finite upper bounds
    extra_rows, extra_b = [], []
    for j, (l, u) in enumerate(bounds):
        if u is not None:
            extra_rows.append(T_mat[j, :])
            extra_b.append(float(u) - shift[j])
    if extra_rows:
        A_ub_std = np.vstack([A_ub_std, np.array(extra_rows)])
        b_ub_std = np.concatenate([b_ub_std, np.array(extra_b)])

    m_ub = A_ub_std.shape[0]
    m_eq = A_eq_std.shape[0]
    m = m_ub + m_eq

    # Constant offset between the standard-form objective value c_std @ y and
    # the caller's objective c @ x:
    #
    #     c @ x == sign * (c_std @ y) + c @ shift
    #
    # Used to convert per-iteration Phase-2 objectives into the caller's
    # sense, so the trace's last value agrees with the final `objective`.
    obj_offset = float(c @ shift)

    iterations: list[SimplexIteration] = []
    seen_bases: set = set()
    total_iter = 0
    degenerate_count = 0
    cycling = False

    def _reported_objective(obj_row: np.ndarray, phase: int) -> float:
        # `-obj_row[-1]` is the standard-form objective value c_std @ y at
        # the current basis.
        raw = float(-obj_row[-1])
        if phase == 1:
            # Phase 1 minimizes the artificial sum; report that value as-is.
            return raw
        # Phase 2: convert to the caller's objective c @ x, in the caller's
        # sense, using  c @ x == sign * (c_std @ y) + c @ shift.
        return sign * raw + obj_offset

    def _finish(status, it1=0, it2=0, x=None, obj=None):
        return SimplexTraceModel(
            iterations=[
                SimplexIterationModel(
                    iteration=it.iteration,
                    phase=it.phase,
                    basis=list(it.basis),
                    entering=it.entering,
                    leaving=it.leaving,
                    pivot_element=it.pivot_element,
                    objective=it.objective,
                    degenerate=it.degenerate,
                )
                for it in iterations
            ],
            status=status,
            x=_tolist(x),
            objective=obj,
            total_iterations=total_iter,
            degenerate_pivots=degenerate_count,
            cycling_detected=cycling,
            phase1_iterations=it1,
            phase2_iterations=it2,
        )

    # Trivial case: no constraints at all.
    if m == 0:
        if np.any(c_std < -tol):
            return _finish("unbounded")
        y = np.zeros(n)
        x_sol = T_mat @ y + shift
        return _finish("optimal", x=x_sol, obj=float(c @ x_sol))

    # --- build tableau -------------------------------------------------------
    n_art = m_eq + int(np.sum(b_ub_std < 0))
    n_cols = n + m_ub + n_art
    T = np.zeros((m, n_cols + 1))
    basis = np.full(m, -1, dtype=int)
    art_cols = []

    row = 0
    art_cursor = n + m_ub
    for i in range(m_ub):
        if b_ub_std[i] >= -tol:
            T[row, :n] = A_ub_std[i]
            T[row, n + i] = 1.0
            T[row, -1] = max(b_ub_std[i], 0.0)
            basis[row] = n + i
        else:
            T[row, :n] = -A_ub_std[i]
            T[row, n + i] = -1.0
            T[row, art_cursor] = 1.0
            T[row, -1] = -b_ub_std[i]
            basis[row] = art_cursor
            art_cols.append(art_cursor)
            art_cursor += 1
        row += 1
    for i in range(m_eq):
        if b_eq_std[i] >= 0:
            T[row, :n] = A_eq_std[i]
            T[row, art_cursor] = 1.0
            T[row, -1] = b_eq_std[i]
        else:
            T[row, :n] = -A_eq_std[i]
            T[row, art_cursor] = 1.0
            T[row, -1] = -b_eq_std[i]
        basis[row] = art_cursor
        art_cols.append(art_cursor)
        art_cursor += 1
        row += 1

    # --- core pivoting loop --------------------------------------------------
    def _run_phase(cost_vec, phase, allowed_cols):
        nonlocal total_iter, degenerate_count, cycling
        obj_row = np.zeros(n_cols + 1)
        obj_row[:n_cols] = cost_vec
        for i in range(m):
            cb = cost_vec[basis[i]]
            if abs(cb) > tol:
                obj_row = obj_row - cb * T[i]

        allowed_mask = np.zeros(n_cols, dtype=bool)
        allowed_mask[allowed_cols] = True
        phase_iters = 0

        while total_iter < max_iter:
            rc = obj_row[:n_cols]
            rc_masked = np.where(allowed_mask, rc, np.inf)
            neg = np.where(rc_masked < -tol)[0]
            if len(neg) == 0:
                return "optimal", phase_iters, obj_row

            if pivot_rule == "dantzig":
                enter = int(neg[np.argmin(rc_masked[neg])])
            else:  # bland / first
                enter = int(neg[0])

            col = T[:, enter]
            valid = col > tol
            if not np.any(valid):
                return "unbounded", phase_iters, obj_row

            ratios = np.where(valid, T[:, -1] / np.where(valid, col, 1.0), np.inf)
            minr = float(np.min(ratios))
            tie_tol = tol * max(1.0, abs(minr))
            ties = np.where(ratios <= minr + tie_tol)[0]

            if pivot_rule in ("bland", "first"):
                leave = int(ties[0])
            else:
                leave = int(ties[np.argmin(basis[ties])])

            pivot = T[leave, enter]
            degenerate = abs(T[leave, -1]) <= tol
            if degenerate:
                degenerate_count += 1

            T[leave] = T[leave] / pivot
            for i in range(m):
                if i != leave and abs(T[i, enter]) > tol:
                    T[i] = T[i] - T[i, enter] * T[leave]
            obj_row = obj_row - obj_row[enter] * T[leave]
            basis[leave] = enter

            total_iter += 1
            phase_iters += 1

            bkey = tuple(sorted(basis.tolist()))
            if bkey in seen_bases:
                cycling = True
            seen_bases.add(bkey)

            iterations.append(SimplexIteration(
                iteration=total_iter, phase=phase, basis=basis.tolist(),
                entering=enter, leaving=leave, pivot_element=float(pivot),
                objective=_reported_objective(obj_row, phase),
                degenerate=degenerate,
            ))

        return "iteration_limit", phase_iters, obj_row

    # --- Phase 1 -------------------------------------------------------------
    it1 = 0
    if art_cols:
        cost1 = np.zeros(n_cols)
        cost1[art_cols] = 1.0
        s1, it1, obj_row1 = _run_phase(cost1, 1, np.arange(n_cols))
        if s1 == "iteration_limit":
            return _finish("iteration_limit", it1=it1)
        z1 = -obj_row1[-1]
        feas_tol = 1e-7 * max(
            1.0,
            float(np.linalg.norm(np.concatenate([b_ub_std, b_eq_std]), ord=np.inf))
            if (m_ub + m_eq) else 1.0,
        )
        if z1 > feas_tol:
            return _finish("infeasible", it1=it1)

    # --- Phase 2 -------------------------------------------------------------
    cost2 = np.zeros(n_cols)
    cost2[:n] = c_std
    allowed = np.arange(n + m_ub)  # never re-enter artificials
    s2, it2, _ = _run_phase(cost2, 2, allowed)

    if s2 == "iteration_limit":
        return _finish("iteration_limit", it1=it1, it2=it2)
    if s2 == "unbounded":
        return _finish("unbounded", it1=it1, it2=it2)

    # --- reconstruct solution ------------------------------------------------
    y = np.zeros(n)
    for i in range(m):
        b = basis[i]
        if b < n:
            y[b] = T[i, -1]
    x_sol = T_mat @ y + shift
    obj_val = float(c @ x_sol)
    return _finish("optimal", it1=it1, it2=it2, x=x_sol, obj=obj_val)


# =============================================================================
#  lp_validate_solution
# =============================================================================
@serve.tool
def lp_validate_solution(
    c: list[float],
    x: list[float],
    A_ub: Optional[list[list[float]]] = None,
    b_ub: Optional[list[float]] = None,
    A_eq: Optional[list[list[float]]] = None,
    b_eq: Optional[list[float]] = None,
    bounds: Optional[list] = None,
    sense: Literal["min", "max"] = "min",
    duality_gap: Optional[float] = None,
    tol: float = 1e-6,
) -> dict:
    """Validate a candidate solution `x` for the given LP.

    Checks primal feasibility (inequalities, equalities, bounds), optionally
    checks the duality gap if a dual objective is supplied, and tests whether
    `x` is an extreme point (vertex) of the feasible region.

    Returns a JSON-serializable dict of residuals, the recomputed objective,
    per-check pass/fail flags, and an overall `passed` boolean.
    """
    c = np.asarray(c, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = len(c)
    if len(x) != n:
        raise ValueError("x and c must have the same length")

    checks: dict = {}
    ub_res = None
    eq_res = None

    if A_ub is not None:
        A_ub = np.atleast_2d(np.asarray(A_ub, dtype=float))
        b_ub = np.asarray(b_ub, dtype=float).ravel()
        ub_res = b_ub - A_ub @ x
        checks["inequality_feasible"] = bool(np.all(ub_res >= -tol))
    else:
        checks["inequality_feasible"] = True

    if A_eq is not None:
        A_eq = np.atleast_2d(np.asarray(A_eq, dtype=float))
        b_eq = np.asarray(b_eq, dtype=float).ravel()
        eq_res = A_eq @ x - b_eq
        checks["equality_feasible"] = bool(np.all(np.abs(eq_res) <= tol))
    else:
        checks["equality_feasible"] = True

    if bounds is None:
        bounds = [(0.0, None)] * n
    bviol = np.zeros(n)
    lb_ok = ub_ok = True
    for j, (l, u) in enumerate(bounds):
        if l is not None and x[j] < l - tol:
            lb_ok = False
            bviol[j] = max(bviol[j], l - x[j])
        if u is not None and x[j] > u + tol:
            ub_ok = False
            bviol[j] = max(bviol[j], x[j] - u)
    checks["bounds_feasible"] = lb_ok and ub_ok

    obj = float(c @ x)

    gap = None
    dual_feasible = None
    if duality_gap is not None:
        if sense == "min":
            gap = obj - float(duality_gap)
        else:
            gap = float(duality_gap) - obj
        dual_feasible = bool(abs(gap) <= tol)
        checks["duality_gap_ok"] = dual_feasible

    # Vertex / extreme-point test: active constraint gradients must span R^n
    active_rows = []
    if A_ub is not None:
        for i in range(A_ub.shape[0]):
            if abs(ub_res[i]) <= tol:
                active_rows.append(A_ub[i])
    if A_eq is not None:
        for i in range(A_eq.shape[0]):
            active_rows.append(A_eq[i])
    for j, (l, u) in enumerate(bounds):
        if l is not None and abs(x[j] - l) <= tol:
            e = np.zeros(n); e[j] = 1.0
            active_rows.append(e)
        if u is not None and abs(x[j] - u) <= tol:
            e = np.zeros(n); e[j] = 1.0
            active_rows.append(e)

    is_vertex = None
    if n == 0:
        is_vertex = True
    elif active_rows:
        M = np.asarray(active_rows, dtype=float)
        try:
            rank = np.linalg.matrix_rank(M, tol=tol)
        except Exception:
            rank = -1
        is_vertex = bool(rank == n)
    else:
        is_vertex = False
    checks["is_vertex"] = is_vertex

    max_violation = 0.0
    if ub_res is not None and ub_res.size:
        max_violation = max(max_violation, float(np.max(-ub_res, initial=0.0)))
    if eq_res is not None and eq_res.size:
        max_violation = max(max_violation, float(np.max(np.abs(eq_res), initial=0.0)))
    if bviol.size:
        max_violation = max(max_violation, float(np.max(bviol)))

    feasible = (checks["inequality_feasible"]
                and checks["equality_feasible"]
                and checks["bounds_feasible"])
    passed = feasible and checks.get("duality_gap_ok", True)

    return {
        "feasible": feasible,
        "objective": obj,
        "inequality_residuals": _tolist(ub_res),
        "equality_residuals": _tolist(eq_res),
        "bound_violations": bviol.tolist(),
        "max_violation": max_violation,
        "dual_feasible": dual_feasible,
        "duality_gap": gap,
        "is_vertex": is_vertex,
        "checks": checks,
        "passed": bool(passed),
    }