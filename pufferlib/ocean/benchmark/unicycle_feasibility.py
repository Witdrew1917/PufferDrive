"""Unicycle kinematic-feasibility diagnostic for WOSAC.

Policies in PufferDrive are typically trained with ``dynamics_model=delta_local``:
each action is applied directly as a state delta ``(dx, dy, dtheta)``, with no
guarantee that the implied motion is reachable by a vehicle with bounded forward
speed and yaw rate over one fixed timestep.

This module measures that gap. For every consecutive pair of states in an
already-simulated trajectory, ``x0 = (x, y, theta)`` at step ``t`` and
``x1 = (x, y, theta)`` at step ``t + 1`` (the state the policy actually produced),
we solve a one-step unicycle optimal-control problem for the constant control
``u = (v, omega)``, applied over a fixed ``dt``, that minimizes
``||x(dt) - x1||^2`` subject to ``xdot = v * cos(theta)``, ``ydot = v * sin(theta)``,
``thetadot = omega``, with ``|v| <= v_max`` and ``|omega| <= omega_max``.

The residual ``||x_pred - x1||`` quantifies how far the policy's raw delta_local
trajectory is from what a realistic unicycle-constrained vehicle could actually
track. This is a diagnostic only: it does not participate in the WOSAC realism
meta-score (same precedent as ``ade``/``min_ade`` in ``metrics.py``).

Building an ``AcadosOcpSolver`` compiles C code, so the solver is built once
(not per call) and reused across all (agent, rollout, step) transitions, with
``x0``/``x1`` updated in place via ``constraints_set``/``cost_set``.

Requires ``acados_template`` and a working acados installation
(``ACADOS_SOURCE_DIR`` pointing at a built acados; see
https://docs.acados.org/installation/). This is a C-toolchain build, not a
plain ``pip install``, so importing this module raises a clear error if acados
isn't available rather than failing at package-import time.
"""

import numpy as np

# Defaults matching the reference one-step unicycle solver.
DT = 0.1
V_MAX = 10.0
OMEGA_MAX = 20.0


def _import_acados():
    try:
        from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
        from casadi import SX, vertcat, sin, cos
    except ImportError as error:
        raise ImportError(
            "The unicycle feasibility diagnostic requires acados and acados_template. "
            "Install a built acados (https://docs.acados.org/installation/), set "
            "ACADOS_SOURCE_DIR, then `pip install acados_template`."
        ) from error
    return AcadosModel, AcadosOcp, AcadosOcpSolver, SX, vertcat, sin, cos


def export_unicycle_model():
    """Build the CasADi unicycle model used by the one-step feasibility solver."""
    AcadosModel, _, _, SX, vertcat, sin, cos = _import_acados()

    # states: x, y, theta
    x = SX.sym("x")
    y = SX.sym("y")
    theta = SX.sym("theta")
    x_full = vertcat(x, y, theta)

    # controls: forward velocity v, yaw rate omega
    v = SX.sym("v")
    omega = SX.sym("omega")
    u = vertcat(v, omega)

    xdot_full = SX.sym("xdot_full", 3)

    f_expl = vertcat(v * cos(theta), v * sin(theta), omega)

    model = AcadosModel()
    model.f_impl_expr = xdot_full - f_expl
    model.f_expl_expr = f_expl
    model.x = x_full
    model.xdot = xdot_full
    model.u = u
    model.name = "unicycle_feasibility"

    return model


class UnicycleFeasibilitySolver:
    """Persistent one-step unicycle optimal-control solver.

    Builds a single ``AcadosOcpSolver`` (horizon = 1, fixed ``dt``) once and
    reuses it across calls, updating the initial condition and terminal
    reference in place. Rebuilding the solver per call (as in a naive
    translation of the original script) recompiles C code every time and is
    infeasible inside a metrics loop called thousands of times.
    """

    def __init__(self, dt: float = DT, v_max: float = V_MAX, omega_max: float = OMEGA_MAX, json_file: str = None):
        _, AcadosOcp, AcadosOcpSolver, *_ = _import_acados()

        self.dt = dt
        self.v_max = v_max
        self.omega_max = omega_max

        model = export_unicycle_model()
        nx = model.x.rows()  # 3: [x, y, theta]
        nu = model.u.rows()  # 2: [v, omega]

        ocp = AcadosOcp()
        ocp.model = model

        # single shooting interval of fixed physical length dt
        ocp.solver_options.N_horizon = 1
        ocp.solver_options.tf = dt

        # --- cost: minimize ||x(dt) - x1||^2 ---
        ocp.cost.cost_type_e = "LINEAR_LS"
        ocp.cost.Vx_e = np.eye(nx)
        ocp.cost.W_e = np.eye(nx)
        ocp.cost.yref_e = np.zeros(nx)

        # acados requires a path cost stage too (N=1 -> one path stage before
        # the terminal one); give it zero weight so it has no effect.
        ocp.cost.cost_type = "LINEAR_LS"
        ocp.cost.Vx = np.zeros((nu, nx))
        ocp.cost.Vu = np.eye(nu)
        ocp.cost.W = np.zeros((nu, nu))
        ocp.cost.yref = np.zeros(nu)

        # --- initial condition: x(0) = x0 (updated per call) ---
        ocp.constraints.idxbx_0 = np.array([0, 1, 2])
        ocp.constraints.lbx_0 = np.zeros(nx)
        ocp.constraints.ubx_0 = np.zeros(nx)

        # --- control bounds ---
        ocp.constraints.idxbu = np.array([0, 1])
        ocp.constraints.lbu = np.array([-v_max, -omega_max])
        ocp.constraints.ubu = np.array([v_max, omega_max])

        # --- solver options ---
        ocp.solver_options.qp_solver = "FULL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.sim_method_num_steps = 2
        ocp.solver_options.nlp_solver_type = "SQP"
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.solver_options.print_level = 0

        self.ocp_solver = AcadosOcpSolver(ocp, json_file=json_file or "unicycle_feasibility.json", verbose=False)

    def solve(self, x0: np.ndarray, x1: np.ndarray):
        """Solve for the control that best reaches ``x1`` from ``x0`` after ``dt``.

        Args:
            x0: array [x, y, theta], the current state.
            x1: array [x, y, theta], the target (next) state.

        Returns:
            (x_pred, u, status) where ``x_pred`` is the state reached after
            applying the solved control ``u = [v, omega]`` for ``dt``, and
            ``status`` is the acados solver status (0 == converged).
        """
        x0 = np.asarray(x0, dtype=np.float64)
        x1 = np.asarray(x1, dtype=np.float64)

        # Update initial condition and terminal reference in place (no rebuild).
        self.ocp_solver.constraints_set(0, "lbx", x0)
        self.ocp_solver.constraints_set(0, "ubx", x0)
        self.ocp_solver.cost_set(1, "yref", x1)

        # Warm start: straight-line distance / dt, heading rate dtheta/dt.
        dist = np.linalg.norm(x1[:2] - x0[:2])
        dtheta = x1[2] - x0[2]
        v_guess = np.clip(dist / self.dt, -self.v_max, self.v_max)
        omega_guess = np.clip(dtheta / self.dt, -self.omega_max, self.omega_max)
        self.ocp_solver.set(0, "x", x0)
        self.ocp_solver.set(1, "x", x1)
        self.ocp_solver.set(0, "u", np.array([v_guess, omega_guess]))

        status = self.ocp_solver.solve()

        x_pred = self.ocp_solver.get(1, "x")
        u = self.ocp_solver.get(0, "u")

        return x_pred, u, status


def compute_feasibility_residuals(
    x: np.ndarray,
    y: np.ndarray,
    heading: np.ndarray,
    dt: float = DT,
    v_max: float = V_MAX,
    omega_max: float = OMEGA_MAX,
    solver: UnicycleFeasibilitySolver = None,
):
    """Compute per-transition unicycle feasibility residuals for simulated trajectories.

    For every consecutive pair of steps ``(t, t + 1)``, treats the trajectory's
    own state at ``t + 1`` as the target ``x1`` and solves for the closest
    unicycle-feasible state reachable from the state at ``t``. The residual is
    the Euclidean distance (in x, y) between the reachable state and ``x1``.

    Args:
        x, y, heading: float arrays of shape ``(n_agents, n_rollouts, n_steps)``.
        dt: fixed step duration in seconds (must match the simulation step).
        v_max, omega_max: control bounds.
        solver: optional pre-built ``UnicycleFeasibilitySolver`` to reuse across
            calls (e.g. across batches); one is created and reused internally
            otherwise.

    Returns:
        residuals: float array of shape ``(n_agents, n_rollouts, n_steps - 1)``
            with ``residuals[..., t] = ||x_pred - x1||`` for the transition from
            step ``t`` to step ``t + 1``.
    """
    if solver is None:
        solver = UnicycleFeasibilitySolver(dt=dt, v_max=v_max, omega_max=omega_max)

    n_agents, n_rollouts, n_steps = x.shape
    residuals = np.full((n_agents, n_rollouts, n_steps - 1), np.nan, dtype=np.float64)

    for agent_idx in range(n_agents):
        for rollout_idx in range(n_rollouts):
            for t in range(n_steps - 1):
                x0 = np.array(
                    [x[agent_idx, rollout_idx, t], y[agent_idx, rollout_idx, t], heading[agent_idx, rollout_idx, t]]
                )
                x1 = np.array(
                    [
                        x[agent_idx, rollout_idx, t + 1],
                        y[agent_idx, rollout_idx, t + 1],
                        heading[agent_idx, rollout_idx, t + 1],
                    ]
                )
                if not np.all(np.isfinite(x0)) or not np.all(np.isfinite(x1)):
                    continue
                x_pred, _u, _status = solver.solve(x0, x1)
                residuals[agent_idx, rollout_idx, t] = np.linalg.norm(x_pred[:2] - x1[:2])

    return residuals
