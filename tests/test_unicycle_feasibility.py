"""Tests for the unicycle kinematic-feasibility diagnostic.

Most of the orchestration logic (looping over agents/rollouts/steps, validity
masking, shape handling) is exercised with a stub solver so these tests run
without acados installed. A couple of tests additionally exercise the real
``acados_template``-backed solver, skipped automatically when acados isn't
available in this environment.
"""

import unittest
import unittest.mock

import numpy as np

from pufferlib.ocean.benchmark import unicycle_feasibility


def _acados_available():
    try:
        import acados_template  # noqa: F401
    except ImportError:
        return False
    return True


class _StubSolver:
    """Duck-typed stand-in for UnicycleFeasibilitySolver.solve, bounding v and omega."""

    def __init__(self, dt=0.1, v_max=10.0, omega_max=20.0):
        self.dt = dt
        self.v_max = v_max
        self.omega_max = omega_max
        self.calls = []

    def solve(self, x0, x1):
        self.calls.append((np.array(x0), np.array(x1)))
        dist = np.linalg.norm(x1[:2] - x0[:2])
        dtheta = x1[2] - x0[2]
        v = np.clip(dist / self.dt, -self.v_max, self.v_max)
        omega = np.clip(dtheta / self.dt, -self.omega_max, self.omega_max)
        theta = x0[2]
        x_pred = x0 + self.dt * np.array([v * np.cos(theta), v * np.sin(theta), omega])
        return x_pred, np.array([v, omega]), 0


class TestComputeFeasibilityResiduals(unittest.TestCase):
    def test_feasible_straight_line_has_near_zero_residual(self):
        # Constant-velocity straight-line motion along the heading direction is
        # exactly unicycle-feasible for any dt within the speed bound.
        dt = 0.1
        v = 2.0
        n_steps = 5
        t = np.arange(n_steps) * dt
        x = (v * t)[None, None, :]
        y = np.zeros_like(x)
        heading = np.zeros_like(x)

        residuals = unicycle_feasibility.compute_feasibility_residuals(
            x, y, heading, dt=dt, solver=_StubSolver(dt=dt)
        )

        self.assertEqual(residuals.shape, (1, 1, n_steps - 1))
        np.testing.assert_allclose(residuals, 0.0, atol=1e-8)

    def test_infeasible_lateral_jump_has_positive_residual(self):
        # A large instantaneous sideways jump cannot be produced by forward motion
        # plus yaw rate alone within one small dt, so the residual should be > 0.
        dt = 0.1
        x = np.array([[[0.0, 0.0]]])
        y = np.array([[[0.0, 50.0]]])  # impossible lateral jump in one 0.1s step
        heading = np.array([[[0.0, 0.0]]])

        residuals = unicycle_feasibility.compute_feasibility_residuals(
            x, y, heading, dt=dt, solver=_StubSolver(dt=dt, v_max=10.0, omega_max=20.0)
        )

        self.assertEqual(residuals.shape, (1, 1, 1))
        self.assertGreater(residuals[0, 0, 0], 1.0)

    def test_non_finite_states_are_skipped(self):
        dt = 0.1
        x = np.array([[[0.0, np.nan, 1.0]]])
        y = np.array([[[0.0, 0.0, 1.0]]])
        heading = np.array([[[0.0, 0.0, 0.0]]])
        solver = _StubSolver(dt=dt)

        residuals = unicycle_feasibility.compute_feasibility_residuals(x, y, heading, dt=dt, solver=solver)

        self.assertEqual(residuals.shape, (1, 1, 2))
        self.assertTrue(np.isnan(residuals[0, 0, 0]))
        self.assertTrue(np.isnan(residuals[0, 0, 1]))
        self.assertEqual(len(solver.calls), 0)

    def test_reuses_the_provided_solver_instance(self):
        dt = 0.1
        solver = _StubSolver(dt=dt)
        x = np.zeros((2, 1, 3))
        y = np.zeros((2, 1, 3))
        heading = np.zeros((2, 1, 3))

        unicycle_feasibility.compute_feasibility_residuals(x, y, heading, dt=dt, solver=solver)

        # 2 agents x 1 rollout x 2 transitions = 4 solves, all against the same solver.
        self.assertEqual(len(solver.calls), 4)


@unittest.skipUnless(_acados_available(), "acados_template is not installed in this environment")
class TestRealAcadosSolver(unittest.TestCase):
    def test_solve_matches_reference_script_example(self):
        solver = unicycle_feasibility.UnicycleFeasibilitySolver()
        x0 = np.array([0.0, 0.0, 0.0])
        x1 = np.array([1.0, 1.0, np.pi / 2])

        x_pred, u, status = solver.solve(x0, x1)

        self.assertEqual(status, 0)
        self.assertEqual(x_pred.shape, (3,))
        self.assertLessEqual(abs(u[0]), unicycle_feasibility.V_MAX + 1e-6)
        self.assertLessEqual(abs(u[1]), unicycle_feasibility.OMEGA_MAX + 1e-6)


class TestMissingAcados(unittest.TestCase):
    @unittest.skipIf(_acados_available(), "acados_template is installed; import-guard path isn't exercised")
    def test_missing_acados_raises_helpful_error(self):
        with self.assertRaises(ImportError):
            unicycle_feasibility.UnicycleFeasibilitySolver()


class TestEvaluatorUnicycleFeasibilityColumns(unittest.TestCase):
    def _make_evaluator(self):
        from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

        config = {"eval": {"wosac_unicycle_feasibility_check": True}}
        return WOSACEvaluator(config)

    def test_masks_invalid_and_post_done_transitions(self):
        evaluator = self._make_evaluator()

        # 1 agent, 2 rollouts, 5 steps -> 4 transitions.
        sim_x = np.zeros((1, 2, 5))
        sim_y = np.zeros((1, 2, 5))
        sim_heading = np.zeros((1, 2, 5))
        # Last step invalid for both rollouts (ref_valid has rollout dim 1) -> last transition masked.
        ref_valid = np.array([[[True, True, True, True, False]]])
        dones = np.array(
            [
                [
                    [False, False, False, False, False],  # rollout 0: nothing done
                    [False, False, True, True, True],  # rollout 1: done from step 2 onward
                ]
            ]
        )

        # (1 agent, 2 rollouts, 4 transitions)
        fixed_residuals = np.array([[[1.0, 2.0, 3.0, 1000.0], [1.0, 2.0, 1000.0, 1000.0]]])
        with (
            unittest.mock.patch(
                "pufferlib.ocean.benchmark.unicycle_feasibility.UnicycleFeasibilitySolver",
                return_value=object(),
            ),
            unittest.mock.patch(
                "pufferlib.ocean.benchmark.unicycle_feasibility.compute_feasibility_residuals",
                return_value=fixed_residuals,
            ),
        ):
            columns = evaluator._compute_unicycle_feasibility_columns(sim_x, sim_y, sim_heading, ref_valid, dones)

        # Rollout 0: transitions 0,1,2 valid (transition 3 masked by ref_valid) -> mean=2.0, max=3.0
        # Rollout 1: transitions 0,1 valid (transition 2 masked by done-at-step-2,
        #            transition 3 masked by both) -> mean=1.5, max=2.0
        expected_mean = np.mean([2.0, 1.5])
        expected_max = np.mean([3.0, 2.0])
        self.assertAlmostEqual(columns["unicycle_residual_mean"][0], expected_mean)
        self.assertAlmostEqual(columns["unicycle_residual_max"][0], expected_max)

    def test_builds_solver_once_and_reuses_it(self):
        evaluator = self._make_evaluator()
        sim_x = np.zeros((1, 1, 2))
        sim_y = np.zeros((1, 1, 2))
        sim_heading = np.zeros((1, 1, 2))
        ref_valid = np.array([[[True, True]]])
        dones = np.array([[[False, False]]])

        with unittest.mock.patch(
            "pufferlib.ocean.benchmark.unicycle_feasibility.UnicycleFeasibilitySolver"
        ) as solver_cls, unittest.mock.patch(
            "pufferlib.ocean.benchmark.unicycle_feasibility.compute_feasibility_residuals",
            return_value=np.zeros((1, 1, 1)),
        ):
            evaluator._compute_unicycle_feasibility_columns(sim_x, sim_y, sim_heading, ref_valid, dones)
            evaluator._compute_unicycle_feasibility_columns(sim_x, sim_y, sim_heading, ref_valid, dones)

        solver_cls.assert_called_once()


if __name__ == "__main__":
    unittest.main()
