
import numpy as np
import pytest
import torch


pytest.importorskip("torch_geometric")

from pufferlib.ocean.smart import distill
from pufferlib.ocean.smart.sim_control import SMARTSimController
from tests.test_smart_distill import _synthetic_scenario, teacher  # noqa: F401 (fixture)


def test_relative_pose_inverts_delta_local_update():
    xy, h = torch.tensor([3.0, -2.0]), torch.tensor(2.5)
    dx, dy, dyaw = 1.7, 0.08, -0.3
    target_xy = xy + torch.stack([h.cos() * dx - h.sin() * dy, h.sin() * dx + h.cos() * dy])
    target_h = distill.wrap_angle(h + dyaw)
    torch.testing.assert_close(distill.relative_pose(xy, h, target_xy, target_h), torch.tensor([dx, dy, dyaw]))


class FakeDriver:
    """One env of simulator-controlled agents integrating delta_local bins (no kinematic constraints)."""

    def __init__(self, scenario, ids, init_steps=0):
        a = scenario["agent"]
        rows = [a["id"].tolist().index(i) for i in ids]
        self.ids = np.array(ids)
        self.init_steps, self.episode_length, self.async_resets = init_steps, 91, True
        self.agent_offsets = [0, len(ids)]
        self.scenario_ids = [scenario["scenario_id"]]
        self.bins = distill.delta_local_bins()
        self.log_x = a["position"][rows, :, 0].double().numpy()
        self.log_y = a["position"][rows, :, 1].double().numpy()
        self.log_h = a["heading"][rows].double().numpy()
        self.reset()

    def reset(self):
        t = self.init_steps
        self.tick, self.map_ids = 0, [0]
        self.x, self.y, self.h = self.log_x[:, t].copy(), self.log_y[:, t].copy(), self.log_h[:, t].copy()

    def get_global_agent_state(self):
        return {"x": self.x.copy(), "y": self.y.copy(), "heading": self.h.copy(), "id": self.ids}

    def step(self, actions):
        dx, dy, dyaw = (lo + actions[:, i] * (hi - lo) / (n - 1) for i, (lo, hi, n) in enumerate(self.bins))
        c, s = np.cos(self.h), np.sin(self.h)
        self.x, self.y, self.h = self.x + c * dx - s * dy, self.y + s * dx + c * dy, self.h + dyaw
        self.tick += 1


def test_controller_closed_loop_in_simulator(teacher):  # noqa: F811
    scenario = _synthetic_scenario(seed=1, n_agent=5, scenario_id="s0")
    ids = [100, 101, 102, 777]  # 777: simulator agent without a catk counterpart
    driver = FakeDriver(scenario, [i for i in ids if i != 777])
    driver.ids = np.array(ids)
    for k in ("log_x", "log_y", "log_h"):  # 777 starts somewhere on the map
        setattr(driver, k, np.concatenate([getattr(driver, k), getattr(driver, k)[:1]]))
    driver.agent_offsets = [0, len(ids)]
    driver.reset()

    torch.manual_seed(0)
    ctrl = SMARTSimController(teacher, {"criterium": "argmax"}, scene_loader=lambda sid: scenario)
    zero = ctrl.zero_action
    for t in range(20):
        actions = ctrl.policy_actions(driver)
        assert actions.shape == (4, 3) and (actions >= 0).all()
        assert (actions[3] == zero).all()  # no SMART counterpart -> zero action
        if t == 9:  # log-following warm-up before SMART's first query (t = 10)
            err = np.hypot(driver.x[:3] - driver.log_x[:3, t], driver.y[:3] - driver.log_y[:3, t])
            assert err.max() < 0.3
        if t == 12:  # the simulator removes agent 101 (parks it at INVALID_POSITION)
            driver.x[1] = driver.y[1] = -10000.0
        driver.step(actions)
        if t >= 13:
            assert (actions[1] == zero).all() and not ctrl.envs[0]["valid"][1, t].item()
    assert ctrl.query_t == 15 and ctrl.stats["smart_agents"] == 3 and ctrl.stats["missing_in_catk"] == 1
    assert not (actions[0] == zero).all()  # SMART keeps driving the remaining agents

    driver.reset()  # Python reset -> controller restarts the episode
    ctrl.policy_actions(driver)
    assert ctrl.t == 1 and ctrl.query_t is None
