from types import SimpleNamespace

import pytest
import torch

from pufferlib.ocean.torch import DX_VALUES, JERK_LAT, JERK_LONG, MAX_SPEED, YAW_VALUES, DifferentiatedBCPolicy
from pufferlib.ocean.drive import binding

DT = 0.1
# Small stand-in env: jerk ego + navigation ego, 2 partners, 3 road objects, trailing waypoints + PID targets
ENV = SimpleNamespace(
    dt=DT,
    ego_features=binding.EGO_FEATURES_JERK + binding.NAVIGATION_EGO_FEATURES,
    max_partner_objects=2,
    partner_features=binding.PARTNER_FEATURES,
    max_road_objects=3,
    road_features=binding.ROAD_FEATURES,
)
N_EXTRA = 2 * binding.PARTNER_FEATURES + 3 * binding.ROAD_FEATURES
N_TRAILING = 7  # Waypoints + PID targets, dropped by the wrapper


def _policy(stub=None, **kwargs):
    policy = DifferentiatedBCPolicy(ENV, **kwargs)
    if stub is not None:
        policy.bc_policy = stub
    return policy


def _two_hot_logits(values, x):
    """Calibrated categorical whose expectation is exactly x (mass split between the two neighbouring bins)."""
    step = values[1] - values[0]
    return torch.log((1 - (values[None] - x[:, None]).abs() / step).clamp_min(0) + 1e-12)


class _StubDeltaLocalBC(torch.nn.Module):
    def __init__(self, dx, dyaw):
        super().__init__()
        self.dx, self.dyaw = dx, dyaw
        self.seen_obs = None

    def get_action_dist_logits(self, obs):
        self.seen_obs = obs
        n = obs.shape[0]
        return [
            _two_hot_logits(DX_VALUES, self.dx),
            torch.zeros(n, binding.NUM_DY_BINS),
            _two_hot_logits(YAW_VALUES, self.dyaw),
        ]


def _jerk_obs(speed, a_long_obs=0.0, a_lat_obs=0.0):
    obs = torch.rand(len(speed), ENV.ego_features + N_EXTRA + N_TRAILING)
    obs[:, 6] = torch.tensor(speed) / MAX_SPEED
    obs[:, 11] = a_long_obs
    obs[:, 12] = a_lat_obs
    return obs


def test_expected_motion_maps_to_jerk_bins():
    # Cruise at 10 m/s; accelerate 1 m/s^2 while turning left; brake 3 m/s^2
    dx = torch.tensor([1.0, 1.01, 0.97])
    dyaw = torch.tensor([0.0, 0.01, 0.0])
    policy = _policy(_StubDeltaLocalBC(dx, dyaw))
    obs = _jerk_obs([10.0, 10.0, 10.0])

    jerk_long, jerk_lat = policy.desired_jerk(obs)
    assert jerk_long == pytest.approx(torch.tensor([0.0, 10.0, -30.0]), abs=1e-2)
    assert jerk_lat == pytest.approx(torch.tensor([0.0, 10.1, 0.0]), abs=1e-2)

    (logits,) = policy.get_action_dist_logits(obs)
    # Joint index = long_idx * 3 + lat_idx with JERK_LONG = [-15, -4, 0, 4], JERK_LAT = [-4, 0, 4]
    assert logits.argmax(-1).tolist() == [2 * 3 + 1, 3 * 3 + 2, 0 * 3 + 1]


def test_current_acceleration_is_decoded_from_observation():
    # Holding -3 m/s^2 (asymmetric a_long normalisation: obs = a / 15) is zero jerk
    policy = _policy(_StubDeltaLocalBC(torch.tensor([0.97]), torch.tensor([0.0])))
    jerk_long, _ = policy.desired_jerk(_jerk_obs([10.0], a_long_obs=-3.0 / 15.0))
    assert jerk_long.item() == pytest.approx(0.0, abs=1e-2)


def test_observation_rewritten_to_delta_local_layout():
    stub = _StubDeltaLocalBC(torch.tensor([1.0]), torch.tensor([0.0]))
    obs = _jerk_obs([10.0])
    _policy(stub).get_action_dist_logits(obs)

    seen = stub.seen_obs
    assert seen.shape[1] == binding.EGO_FEATURES + N_EXTRA
    assert seen[0, :4].tolist() == [0.0, -1.0, -1.0, 1.0]  # BC conditioning: lambda, collision, offroad, goal
    assert torch.equal(seen[:, 4:10], obs[:, 4:10])
    assert seen[0, 10] == 0.0
    assert seen[0, 11] == obs[0, 14]  # entity type
    # Navigation ego features, waypoints and PID targets are dropped
    assert torch.equal(seen[:, binding.EGO_FEATURES :], obs[:, ENV.ego_features : ENV.ego_features + N_EXTRA])


def test_gaussian_smearing_spreads_mass_around_nearest_bin():
    policy = _policy(_StubDeltaLocalBC(torch.tensor([1.0]), torch.tensor([0.0])), sigma_long=4.0, sigma_lat=4.0)
    probs = torch.softmax(policy.get_action_dist_logits(_jerk_obs([10.0]))[0], -1).view(4, 3)
    assert probs.argmax().item() == 2 * 3 + 1
    assert probs[1, 1] > probs[0, 1] > 0  # -4 is more likely than -15 when the desired jerk is 0
    assert probs.sum().item() == pytest.approx(1.0)


def test_loads_plain_delta_local_bc_state_dict():
    # pufferl eval loads a delta_local BC checkpoint straight into the wrapper
    src, dst = _policy(bc_hidden_size=32), _policy(bc_hidden_size=32)
    dst.load_state_dict(src.bc_policy.state_dict())
    for k, v in src.bc_policy.state_dict().items():
        assert torch.equal(dst.bc_policy.state_dict()[k], v)

    logits, value = dst.forward_eval(_jerk_obs([10.0, 5.0]))
    assert logits[0].shape == (2, len(JERK_LONG) * len(JERK_LAT))
    assert value.shape == (2, 1)
