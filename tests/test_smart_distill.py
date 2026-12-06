import math

import numpy as np
import pytest
import torch


pytest.importorskip("torch_geometric")

from pufferlib.ocean.smart import distill


def _synthetic_scenario(seed=0, n_agent=6, n_pl=80, scenario_id="synthetic"):
    """Minimal catk-format scenario: vehicles driving arcs over a straight-lane map."""
    g = torch.Generator().manual_seed(seed)
    T = distill.NUM_STEPS
    t = torch.arange(T, dtype=torch.float32) * 0.1
    speed = 3.0 + 10.0 * torch.rand(n_agent, 1, generator=g)
    yaw_rate = 0.2 * (torch.rand(n_agent, 1, generator=g) - 0.5)
    h0 = 2 * math.pi * torch.rand(n_agent, 1, generator=g)
    heading = h0 + yaw_rate * t
    start = 30.0 * torch.rand(n_agent, 2, generator=g)
    vel = torch.stack([speed * heading.cos(), speed * heading.sin()], dim=-1)
    pos_xy = start[:, None] + torch.cumsum(vel * 0.1, dim=1)
    position = torch.cat([pos_xy, torch.zeros(n_agent, T, 1)], dim=-1)
    valid = torch.ones(n_agent, T, dtype=torch.bool)
    valid[-1, :20] = False  # one late-appearing agent

    role = torch.zeros(n_agent, 3, dtype=torch.bool)
    role[0, 0] = True
    xs = torch.linspace(-50, 50, n_pl)
    traj_pos = torch.stack([torch.stack([xs + d, torch.zeros(n_pl)], -1) for d in (0.0, 2.5, 5.0)], dim=1)
    return {
        "scenario_id": scenario_id,
        "agent": {
            "num_nodes": n_agent,
            "valid_mask": valid,
            "role": role,
            "id": torch.arange(100, 100 + n_agent),
            "type": torch.zeros(n_agent, dtype=torch.uint8),
            "position": position,
            "heading": heading,
            "velocity": vel,
            "shape": torch.tensor([[4.8, 2.0, 1.5]]).repeat(n_agent, 1),
        },
        "map_save": {"traj_pos": traj_pos, "traj_theta": torch.zeros(n_pl)},
        "pt_token": {
            "type": torch.zeros(n_pl, dtype=torch.uint8),
            "pl_type": torch.zeros(n_pl, dtype=torch.uint8),
            "light_type": torch.zeros(n_pl, dtype=torch.uint8),
            "num_nodes": n_pl,
        },
    }


@pytest.fixture(scope="module")
def teacher():
    torch.manual_seed(0)
    return distill.load_smart_teacher(None)


def _contour(center, heading, length=4.8, width=2.0):
    c, s = math.cos(heading), math.sin(heading)
    f, l = torch.tensor([c, s]) * length / 2, torch.tensor([-s, c]) * width / 2
    return torch.stack([center + f + l, center + f - l, center - f - l, center - f + l])


def test_token_substep_deltas_recover_known_motion():
    steps = [(1.0, 0.05, 0.02), (1.2, -0.03, -0.04), (0.8, 0.0, 0.1), (1.5, 0.02, 0.0), (0.3, -0.01, -0.2)]
    center, heading, contours = torch.zeros(2), 0.0, [_contour(torch.zeros(2), 0.0)]
    for dx, dy, dyaw in steps:
        c, s = math.cos(heading), math.sin(heading)
        center = center + torch.tensor([c * dx - s * dy, s * dx + c * dy])
        heading += dyaw
        contours.append(_contour(center, heading))
    deltas = distill.token_substep_deltas(torch.stack(contours)[None])
    torch.testing.assert_close(deltas[0], torch.tensor(steps), atol=1e-5, rtol=0)


def test_two_hot_preserves_mean_and_clips():
    v = torch.tensor([-0.37, 0.0, 0.999, 5.0])
    w = distill.two_hot(v, -1.0, 1.0, 21)
    grid = torch.linspace(-1.0, 1.0, 21)
    torch.testing.assert_close(w.sum(-1), torch.ones(4))
    torch.testing.assert_close((w * grid).sum(-1), v.clamp(-1, 1), atol=1e-6, rtol=0)
    assert w[-1, -1] == 1.0


def test_soft_labels_are_token_mixture_of_tables():
    tables = [torch.eye(3)[[0, 1, 2, 2]]]  # 4 tokens -> 3 bins
    idx = torch.tensor([[0, 2, 3]])
    logits = torch.log(torch.tensor([[0.5, 0.25, 0.25]]))
    (q,) = distill.soft_labels(idx, logits, tables)
    torch.testing.assert_close(q, torch.tensor([[0.5, 0.0, 0.5]]))


def test_phase0_logits_match_standard_forward(teacher):
    from torch_geometric.data import Batch, HeteroData

    batch = Batch.from_data_list([HeteroData(distill.make_phase_shifted(_synthetic_scenario(), 0))])
    pred = teacher(batch)
    torch.testing.assert_close(pred["next_token_logits_all"][:, 1:-1], pred["next_token_logits"])


def test_teacher_forced_logits_are_causal(teacher):
    """Receding-horizon labelling relies on logits at step t ignoring the future."""
    from torch_geometric.data import Batch, HeteroData

    base = _synthetic_scenario()
    future = _synthetic_scenario()
    future["agent"]["position"][:, 50:, :2] += 7.0  # perturb everything after t=50

    def logits(s):
        return teacher(Batch.from_data_list([HeteroData(distill.make_phase_shifted(s, 0))]))["next_token_logits_all"]

    a, b = logits(base), logits(future)
    j_last_unaffected = distill.grid_index_for_step(45, 0)  # history ends at t=45
    torch.testing.assert_close(a[:, : j_last_unaffected + 1], b[:, : j_last_unaffected + 1])
    assert not torch.allclose(a[:, j_last_unaffected + 2 :], b[:, j_last_unaffected + 2 :])


def test_label_scenarios_covers_every_step_after_t_min(teacher):
    scenarios = [_synthetic_scenario(seed=s, scenario_id=f"sc{s}") for s in range(2)]
    before = scenarios[0]["agent"]["heading"].clone()
    labels = distill.label_scenarios(teacher, scenarios, topk=8)
    torch.testing.assert_close(scenarios[0]["agent"]["heading"], before)  # inputs not mutated
    for lab in labels:
        assert lab["sdc_id"] == 100
        valid = lab["soft_valid"]
        assert not valid[: distill.DEFAULT_T_MIN].any()
        assert valid[distill.DEFAULT_T_MIN : distill.NUM_STEPS - 1].all()

    # Phase-shifted query at t matches a direct query with history ending at t.
    from torch_geometric.data import Batch, HeteroData

    t = 23
    phase = t % 5
    direct = teacher(Batch.from_data_list([HeteroData(distill.make_phase_shifted(scenarios[1], phase))]))
    direct_logits = direct["next_token_logits_all"][0, distill.grid_index_for_step(t, phase)]
    _, top_i = direct_logits.topk(8)
    assert set(top_i.tolist()) == set(labels[1]["topk_idx"][t].tolist())


def test_radius_matches_brute_force_with_neighbor_cap():
    from pufferlib.ocean.smart.utils.graph_ops import radius, radius_graph

    g = torch.Generator().manual_seed(0)
    x, y = 10 * torch.rand(50, 2, generator=g), 10 * torch.rand(30, 2, generator=g)
    bx, by = torch.arange(50) % 2, torch.arange(30) % 2
    edges = radius(x, y, 3.0, bx, by, max_num_neighbors=4)
    expected = []
    for i in range(30):
        nbrs = [j for j in range(50) if bx[j] == by[i] and (x[j] - y[i]).norm() <= 3.0][:4]
        expected += [(i, j) for j in nbrs]
    assert sorted(map(tuple, edges.t().tolist())) == expected

    e = radius_graph(x, 3.0, bx, loop=False, max_num_neighbors=300)
    assert (e[0] != e[1]).all() and (bx[e[0]] == bx[e[1]]).all()
    assert ((x[e[0]] - x[e[1]]).norm(dim=-1) <= 3.0).all()


def test_load_smart_teacher_from_lightning_checkpoint(tmp_path, teacher):
    state = {f"encoder.{k}": v for k, v in teacher.encoder.state_dict().items()}
    hp = {"model_config": {"decoder": dict(distill.DEFAULT_DECODER), "token_processor": {}}}
    path = tmp_path / "smart.ckpt"
    torch.save({"state_dict": state, "hyper_parameters": hp}, path)

    loaded = distill.load_smart_teacher(str(path))
    for k, v in teacher.encoder.state_dict().items():
        torch.testing.assert_close(loaded.encoder.state_dict()[k], v)


def test_distiller_loss_mixing(tmp_path):
    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = [torch.randn(4, n) for _, _, n in distill.delta_local_bins()]

        def get_action_dist_logits(self, obs):
            return self.logits

    pol = Dummy()
    actions = torch.stack([torch.randint(0, lg.shape[1], (4,)) for lg in pol.logits], dim=-1)
    tidx, tlogits = torch.randint(0, 2048, (4, 8)), torch.randn(4, 8)
    hard = torch.stack(
        [-torch.log_softmax(lg, -1).gather(-1, actions[:, h : h + 1]).squeeze(-1) for h, lg in enumerate(pol.logits)]
    ).mean(0)

    d = distill.Distiller(str(tmp_path), alpha=0.0)
    none_valid = torch.zeros(4, dtype=torch.bool)
    torch.testing.assert_close(d.loss(pol, None, actions, tidx, tlogits, none_valid), hard.mean())
    d.alpha = 1.0
    torch.testing.assert_close(d.loss(pol, None, actions, tidx, tlogits, ~none_valid), hard.mean())
    d.alpha = 0.0
    q = distill.soft_labels(tidx, tlogits, d.tables, 1.0)
    soft = torch.stack([-(qh * torch.log_softmax(lg, -1)).sum(-1) for qh, lg in zip(q, pol.logits)]).mean(0)
    mixed = torch.tensor([True, False, True, False])
    torch.testing.assert_close(d.loss(pol, None, actions, tidx, tlogits, mixed), torch.where(mixed, soft, hard).mean())


def _write_legacy_map(path, scenario_id):
    with open(path, "wb") as f:
        f.write(scenario_id.encode().ljust(16, b"\x00")[:16] + b"\x00" * 64)


def _write_zbin_map(path, scenario_id):
    n_sections = 4
    header = 8 + 4 * n_sections
    sid = scenario_id.encode().ljust(512, b"\x00")
    offsets = [header, header + len(sid), header + len(sid), header + len(sid)]
    with open(path, "wb") as f:
        f.write(np.array([14, n_sections, *offsets], dtype="<u4").tobytes() + sid)


def test_scenario_mapping_from_map_dirs(tmp_path):
    train, val, catk_a, catk_b = (tmp_path / d for d in ("train", "val", "catk_a", "catk_b"))
    for d in (train, val, catk_a, catk_b):
        d.mkdir()
    _write_legacy_map(train / "map_000.bin", "aaaaaaaaaaaaaaaa")
    _write_zbin_map(train / "map_001.bin", "bbbbbbbbbbbbbbbb")
    _write_legacy_map(train / "map_002.bin", "map_002")  # no catk counterpart
    _write_legacy_map(val / "map_000.bin", "aaaaaaaaaaaaaaaa")  # duplicate scenario
    _write_zbin_map(val / "map_001.bin", "c" * 20)  # truncated to 16 chars in the simulator
    for d, sid in ((catk_a, "aaaaaaaaaaaaaaaa"), (catk_b, "bbbbbbbbbbbbbbbb"), (catk_b, "c" * 20)):
        (d / f"{sid}.pkl").write_bytes(b"")
    (train / "map_000.navi").write_bytes(b"")

    assert distill.read_map_scenario_id(str(train / "map_001.bin")) == "b" * 16
    assert distill.read_map_scenario_id(str(val / "map_001.bin")) == "c" * 20

    matched, unmatched = distill.build_scenario_mapping([str(train), str(val)], [str(catk_a), str(catk_b)])
    got = {r["puffer_scenario_id"]: (r["catk_scenario_id"], r["catk_path"]) for r in matched}
    assert got == {
        "a" * 16: ("a" * 16, str(catk_a / f"{'a' * 16}.pkl")),
        "b" * 16: ("b" * 16, str(catk_b / f"{'b' * 16}.pkl")),
        "c" * 16: ("c" * 20, str(catk_b / f"{'c' * 20}.pkl")),
    }
    assert [r["puffer_scenario_id"] for r in unmatched] == ["map_002"]

    path = tmp_path / "mapping.csv"
    distill.save_mapping(str(path), matched)
    assert distill.load_mapping(str(path)) == {k: v[1] for k, v in got.items()}
    path.write_text("puffer_scenario_id,catk_scenario_id\nx,y\n")
    assert distill.load_mapping(str(path), "/catk") == {"x": "/catk/y.pkl"}
