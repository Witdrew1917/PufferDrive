import pytest
import torch


pytest.importorskip("torch_geometric")

from scripts.analyze import analyze_smart_wosac as smart_wosac
from tests.test_smart_distill import _synthetic_scenario


def test_match_scene_keeps_only_simulator_agents():
    sc = _synthetic_scenario(n_agent=6)
    sc["agent"]["id"] = torch.tensor([10, 11, 12, 13, 14, 15])
    scene, missing = smart_wosac.match_scene(sc, [15, 11, 99])

    assert missing == [99]
    agent = scene["agent"]
    assert agent["num_nodes"] == 2 and agent["id"].tolist() == [11, 15]
    for k in ("valid_mask", "role", "type", "position", "heading", "velocity", "shape"):
        assert agent[k].shape[0] == 2
    torch.testing.assert_close(agent["position"][1], sc["agent"]["position"][5])
    assert sc["agent"]["num_nodes"] == 6  # input untouched
    assert smart_wosac.match_scene(sc, [99]) == (None, [99])
