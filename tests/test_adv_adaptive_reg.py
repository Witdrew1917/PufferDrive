import torch

from pufferlib.pufferl import _advantage_adaptive_regularization_weights, _pid_action_logprob


def _weights(adv, bc_logratio, pid_logratio, valid=None, prior=(1.0, 1.0), temperature=1.0, ratio_clip=10.0):
    valid = torch.ones(len(adv), dtype=torch.bool) if valid is None else valid
    return _advantage_adaptive_regularization_weights(
        torch.tensor(adv),
        torch.tensor(bc_logratio),
        torch.tensor(pid_logratio),
        valid,
        torch.tensor(prior),
        temperature,
        ratio_clip,
    )


def test_credit_goes_to_expert_endorsing_good_action_and_away_from_bad_one():
    # BC endorses the stored action (rho_bc = e), PID does not (rho_pid = 1/e)
    w = _weights([1.0, -1.0], [1.0, 1.0], [-1.0, -1.0])
    assert w[0, 0] > w[0, 1]
    assert w[1, 1] > w[1, 0]
    torch.testing.assert_close(w.sum(-1), torch.full((2,), 2.0))


def test_high_temperature_recovers_fixed_prior_weights():
    w = _weights([3.0], [2.0], [-2.0], prior=(0.5, 1.5), temperature=1e9)
    torch.testing.assert_close(w, torch.tensor([[0.5, 1.5]]))


def test_missing_pid_target_gives_bc_the_full_weight():
    w = _weights([1.0], [0.0], [5.0], valid=torch.tensor([False]))
    torch.testing.assert_close(w, torch.tensor([[2.0, 0.0]]))


def test_huge_ratio_at_dead_step_is_clipped_without_nan():
    w = _weights([0.0, 1.0], [1e4, 1e4], [0.0, 0.0], ratio_clip=10.0)
    assert torch.isfinite(w).all()
    torch.testing.assert_close(w[0], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(w[1], torch.tensor([10.0, 1.0]).softmax(0) * 2)


def test_pid_action_logprob_scores_stored_action_against_targets():
    targets = torch.tensor([[1, 2], [0, 0]])
    actions = torch.tensor([[1, 2], [0, 1]])
    logq = _pid_action_logprob(targets, torch.tensor([True, True]), actions, [3, 4], smearing=0.0)
    assert logq[0] == 0.0
    assert logq[1] < -15  # one head misses the one-hot target
