"""Numerically stable Breslow partial likelihood for mini-batch risk sets."""
import torch


def cox_loss(risk, outcomes, normalization='batch'):
    risk = risk.reshape(-1)
    if outcomes.shape != (len(risk), 2):
        raise ValueError('Expected [N,2] time/event')
    t, e = outcomes[:, 0], outcomes[:, 1].bool()
    if not e.any():
        return risk.sum() * 0
    # Ties include all patients still at risk at each event time.
    log_den = torch.logsumexp(risk[None, :].expand(len(risk), -1).masked_fill(t[None, :] < t[:, None], -torch.inf), dim=1)
    total = (log_den[e] - risk[e]).sum()
    # Original author script averaged over all patients; optional event mean.
    return total / (len(risk) if normalization == 'batch' else e.sum())


def survival_loss(risk, outcomes, normalization='batch'):
    # The supplied joint OS/DFS code uses one shared scalar risk and sums losses.
    return sum(cox_loss(risk, outcomes[:, i, :], normalization) for i in range(outcomes.shape[1]))
