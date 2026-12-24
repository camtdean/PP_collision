"""
particleloss.py: ParticleHead's losses (particlehead.py; a downstream test): its slots matched to the true particles
(particletruth.event_truth) and scored.

Shapes: B events, N hits, P particle slots, T true particles.
"""
import torch
import torch.nn.functional as F
from loss import batch_dice_loss, batch_focal_loss
from scipy.optimize import linear_sum_assignment
from torch.nn.utils.rnn import pad_sequence

from .helix_tools import _wrap
from .trackloss import error_nll

# the weights of particle_losses' terms, in the loss and in the matching
PARTICLE_WEIGHTS = {"real": 1.0, "dice": 1.0, "focal": 30.0, "line_nll": 0.5, "line_l1": 0.2}


def line_residual(line, true_line):
    """line - true_line (..., 5) (true_line's parameters), phi's difference in [-pi, pi)."""
    d0, z0, phi, theta, curvature = (line - true_line).unbind(-1)
    return torch.stack([d0, z0, _wrap(phi), theta, curvature], -1)


def matrix_nll(residual, whiten, dof=4.0, beta=0.0):
    """
    Negative log-likelihood (...) of residual (..., n) under the error matrix whiten (..., n, n) (particlehead.triangular):
    error_nll of each whitened component, lowest at the covariance of Gaussian residuals; far residuals count little.

    Args:
        dof: error_nll's degrees of freedom.
        beta: each component is multiplied by its predicted variance (residual's units, no gradient) to this power, at most
            by 1: the best residual and error matrix stay the same. 0: the plain likelihood, its gradient grows as 1 / error;
            0.5: the residual's gradient does not depend on the size of an error below 1. Without the limit a few particles
            with huge errors (electrons of some keV: charge / pT in the thousands) outweigh all others.
    """
    white = (whiten @ residual.unsqueeze(-1)).squeeze(-1)
    log_inverse = whiten.diagonal(dim1=-2, dim2=-1).log()
    return ((-2 * beta * log_inverse).exp().clamp(max=1).detach() * (error_nll(white, torch.ones_like(white), dof) - log_inverse)).sum(-1)


def match(cost, n_true):
    """
    Each event's cheapest one-to-one pairs of slots and truth: a list of B (slot, truth) index pairs, min(P, n_true[b])
    each. cost (B, P, T), of event b the first n_true[b] columns count; a non-finite cost is a very high one.
    """
    cost = cost.detach().cpu().nan_to_num(nan=1e6, posinf=1e6, neginf=1e6)
    return [tuple(torch.as_tensor(i, dtype=torch.long) for i in linear_sum_assignment(c[:, :n]))
            for c, n in zip(cost, n_true, strict=True)]


def particle_losses(out, truths, mask, weights=None, empty_weight=1.0, line_scale=(1.0, 10.0, 1.0, 1.0, 1.0),
                    line_l1_cap=3.0, dof=4.0, beta=0.5):
    """
    Args:
        out: ParticleHead's output, or one of its aux_list; truths: B event_truth dicts (hits (T, N) and line); mask (B, N) bool.
        weights: the terms' weights in the matching (None: PARTICLE_WEIGHTS); the terms themselves are returned unweighted.
        empty_weight: weight in the real term of a slot without a particle, against 1 with one (1: P(real) is a probability).
        line_scale: the line's differences (cm, cm, rad, rad, 1/GeV) that count 1 in line_l1; line_nll's units.
        line_l1_cap: most that one parameter can add to line_l1 per particle: the z0 of a particle that curls before its first hit
            is off by whole turns.
        dof, beta: matrix_nll's.

    Returns:
        the terms, each a sum over the batch / its true particles: real (cross-entropy, all slots), and of the matched slots
        dice and focal (their hits), line_nll (matrix_nll) and line_l1 (capped distance, summed over the parameters);
        the matches (match).
    """
    p_real = out["class_probs"][..., 1]
    weights, n_true = PARTICLE_WEIGHTS if weights is None else weights, [len(t["line"]) for t in truths]
    hits, line = (pad_sequence([t[k] for t in truths], batch_first=True).to(out["line"].dtype) for k in ("hits", "line"))
    residual = line_residual(out["line"].unsqueeze(2), line.unsqueeze(1))                               # (B, P, T, 5)
    scale = residual.new_tensor(line_scale)
    distance = (residual / scale).abs()
    pairs = {"dice": batch_dice_loss(out["mask_probs"].transpose(1, 2), hits, mask),                          # each (B, P, T)
             "focal": batch_focal_loss(out["mask_probs"].transpose(1, 2), hits, mask),
             "line_l1": (distance / (1 + distance / line_l1_cap)).sum(-1)}
    matches = match(sum(weights[k] * v for k, v in pairs.items()) - weights["real"] * p_real.unsqueeze(-1), n_true)
    event = torch.cat([torch.full_like(slot, b) for b, (slot, _) in enumerate(matches)])
    slot, true = (torch.cat(index) for index in zip(*matches, strict=True))
    real, n = torch.zeros_like(p_real), max(sum(n_true), 1)
    real[event, slot] = 1.0
    return {"real": (F.binary_cross_entropy(p_real, real, reduction="none")
                     * torch.where(real > 0, 1.0, empty_weight)).sum() / n,
            **{k: v[event, slot, true].sum() / n for k, v in pairs.items()},
            "line_nll": matrix_nll(residual[event, slot, true] / scale, out["whiten"][event, slot] * scale, dof, beta).sum() / n}, matches
