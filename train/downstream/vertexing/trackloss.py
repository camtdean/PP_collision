"""
trackloss.py: track_losses, the losses of HybridVertexHead's scorer (TrackScorer): each track's primary-vertex label, its z
error, and the z and error of the vertices fitted from the scored tracks.
"""
import functools
import math

import torch
import torch.nn.functional as F

from .helix_tools import _transport
from .vertexfit import _events


def student_t_nll(residual, sigma, dof):
    """Negative log-likelihood of residual under a Student-t with dof degrees of freedom and width sigma."""
    constant = math.lgamma(dof / 2) - math.lgamma((dof + 1) / 2) + 0.5 * math.log(dof * math.pi)
    return constant + torch.log(sigma) + (dof + 1) / 2 * torch.log1p((residual / sigma) ** 2 / dof)


@functools.cache
def _gaussian_width(dof):
    """The Student-t width that fits Gaussian residuals of error 1 best (0.83 at dof 4, 1 for large dof)."""
    x = torch.linspace(-12, 12, 24001, dtype=torch.float64)
    density = torch.exp(-x * x / 2)
    density = density / density.sum()
    low, high = 0.01, 1.0
    for _ in range(60):             # d(mean loss)/d(width) = 0, by bisection
        width = (low + high) / 2
        low, high = (width, high) if ((dof + 1) * x * x / (dof * width ** 2 + x * x) * density).sum() > 1 else (low, width)
    return (low + high) / 2


def error_nll(residual, sigma, dof):
    """student_t_nll with the width of a Gaussian error sigma: lowest where sigma is the error of Gaussian residuals; far
    residuals count little."""
    return student_t_nll(residual, sigma * _gaussian_width(dof), dof)


def track_z_residuals(inputs, origin):
    """z of the input tracks at their true origins (B, T, 3) (cm; NaN: unknown) minus the true z, its error, and which
    tracks (B, T) these are."""
    used = inputs["input"] & torch.isfinite(origin).all(-1)
    if not used.any():
        return (inputs["weight"].new_zeros(0),) * 2 + (used,)
    q, covariance, _ = _transport(inputs["perigee"][used], inputs["covariance"][used], inputs["bz"][used], inputs["beam"],
                                  origin[used].to(inputs["perigee"].dtype))
    return q[..., 1], covariance[..., 1, 1].sqrt(), used


def true_vertex_residuals(head, inputs, truth):
    """
    z of one fitted vertex per true primary vertex (PrimaryVertices.single_vertex) minus the true z, and its error (n,):
    each from its event's tracks without those of the event's other true vertices; only with a seed and an input track.
    """
    event, vertex = torch.isfinite(truth["vertices"]).all(-1).nonzero(as_tuple=True)
    tracks, track_pv = _events(inputs, event), truth["track_pv"][event]
    own = tracks["input"] & ((track_pv < 0) | (track_pv == vertex.unsqueeze(-1)))
    tracks = {**tracks, "input": own, "weight": tracks["weight"] * own}
    if not own.any():
        return (inputs["weight"].new_zeros(0),) * 2
    state, seeded = head.primary.single_vertex(tracks)
    ok = seeded & own.any(-1)
    return ((state["position"][:, 0, 2] - truth["vertices"][event, vertex, 2])[ok],
            state["covariance"][:, 0, 2, 2].sqrt()[ok])


def track_losses(head, inputs, truth, weights, dof=4.0):
    """
    Args:
        head: a HybridVertexHead with a scorer; inputs: its apply_scorer's.
        truth: track_pv (B, T) the rank of the track's true primary vertex (-1: from none, -2: unknown), track_origin
            (B, T, 3) cm (NaN: unknown), vertices (B, V, 3) cm the true primary vertices (NaN: none).
        weights: the terms' weights: pv_label (cross-entropy of the score against track_pv >= 0), track_z (error_nll of
            each track's z at its origin; not with kind small), vertex_z (error_nll of each fitted vertex's z).
        dof: error_nll's degrees of freedom: lower ones count far residuals less.

    Returns:
        loss, and the terms (float; 0 where there is nothing to score), with pull_track_z (1.4826 x the median absolute
        deviation of the tracks' residual / error; NaN without one) and n_vertex (fitted true vertices).
    """
    nothing = (inputs["logit"].sum() + inputs["log_k"].sum()) * 0.0
    known = inputs["input"] & (truth["track_pv"] != -2)
    terms = {"pv_label": F.binary_cross_entropy_with_logits(
        inputs["logit"][known], (truth["track_pv"][known] >= 0).to(inputs["logit"].dtype)) if known.any() else nothing}
    pull = inputs["logit"].new_zeros(0)
    terms["track_z"] = nothing
    if head.scorer.kind != "small":
        residual, sigma, _ = track_z_residuals(inputs, truth["track_origin"])
        if len(residual):
            terms["track_z"], pull = error_nll(residual, sigma, dof).mean(), (residual / sigma).detach()
    residual, sigma = true_vertex_residuals(head, inputs, truth)
    terms["vertex_z"] = error_nll(residual, sigma, dof).mean() if len(residual) else nothing
    loss = sum(weights[name] * term for name, term in terms.items())
    return loss, {**{name: term.item() for name, term in terms.items()}, "n_vertex": len(residual),
                  "pull_track_z": 1.4826 * (pull - pull.median()).abs().median().item() if len(pull) else math.nan}
