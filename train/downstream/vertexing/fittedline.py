"""
fittedline.py: FittedLine, each track's line from an exact fit to the hits ParticleHead gives it, with learned errors.

Kind: reconstruction. Takes ParticleHead's output and the hits; gives the same output with the fit's lines and errors.

Shapes: B events, N hits, P track slots, E the particle head's width.
"""
import torch
import torch.nn as nn

from .hitfit import fit_hits


def _whitening(covariance):
    """Whitening matrices (triangular's form: covariance = inv(W) inv(W)^T) of covariance (..., n, n), and which of them (...)
    are positive definite; the others' W is that of the unit matrix."""
    eye = torch.eye(covariance.shape[-1], dtype=covariance.dtype, device=covariance.device)
    with torch.no_grad():               # scaled to unit diagonal: the parameters' units differ by orders of magnitude
        sigma = covariance.diagonal(dim1=-2, dim2=-1).sqrt()
        scaled = covariance / (sigma.unsqueeze(-1) * sigma.unsqueeze(-2))
        good = torch.isfinite(scaled).all((-2, -1))
        good = good & (torch.linalg.cholesky_ex(torch.where(good[..., None, None], scaled, eye)).info == 0)
    covariance = torch.where(good[..., None, None], covariance, eye)
    sigma = covariance.diagonal(dim1=-2, dim2=-1).sqrt()
    root = torch.linalg.cholesky(covariance / (sigma.unsqueeze(-1) * sigma.unsqueeze(-2)))
    return torch.linalg.solve_triangular(root, eye.expand_as(root), upper=False) / sigma.unsqueeze(-2), good


class FittedLine(nn.Module):
    """
    The line of each track from fit_hits on its hits (each hit on its most probable track). Its error matrix: the fit's, from the
    hit errors, with the squares of five learned errors added to the diagonal, read from the track's state. Only these are
    trained: no gradient reaches the particle head or the fit.

    Args:
        detector: Detector, the field, beam line, hit normalization and hit errors.
        state_dim: E.
        error_start: the learned errors before training (d0 cm, z0 cm, phi, theta, charge / pT 1/GeV), the same for all tracks.
        min_hits: tracks with fewer hits are not fitted.
    """

    def __init__(self, detector, state_dim=256, error_start=(0.1, 0.1, 0.01, 0.01, 0.05), min_hits=3):
        super().__init__()
        self.detector, self.min_hits = detector, min_hits
        self.error_mlp = nn.Sequential(
            nn.LayerNorm(state_dim), nn.Linear(state_dim, state_dim), nn.GELU(), nn.Linear(state_dim, 5))
        nn.init.zeros_(self.error_mlp[-1].weight)
        nn.init.zeros_(self.error_mlp[-1].bias)
        # a setting, not a weight: not in checkpoints
        self.register_buffer("error_start", torch.tensor(error_start), persistent=False)

    @torch.no_grad()
    def fit(self, points, mask_probs, padding_mask):
        """The fit's lines (B, P, 5), ParticleHead's parameters, and their covariance (B, P, 5, 5) from the hit errors; float64,
        NaN without a fit."""
        fit = fit_hits(points, mask_probs, padding_mask, self.detector, self.min_hits)
        d0, z0, phi, theta, qop = fit.perigee()[..., :5].unbind(-1)
        sin, one = torch.sin(theta), torch.ones_like(theta)
        derivatives = torch.diag_embed(torch.stack([one, one, one, one, 1 / sin], -1))      # charge / pT = q/p / sin(theta)
        derivatives[..., 4, 3] = -qop * torch.cos(theta) / sin ** 2
        return (torch.stack([d0, z0, phi, theta, qop / sin], -1),
                derivatives @ fit.covariance(torch.zeros_like(fit.n_hits), False) @ derivatives.mT)

    def forward(self, out, points, padding_mask):
        """
        Args:
            out: ParticleHead's output; points (B, N, 4), padding_mask (B, N): the hits it was made from.

        Returns out with, in float64, line (B, P, 5) and whiten (B, P, 5, 5) of the fit, and learned_error (B, P, 5), the errors
        added. Tracks without a fit (too few hits, or no usable error matrix): line NaN, to which the TrackBuilder gives no weight.
        """
        line, covariance = self.fit(points, out["mask_probs"], padding_mask)
        error = self.error_start.double() * self.error_mlp(out["state"].detach()).double().exp()
        whiten, good = _whitening(covariance + torch.diag_embed(error ** 2))
        return {**out, "line": line.masked_fill(~good.unsqueeze(-1), torch.nan), "whiten": whiten, "learned_error": error}
