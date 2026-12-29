"""
fittedline.py: FittedLine, two lines per track from exact fits to the hits ParticleHead gives it: one with a learned correction, for
the primary vertex, and the uncorrected one, for decays; both with learned errors. Curvature takes the place of charge / pT, so no field is needed.

Kind: reconstruction. Takes ParticleHead's output and the hits; gives the same output with these lines and errors.

Shapes: B events, N hits, P track slots, E the particle head's width.
"""
import copy

import torch
import torch.nn as nn

from .helix_tools import K_CM
from .hitfit import fit_hits

# T: the field in which charge / pT is the signed curvature in 1/cm (positive: clockwise) and pT the radius in cm. With it as their
# uniform field, from_particle_head and the vertex heads work in curvature, and noise_pt_threshold is a smallest radius in cm.
CURVATURE_BZ = 1 / K_CM


def curvature_line(line, bz):
    """Lines (..., 5) with charge / pT (1/GeV), such as true_line's in the field bz (T), with the curvature (1/cm) in its place."""
    return torch.cat([line[..., :4], K_CM * bz * line[..., 4:]], -1)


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
    Two lines per track, from fit_hits on its hits (each hit on its most probable track):
        the PV line: the fit to all hits plus a learned correction, which knows that most tracks start at the beam line and pulls
            displaced ones towards it;
        the decay line: the fit without the hits the first fit has past half a turn, uncorrected. Also the one to measure the beam
            line's position with.
    Each error matrix: its fit's, from the hit errors, plus a learned one with its correlations (what moves a track's direction
    also moves its d0 and z0). A small network gives the correction and both learned matrices from the track's state and the
    fitted line. Only the network is trained: no gradient reaches the particle head or the fits.

    Lines: d0 (cm), z0 (cm), phi, theta, signed curvature (1/cm, positive: clockwise); see CURVATURE_BZ.

    Args:
        detector: Detector, the beam line, hit normalization and hit errors; its field is not used.
        state_dim: E.
        error_start: the learned errors before training, in the lines' units, uncorrelated and the same for all tracks and both
            lines; also the units of the correction, which starts at 0.
        input_scale: d0 (cm), z0 (cm) and curvature (1/cm) enter the network as asinh(value / this).
        min_hits: tracks with fewer hits are not fitted; the decay line keeps all hits where fewer would be left.
        scale_fit_errors: the network also gives a factor on each of the PV line's five errors from the fit, so that a
            corrected line's errors can be smaller than its fit's; False: they cannot.
    """

    def __init__(self, detector, state_dim=256, error_start=(0.1, 0.1, 0.01, 0.01, 0.0002), input_scale=(1.0, 10.0, 0.004),
                 min_hits=3, scale_fit_errors=False):
        super().__init__()
        self.detector, self.input_scale, self.min_hits = copy.copy(detector), input_scale, min_hits
        self.scale_fit_errors = scale_fit_errors
        self.detector.Bz, self.detector.field_map = CURVATURE_BZ, None
        self.norm = nn.LayerNorm(state_dim)
        self.mlp = nn.Sequential(nn.Linear(state_dim + 6, state_dim), nn.GELU(), nn.Linear(state_dim, state_dim), nn.GELU(),
                                 nn.Linear(state_dim, 5 + 2 * 15 + 5 * scale_fit_errors))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        # a setting, not a weight: not in checkpoints
        self.register_buffer("error_start", torch.tensor(error_start), persistent=False)

    def _line(self, fit):
        """A HitFit's lines (B, P, 5) and their covariance (B, P, 5, 5) from the hit errors."""
        d0, z0, phi, theta, qop = fit.perigee()[..., :5].unbind(-1)
        sin, one = torch.sin(theta), torch.ones_like(theta)
        derivatives = torch.diag_embed(torch.stack([one, one, one, one, 1 / sin], -1))      # curvature = q/p / sin(theta)
        derivatives[..., 4, 3] = -qop * torch.cos(theta) / sin ** 2
        return (torch.stack([d0, z0, phi, theta, qop / sin], -1),
                derivatives @ fit.covariance(torch.zeros_like(fit.n_hits), False) @ derivatives.mT)

    @torch.no_grad()
    def fit(self, points, mask_probs, padding_mask):
        """(line, covariance) of the fit to all hits, and (line, covariance) of the one without the hits past half a turn; float64,
        NaN without a fit."""
        fit = lambda probs: fit_hits(points, probs, padding_mask, self.detector, self.min_hits)
        first = fit(mask_probs)
        keep = first.assigned & (first.helix["hit_s"] >= 0)         # arc length from the beam line, in [-half a turn, half a turn)
        n_left = torch.zeros_like(first.n_hits).scatter_add_(1, first.track, keep.to(first.n_hits.dtype))
        keep = keep | (n_left < self.min_hits).gather(1, first.track)
        return self._line(first), self._line(fit(mask_probs * keep.unsqueeze(-1)))

    def _learned_covariance(self, raw):
        """
        A learned error matrix (..., 5, 5), positive definite, from raw (..., 15): R R^T with R lower triangular, 1 on the diagonal
        and raw's last ten below it, each row i x error_start_i x exp(raw_i) (the first five).
        """
        size, links = self.error_start.double() * raw[..., :5].exp(), raw[..., 5:]
        root = torch.diag_embed(torch.ones_like(size))
        row, column = torch.tril_indices(5, 5, -1, device=raw.device)
        root[..., row, column] = links
        root = size.unsqueeze(-1) * root
        return root @ root.mT

    def forward(self, out, points, padding_mask):
        """
        Args:
            out: ParticleHead's output; points (B, N, 4), padding_mask (B, N): the hits it was made from.

        Returns out with, in float64, line (B, P, 5) and whiten (B, P, 5, 5) of the PV line, decay_line and decay_whiten of the decay
        line, and learned_covariance, decay_learned_covariance (B, P, 5, 5), the learned parts of the two error matrices. Tracks
        without a fit (too few hits, or no usable error matrix), or corrected to a theta outside (0, pi): line NaN, to which the TrackBuilder gives no weight.
        """
        return {**out, **self.lines(out["state"], *self.fit(points, out["mask_probs"], padding_mask))}

    def lines(self, state, fitted, decay_fitted):
        """forward's new entries from the tracks' state (B, P, E) and fit's two results."""
        (line, covariance), (decay_line, decay_covariance) = fitted, decay_fitted
        d0, z0, curvature = (torch.asinh(line[..., k] / scale) for k, scale in zip((0, 1, 4), self.input_scale, strict=True))
        seen = torch.stack([d0, z0, torch.cos(line[..., 2]), torch.sin(line[..., 2]), line[..., 3], curvature], -1)
        state = self.norm(state.detach())
        output = self.mlp(torch.cat([state, seen.nan_to_num().to(state.dtype)], -1)).double()
        move, raw, decay_raw, scale = output.split((5, 15, 15, 5 * self.scale_fit_errors), -1)
        learned, decay_learned = self._learned_covariance(raw), self._learned_covariance(decay_raw)
        if self.scale_fit_errors:
            covariance = covariance * scale.exp().unsqueeze(-1) * scale.exp().unsqueeze(-2)
        whiten, good = _whitening(covariance + learned)
        decay_whiten, decay_good = _whitening(decay_covariance + decay_learned)
        line = line + self.error_start.double() * move
        good = good & (line[..., 3] > 0) & (line[..., 3] < torch.pi)
        return {"line": line.masked_fill(~good.unsqueeze(-1), torch.nan),
                "whiten": whiten, "learned_covariance": learned,
                "decay_line": decay_line.masked_fill(~decay_good.unsqueeze(-1), torch.nan),
                "decay_whiten": decay_whiten, "decay_learned_covariance": decay_learned}
