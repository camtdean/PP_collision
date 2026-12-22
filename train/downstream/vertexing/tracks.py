"""
tracks.py: TrackBuilder, the tracks for the vertex fit, from the track finder's output.

A helix fitted to each track's hits (hitfit.py), as ACTS perigee parameters (d0, z0, phi, theta, q/p, t) in cm with a
covariance from the hit errors; with use_acts, ACTS propagates the tracks to the beam line through the detector,
refitting their hits first with acts_kalman_refit (acts.py, scripts/acts).
"""
import math

import torch
import torch.nn as nn

from .helix_tools import MM_PER_CM
from .hitfit import fit_hits
from .trackweights import LearnedWeights

STAND_IN_PERIGEE = (0.0, 0.0, 0.0, math.pi / 2, 1.0)         # of the slots the vertex fit does not use


class TrackBuilder(nn.Module):
    """
    The tracks for the vertex fit: each track's perigee parameters (cm) and errors, its straight line at the perigee,
    usability and weight, from the track finder's hits (a helix fit, optionally through ACTS) or given perigee tracks;
    in detector (Detector), through acts (ActsPropagator).

    Args:
        use_acts: ACTS builds each track's perigee parameters and covariance.
        noise_pt_threshold (GeV), valid_radius (cm), min_hits: track usability cuts.
        track_error_scale: multiplies the track errors.
        learn_weights: learnable per-track weight network, soft pT / beam-line gates and the Kalman fallback's
            covariance scale (LearnedWeights; start at the plain fit); weight_hidden_dim, gate_width_pt (GeV),
            gate_width_r (cm) configure them.
    """
    def __init__(
        self,
        detector,
        acts,
        use_acts: bool = False,
        noise_pt_threshold: float = 0.25,
        valid_radius: float = 1.0,
        min_hits: int = 3,
        track_error_scale: float = 2.5,
        learn_weights: bool = False,
        weight_hidden_dim: int = 32,
        gate_width_pt: float = 0.05,
        gate_width_r: float = 0.2,
    ):
        super().__init__()
        self.detector, self.acts = detector, acts
        self.use_acts = use_acts
        self.noise_pt_threshold = noise_pt_threshold
        self.valid_radius = valid_radius
        self.min_hits = min_hits
        self.track_error_scale = track_error_scale
        self.learn_weights = learn_weights
        self.learned = LearnedWeights(weight_hidden_dim, noise_pt_threshold, valid_radius, gate_width_pt, gate_width_r,
                                      acts.acts_kalman_fallback_covariance_scale) if learn_weights else None

    def start_acts(self):
        """Starts the ACTS worker in the background (with use_acts), so it is ready by the first forward pass."""
        if self.use_acts:
            self.acts.worker()

    def _usable(self, pT, beam_dca):
        """The track usability cuts: pT >= noise_pt_threshold and beam_dca < valid_radius (False where NaN)."""
        return (pT >= self.noise_pt_threshold) & (beam_dca < self.valid_radius)

    def track_fit_config(self):
        """The track-model settings."""
        return {k: getattr(part, k) for part, names in (
            (self.detector, ("Bz", "field_map", "beam_position", "normalization")),
            (self, ("noise_pt_threshold", "valid_radius", "min_hits", "use_acts")),
            (self.acts, ("acts_kalman_refit", "acts_kalman_material", "acts_energy_loss"))) for k in names}

    def forward(self, class_probs=None, mask_probs=None, points=None, padding_mask=None, track_parameters=None,
                track_covariance=None):
        """
        Args:
            class_probs: (B, T, 2) P(empty), P(real); always required (P(real) is the base track weight).
            mask_probs: (B, N, T); points: (B, N, 4) normalized hits; padding_mask: (B, N), True = real: the hits
                (unused with track_parameters).
            track_parameters, track_covariance: (B, T, 6), (B, T, 6, 6) given perigee tracks instead of hits
                (ACTS units: mm).

        Returns:
            dict: track_parameters (B, T, 6) cm, track_position, track_direction (B, T, 3), track_weight,
            track_quality_mask, track_sigma (B, T, 2), track_input_mask; acts_failed, acts_refit_failed,
            track_covariance as HybridVertexHead.forward.
            dict, the vertex fit's tracks (stand-ins where not input): perigee (B, T, 5) cm, covariance (B, T, 5, 5)
            x track_error_scale^2, bz (B, T) Bz at the perigee, n_hits (inf for given tracks), n_silicon_hits,
            input (track_input_mask), weight (B, T) (0 where not input), beam (2,) the beam line's (x, y);
            track_covariance (B, T, 5, 5): covariance of every track with a fit, also where not input (NaN: none);
            p_real (B, T) P(real), refit_failed (B, T) 1 where the Kalman refit failed.
        """
        lost, n_hits, n_silicon_hits, refit_failed = {}, None, None, None
        if track_parameters is None:
            fit = fit_hits(points, mask_probs, padding_mask, self.detector, self.min_hits)
            n_hits, n_silicon_hits = fit.n_hits, fit.n_silicon_hits
            if self.use_acts:
                track_parameters, track_covariance, refit_failed, lost = self._acts_tracks(fit)
        if track_parameters is None:
            # the hit fit as perigee tracks; its circle comes back with the field its pT and charge came from
            perigee, bz, covariance = fit.perigee(), fit.bz, fit.covariance(torch.zeros_like(fit.n_hits), False)
        else:
            perigee, bz, covariance = self._from_acts_units(track_parameters, track_covariance)
        outputs, inputs = self._weighted(class_probs, perigee, covariance)
        outputs.update(lost)
        if track_covariance is not None:
            outputs["track_covariance"] = track_covariance
        weight = inputs["weight"]
        return outputs, {
            **inputs, "bz": torch.as_tensor(bz, dtype=torch.float64, device=weight.device).expand(weight.shape),
            "n_hits": torch.full_like(weight, torch.inf) if n_hits is None else n_hits,
            "n_silicon_hits": torch.zeros_like(weight) if n_silicon_hits is None else n_silicon_hits,
            "p_real": class_probs[..., 1].double(),
            "refit_failed": torch.zeros_like(weight) if refit_failed is None else refit_failed.to(weight.dtype),
            "beam": perigee.new_tensor(self.detector.beam_position)}

    def _acts_tracks(self, fit):
        """ACTS's tracks of a HitFit (mm): parameters (B, T, 6), covariance (B, T, 6, 6) (inflated where the Kalman refit
        failed: those tracks count less), which refits failed (B, T) and the output masks acts_failed, acts_refit_failed."""
        parameters, covariance, ok, refitted = self.acts.perigee_tracks(fit)
        usable = self._usable(fit.helix["pT"], fit.helix["beam_dca"])
        lost = {"acts_failed": usable & ~ok}
        refit_failed = ok & ~refitted if self.acts.acts_kalman_refit else torch.zeros_like(ok)
        if self.acts.acts_kalman_refit:
            scale = self.learned.fallback_scale() if self.learn_weights else self.acts.acts_kalman_fallback_covariance_scale
            covariance = covariance * torch.where(refit_failed, scale, 1.0)[..., None, None]
            lost["acts_refit_failed"] = refit_failed & usable
        return parameters, covariance, refit_failed, lost

    def _from_acts_units(self, track_parameters, track_covariance):
        """Perigee tracks in ACTS units (mm) as perigee (B, T, 6) cm, Bz there (T) and covariance (B, T, 5, 5) cm."""
        if track_covariance is None:
            raise ValueError("track_parameters need their track_covariance")
        perigee = track_parameters.double() / track_parameters.new_tensor(        # d0, z0, t: mm -> cm
            [MM_PER_CM, MM_PER_CM, 1.0, 1.0, 1.0, MM_PER_CM], dtype=torch.float64)
        # with a field map: Bz at each track's perigee (beam line, z0)
        z0 = perigee[..., 1]
        bz = self.detector.bz_at(*(torch.full_like(z0, b) for b in self.detector.beam_position), z0)
        to_cm = track_covariance.new_tensor([1 / MM_PER_CM, 1 / MM_PER_CM, 1.0, 1.0, 1.0], dtype=torch.float64)
        return perigee, bz, track_covariance[..., :5, :5].double() * to_cm[:, None] * to_cm[None, :]

    def _weighted(self, class_probs, perigee, covariance):
        """Each track's usability and weight, from its perigee (B, T, 6) and covariance (B, T, 5, 5) in cm: forward's
        outputs of every route, and the vertex fit's perigee, covariance, input, weight and track_covariance."""
        sigma = torch.stack([covariance[..., 0, 0], covariance[..., 1, 1]], dim=-1).sqrt()
        bad = ~torch.isfinite(perigee[..., :5]).all(dim=-1)          # tracks without a fit
        pT, beam_dca = torch.sin(perigee[..., 3]) / perigee[..., 4].abs(), perigee[..., 0].abs()
        # tracks without a usable covariance get no weight (and a finite stand-in error) and are not usable
        has_sigma = (torch.isfinite(sigma).all(dim=-1) & (sigma > 0).all(dim=-1)
                     & torch.isfinite(covariance).all(dim=(-2, -1)))
        perigee = perigee.masked_fill(bad.unsqueeze(-1), float("nan"))
        weight = class_probs[..., 1].double() * has_sigma
        if self.learn_weights:
            factor, passes, soft = self.learned(class_probs, perigee, pT, beam_dca)
            quality = ~bad & has_sigma & passes                      # SVs too
            # straight-through gates: hard cuts forward, sigmoid gradients backward
            weight = weight * factor * (quality + soft - soft.detach())
        else:
            quality = ~bad & has_sigma & self._usable(pT, beam_dca)
            weight = weight * quality

        # straight line of each track at its perigee; tracks without a fit get a finite stand-in (weight 0)
        d0, z0, phi, theta = perigee[..., 0], perigee[..., 1], perigee[..., 2], perigee[..., 3]
        beam = self.detector.beam_position
        position = torch.stack([beam[0] - d0 * torch.sin(phi), beam[1] + d0 * torch.cos(phi), z0], dim=-1)
        direction = torch.stack([torch.sin(theta) * torch.cos(phi), torch.sin(theta) * torch.sin(phi),
                                 torch.cos(theta)], dim=-1)
        # the vertex fit's tracks: those with a weight, a fit and a finite covariance (the others: stand-ins, weight 0)
        covariance = covariance * self.track_error_scale ** 2
        fitted = (weight > 0) & ~bad & torch.isfinite(covariance).all(dim=(-2, -1))
        return {
            "track_parameters": perigee,
            "track_position": torch.where(bad.unsqueeze(-1), 0.0, position),
            "track_direction": torch.where(bad.unsqueeze(-1), direction.new_tensor([1.0, 0.0, 0.0]), direction),
            "track_weight": weight,
            "track_quality_mask": quality,
            "track_sigma": torch.where(has_sigma.unsqueeze(-1), sigma * self.track_error_scale, 1.0),
            "track_input_mask": fitted,
        }, {
            "perigee": torch.where(fitted.unsqueeze(-1), perigee[..., :5], perigee.new_tensor(STAND_IN_PERIGEE)),
            "covariance": torch.where(fitted[..., None, None], covariance,
                                      torch.eye(5, dtype=covariance.dtype, device=covariance.device)),
            "input": fitted, "weight": weight * fitted,
            "track_covariance": covariance.masked_fill(
                (bad | ~torch.isfinite(covariance).all(dim=(-2, -1)))[..., None, None], torch.nan)}
