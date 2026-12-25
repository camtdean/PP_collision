"""
calibration.py: self-calibration of HybridVertexHead's tracks, from the tracks alone (no truth, no retraining): Calibration,
the beam line's shift in x and y, one factor on all track errors and one on the primary vertex's stated error; calibrate
measures them, calibration_losses trains the first three. cm. The track factor is meant relative to the simulation (reference),
whose own misstated errors the vertex cuts and the track scorers are made for, or is left out (scale_tracks); the vertex
factor only corrects what is reported, and only without a scorer. One calibration serves every head.

It cannot see what all tracks of an event share (a common z shift, field distortions), nor errors wrong by different
factors for different tracks.
"""
import json
import math

import torch
import torch.nn as nn

from .helix_tools import _transport
from .scores import pull_spread
from .trackloss import error_nll
from .vertexfit import _events


class Calibration(nn.Module):
    """
    Args:
        beam_xy: (x, y) cm added to the Detector's beam_position.
        error_scale: factor on every track error, on top of the TrackBuilder's track_error_scale.
        vertex_error_scale: factor on the primary vertex's error as HybridVertexHead reports it (vertex_covariance); the
            vertices and the SVs do not change. Not applied with a scorer, whose k corrects the errors itself.
        trainable: whether the three numbers (parameters beam_xy, log_error_scale) take gradients.
    """
    def __init__(self, beam_xy: tuple = (0.0, 0.0), error_scale: float = 1.0, vertex_error_scale: float = 1.0,
                 trainable: bool = False):
        super().__init__()
        if len(beam_xy) != 2 or not all(map(math.isfinite, (*beam_xy, error_scale, vertex_error_scale))) or min(
                error_scale, vertex_error_scale) <= 0:
            raise ValueError("beam_xy must be two finite numbers, error_scale and vertex_error_scale finite and > 0")
        self.beam_xy = nn.Parameter(torch.tensor(beam_xy, dtype=torch.float64), requires_grad=trainable)
        self.log_error_scale = nn.Parameter(torch.tensor(math.log(error_scale), dtype=torch.float64), requires_grad=trainable)
        self.vertex_error_scale = vertex_error_scale

    def settings(self):
        """HybridVertexHead's calibration setting with these values."""
        return {"beam_xy": self.beam_xy.tolist(), "error_scale": self.log_error_scale.exp().item(),
                "vertex_error_scale": self.vertex_error_scale}

    def save(self, path, info):
        """Writes the values and info (plain values: how they were measured) as JSON."""
        with open(path, "w") as f:
            json.dump({**self.settings(), "info": info}, f, indent=1)

    @classmethod
    def load(cls, path):
        """The Calibration of a file of save, and its info."""
        with open(path) as f:
            saved = json.load(f)
        return cls(saved["beam_xy"], saved["error_scale"], saved.get("vertex_error_scale", 1.0)), saved["info"]

    def _move(self, perigee, covariance, bz, beam):
        """Perigee parameters (..., 5) and covariance at the shifted beam line, the covariance x error_scale^2."""
        if self.beam_xy.requires_grad or self.beam_xy.any():        # (unmoved: exactly the same)
            perigee, covariance, _ = _transport(perigee, covariance, bz, beam, torch.cat([
                beam + self.beam_xy, beam.new_zeros(1)]))
        return perigee, covariance * (2 * self.log_error_scale).exp()

    def forward(self, inputs):
        """inputs (TrackBuilder's second dict) measured from the shifted beam line, with the scaled errors."""
        perigee, covariance = self._move(inputs["perigee"], inputs["covariance"], inputs["bz"], inputs["beam"])
        used = inputs["input"]                  # the stand-ins of the others stay
        return {**inputs, "perigee": torch.where(used.unsqueeze(-1), perigee, inputs["perigee"]),
                "covariance": torch.where(used[..., None, None], covariance, inputs["covariance"]),
                "beam": inputs["beam"] + self.beam_xy}

    def move_tracks(self, tracks, inputs):
        """TrackBuilder's two dicts, both calibrated; track_covariance (ACTS's, mm) of tracks stays as it is."""
        parameters, moved = tracks["track_parameters"], self(inputs)
        fitted = torch.isfinite(parameters[..., :5]).all(-1)
        known = fitted & inputs["input"] if "track_covariance" not in inputs else fitted & torch.isfinite(
            inputs["track_covariance"]).all((-2, -1)) & (inputs["track_covariance"].diagonal(dim1=-2, dim2=-1)[..., :2] > 0).all(-1)
        covariance = torch.where(known[..., None, None], inputs.get("track_covariance", inputs["covariance"]),
                                 torch.eye(5, dtype=torch.float64, device=known.device))
        own = torch.where(fitted.unsqueeze(-1), parameters[..., :5], inputs["perigee"])
        perigee, covariance = self._move(own, covariance, inputs["bz"], inputs["beam"])
        if "track_covariance" in inputs:
            moved["track_covariance"] = covariance.masked_fill(~known[..., None, None], torch.nan)
        tracks = {**tracks, "track_parameters": torch.where(fitted.unsqueeze(-1), torch.cat(
            [perigee, parameters[..., 5:]], -1), parameters), "track_sigma": torch.where(
                known.unsqueeze(-1), covariance.diagonal(dim1=-2, dim2=-1)[..., :2].sqrt(), tracks["track_sigma"])}
        if "track_position" in tracks:
            d0, z0, phi, theta, _ = perigee.unbind(-1)
            position = torch.stack([moved["beam"][0] - d0 * torch.sin(phi), moved["beam"][1] + d0 * torch.cos(phi), z0], -1)
            direction = torch.stack([torch.sin(theta) * torch.cos(phi), torch.sin(theta) * torch.sin(phi), torch.cos(theta)], -1)
            for key, value in (("track_position", position), ("track_direction", direction)):
                tracks[key] = torch.where(fitted.unsqueeze(-1), value, tracks[key])
        return tracks, moved


# ------------------------------------------------------------------------------------------------
# Measuring
# ------------------------------------------------------------------------------------------------

def fit_beam(batches, dof=4.0, iterations=20, min_tracks=200, min_events=50, max_error=0.02, max_d0=torch.inf, max_rounds=20):
    """
    The beam line's (x, y) (cm) from the tracks' beam line and its error: d0 = -x sin(phi) + y cos(phi) fitted to the
    input tracks, reweighted iterations times as Student-t residuals with dof degrees of freedom (far tracks count
    little). The errors come from the scatter of the events, not from the stated track errors.
    A cut on the tracks' d0 from the assumed beam line pulls the result towards it: with max_d0 the fit is repeated on the
    tracks within max_d0 - |(x, y)| of its last result, a window that the cut leaves whole, until it settles.

    Args:
        batches: TrackBuilder's second dicts, an iterable.
        min_tracks, min_events, max_error (cm): ValueError with fewer tracks or events with tracks (the errors come from
            their scatter), or an error in x or y above it.
        max_d0: cm, the cut the tracks passed (TrackBuilder's valid_radius).
        max_rounds: ValueError if the result still changes by more than a tenth of its error after this many.
    """
    parts, n_events = [(torch.zeros(0, dtype=torch.long), *[torch.zeros(0, dtype=torch.float64)] * 4)], 0
    for inputs in batches:
        used = inputs["input"]
        parts.append((used.nonzero()[:, 0] + n_events, *(v[used] for v in (
            inputs["perigee"][..., 0], inputs["perigee"][..., 2], inputs["covariance"][..., 0, 0], inputs["weight"]))))
        n_events += len(used)
    everything = [torch.cat(v) for v in zip(*parts[n_events > 0:], strict=True)]
    xy, near = everything[1].new_zeros(2), torch.ones_like(everything[0], dtype=torch.bool)
    for _ in range(max_rounds):
        before = xy
        xy, error = _fit_beam_once(*(v[near] for v in everything), n_events, dof, iterations, min_tracks, min_events, max_error)
        if max_d0 == torch.inf or ((xy - before).abs() <= 0.1 * error).all():
            return xy, error
        _, d0, phi, _, _ = everything
        near = (d0 + xy[0] * torch.sin(phi) - xy[1] * torch.cos(phi)).abs() < max_d0 - xy.norm()
    raise ValueError(f"the beam line's position has not settled after {max_rounds} rounds")


def _fit_beam_once(event, d0, phi, variance, weight, n_events, dof, iterations, min_tracks, min_events, max_error):
    """fit_beam's fit to the given tracks (n,), event: each one's of n_events."""
    if len(d0) < min_tracks:
        raise ValueError(f"{len(d0)} tracks are too few to measure the beam line: {min_tracks} needed")
    if (n := len(event.unique())) < min_events:
        raise ValueError(f"{n} events are too few to measure the beam line: {min_events} needed")
    design = torch.stack([-torch.sin(phi), torch.cos(phi)], -1)
    square = lambda w: design.T @ (w.unsqueeze(-1) * design)  # noqa: E731
    xy, residual = d0.new_zeros(2), torch.zeros_like(d0)
    for _ in range(iterations):
        w = weight * (dof + 1) / (dof * variance + residual ** 2)
        # (one direction only: singular; the error below says so)
        xy = torch.linalg.pinv(square(w), hermitian=True) @ (design.T @ (w * d0))
        residual = d0 - design @ xy
    spread = dof * variance + residual ** 2
    slope, singular = torch.linalg.inv_ex(square(weight * (dof + 1) * (dof * variance - residual ** 2) / spread ** 2))
    push = d0.new_zeros(n_events, 2).index_add(0, event, (weight * (dof + 1) * residual / spread).unsqueeze(-1) * design)
    error = (slope @ (push.T @ push) @ slope).diagonal().sqrt()
    if singular or not (error <= max_error).all():
        raise ValueError(f"the tracks do not measure the beam line: errors {error.tolist()} cm in x and y, at most {max_error} "
                         "allowed (too few tracks, or all in one direction)")
    return xy, error


def split_pulls(head, inputs, generator, prior_sigma_z=10.0):
    """
    The z difference (cm) of two vertices per event, each fitted to a random half of its input tracks (>= 2 each), and its
    stated error (n,): of the events with >= 4, a density seed (where both fits start) and two tracks in each fit.

    Args:
        head: a HybridVertexHead (its calibration is not applied here, nor its scorer: that sees all tracks of an event, so
            the halves would not be independent); inputs: TrackBuilder's second dict, also calibrated.
        generator: of the halves, on inputs' device; prior_sigma_z: cm of the vertices' prior in z, wide: it is
            common to the two.
    """
    enough = inputs["input"].sum(-1) >= 4
    if not enough.any():
        return (inputs["weight"].new_zeros(0),) * 2
    tracks = _events(inputs, enough)
    used = tracks["input"]
    z = head.primary.seed_z(tracks, tracks["weight"])
    order = torch.rand(used.shape, generator=generator, device=used.device).masked_fill(~used, 2.0).argsort(-1).argsort(-1)
    first = order < used.sum(-1, keepdim=True) // 2
    seeds = torch.cat([tracks["beam"].expand(len(z), 2), z.nan_to_num().unsqueeze(-1)], -1).unsqueeze(1).expand(-1, 2, -1)
    state = head.vertex_fit.fit_once(seeds, torch.stack([used & first, used & ~first], 1).to(z.dtype), tracks, prior_variance=[
        head.vertex_fit.initial_variance] * 2 + [prior_sigma_z ** 2])
    ok = torch.isfinite(z) & ((state["weight"] >= 0.5).sum(-1) >= 2).all(-1)
    return ((state["position"][:, 0, 2] - state["position"][:, 1, 2])[ok],
            state["covariance"][..., 2, 2].sum(-1).sqrt()[ok])


@torch.no_grad()
def calibrate(head, export, seed=0, batch_size=512, min_splits=200, tolerance=0.01, max_rounds=5, reference=(1.0, 0.0),
              scale_tracks=True):
    """
    The Calibration of a TrackExport's events (without the one head has): the beam line (fit_beam), then the error scale: the
    one that makes split_pulls' spread 1, divided by the simulation's; last the vertex error scale: the spread left with these two.
    The halves cannot show far outliers of whole events, and track errors stated too small make both halves drop good tracks: the
    vertex error can then still come out too small.

    Args:
        seed: of the random halves, the same in each round; batch_size: events per call.
        min_splits: ValueError with fewer usable events in split_pulls.
        tolerance, max_rounds: the error scale is measured again with the last one applied until it changes by less than
            this share, at most this often.
        reference: measured_scale and measured_scale_error of the simulation's info; (1, 0): none, honest errors.
        scale_tracks: False: the track errors stay as they are (error_scale 1), for a head whose cuts are made for them;
            only the vertex error is corrected, and no simulation is needed.

    Returns:
        the Calibration and info: beam_xy_error (cm), measured_scale (before the division) and its error, reference_scale,
        error_scale_error, last_change (the last round's share), settled (whether it is below tolerance), n_tracks,
        n_events, n_splits, vertex_error_scale_error.
    """
    batches = torch.arange(len(export)).split(batch_size)
    xy, xy_error = fit_beam((export.batch(events)[1] for events in batches), max_d0=head.tracks.valid_radius)

    def halves(scale):
        """pull_spread of split_pulls with the track errors x scale, and its number of events."""
        calibration, generator = Calibration(xy.tolist(), scale).to(xy.device), torch.Generator(xy.device).manual_seed(seed)
        difference, sigma = (torch.cat(v).cpu().numpy() for v in zip(*(
            split_pulls(head, calibration(export.batch(events)[1]), generator) for events in batches), strict=True))
        if len(difference) < min_splits:
            raise ValueError(f"{len(difference)} usable splits are too few to measure the error scale: {min_splits} needed")
        return *map(float, pull_spread(difference, sigma)), len(difference)

    scale = 1.0
    for _ in range(max_rounds if scale_tracks else 1):
        spread, spread_error, n_splits = halves(scale)
        scale *= spread
        if abs(spread - 1) < tolerance:
            break
    share, error_scale = spread_error / spread, scale / reference[0] if scale_tracks else 1.0
    vertex_scale, vertex_scale_error, _ = halves(error_scale)
    return Calibration(xy.tolist(), error_scale, vertex_scale), {
        "beam_xy_error": xy_error.tolist(), "measured_scale": scale, "measured_scale_error": scale * share,
        "reference_scale": reference[0], "error_scale_error": error_scale * math.hypot(
            share, reference[1] / reference[0]) if scale_tracks else 0.0,
        "last_change": spread - 1 if scale_tracks else 0.0, "settled": not scale_tracks or abs(spread - 1) < tolerance,
        "n_tracks": sum(export.batch(events)[1]["input"].sum().item() for events in batches), "n_events": len(export),
        "n_splits": n_splits, "vertex_error_scale_error": vertex_scale_error}


def calibration_losses(calibration, head, inputs, generator, reference_scale=1.0, dof=4.0):
    """
    The losses (error_nll, dof) for a trainable calibration: beam, of the input tracks' d0 from its beam line (moves beam_xy
    only; least at fit_beam's result), and split, of split_pulls (moves the error scale only; least at calibrate's for
    Gaussian pulls, above it when some are far off; reference_scale: the simulation's measured_scale). 0 without tracks.
    """
    moved, used = calibration(inputs), inputs["input"]
    # as in fit_beam: only the window that the cut on d0 leaves whole
    used = used & (moved["perigee"][..., 0].detach().abs() < head.tracks.valid_radius - calibration.beam_xy.detach().norm())
    weight = inputs["weight"][used]
    beam = error_nll(moved["perigee"][..., 0][used], moved["covariance"][..., 0, 0][used].detach().sqrt(), dof)
    with torch.no_grad():
        difference, sigma = split_pulls(head, moved, generator)
    log_scale = calibration.log_error_scale
    split = error_nll(difference, sigma * reference_scale * (log_scale - log_scale.detach()).exp(), dof)
    return {"beam": (weight * beam).sum() / weight.sum().clamp(min=1e-300), "split": split.sum() / max(1, len(split))}
