"""
variation.py: events as a somewhat different detector would give them, so that a vertex head trained on the simulation
tolerates a beam elsewhere, a worse resolution or missing hits: tracks varied during training (vary_tracks), hits altered
before the backbone to test it (alter_hits).
"""
import math

import torch

from .detector import _unnormalize_hits


def alteration(kind, detector, shift=0.1, resolution=1.5, drop=0.1):
    """
    alter_hits's settings for a named alteration: none; beam_shift, by shift (cm) in x; resolution, the TPC hit errors of
    detector (Detector) x resolution; drop_hits, a share drop of the hits lost.
    """
    if resolution < 1:
        raise ValueError("resolution must be >= 1: hits can only be smeared")
    extra = math.sqrt(resolution ** 2 - 1)
    kinds = {"none": {}, "beam_shift": {"beam_shift": (shift, 0.0)}, "drop_hits": {"drop": drop}, "resolution": {
        "extra_sigma_rphi": extra * detector.hit_sigma_rphi, "extra_sigma_z": extra * detector.hit_sigma_z}}
    if kind not in kinds:
        raise ValueError(f"unknown alteration {kind!r}: {', '.join(kinds)}")
    return kinds[kind]


def alter_hits(points, padding_mask, normalization, beam_shift=(0.0, 0.0), extra_sigma_rphi=0.0, extra_sigma_z=0.0, drop=0.0,
               generator=None, pad_value=-100.0, origin=None):
    """
    Args:
        points: (B, N, 4) normalized hits; padding_mask: (B, N), True = real; normalization: TPC_NORMALIZATION's keys.
        beam_shift: (x, y) cm by which the particles' origins move: each hit goes to where its track, moved along, crosses
            the hit's radius (the detector stays; a bent track also turns, by less than 1 mrad).
        extra_sigma_rphi, extra_sigma_z: cm of Gaussian smearing; drop: probability that a hit is lost.
        generator: of the random numbers, on points's device; pad_value: of the padded rows.
        origin: (B, N, 3) cm where each hit's particle comes from, for beam_shift's change of z (None or not finite: the
            detector's centre).

    Returns:
        points, padding_mask: the altered hits, the real ones first, in their order; kept: (B, M) the row each came from
        (for its truth).
    """
    kept = torch.arange(points.shape[1], device=points.device).expand(padding_mask.shape)
    if not (any(beam_shift) or extra_sigma_rphi or extra_sigma_z or drop):
        return points, padding_mask, kept
    random = lambda draw: draw(padding_mask.shape, generator=generator, device=points.device, dtype=torch.float64)  # noqa: E731
    new = points.clone()
    if any(beam_shift) or extra_sigma_rphi or extra_sigma_z:
        scale = lambda v, name: (v - normalization[name][0]) / (normalization[name][1] - normalization[name][0])  # noqa: E731
        xyz, r = _unnormalize_hits(points.double(), normalization)
        x, y, z = xyz[..., 1:].unbind(-1)
        phi = torch.atan2(y, x)
        if any(beam_shift):
            start = torch.zeros_like(xyz[..., 1:]) if origin is None else origin.to(xyz)
            start = torch.where(torch.isfinite(start).all(-1, keepdim=True), start, 0.0)
            slope = (z - start[..., 2]) / torch.hypot(x - start[..., 0], y - start[..., 1]).clamp(min=1.0)
            z = z - slope * (beam_shift[0] * torch.cos(phi) + beam_shift[1] * torch.sin(phi))
            phi = phi + (beam_shift[1] * torch.cos(phi) - beam_shift[0] * torch.sin(phi)) / r
        phi = phi + extra_sigma_rphi * random(torch.randn) / r
        z = z + extra_sigma_z * random(torch.randn)
        new[..., 1] = scale(torch.asinh(z / r), "eta_lim").to(new.dtype)
        new[..., 2] = scale(torch.remainder(phi + math.pi, 2 * math.pi) - math.pi, "phi_lim").to(new.dtype)
    real = padding_mask & (random(torch.rand) >= drop)
    kept = torch.where(real, kept.double(), torch.inf).argsort(dim=1, stable=True)[:, :max(1, int(real.sum(dim=1).max()))]
    real = real.gather(1, kept)
    return new.gather(1, kept.unsqueeze(-1).expand(-1, -1, new.shape[-1])).masked_fill(~real.unsqueeze(-1), pad_value), real, kept


def vary_tracks(inputs, truth, generator, true_error_ratio=0.71, resolution=1.5, misstatement=0.1, beam=0.02, drop=0.1):
    """
    A batch of the vertex fit's tracks with a random change of each event.

    Args:
        inputs, truth: TrackBuilder's second dict and its truth (trackexport.TrackExport.batch's); not changed.
        generator: of the random numbers, on their device.
        true_error_ratio: true / stated d0 and z0 errors of the tracks as they come (0.71: measured on simulation at
            track_error_scale 2.5).
        resolution: the errors grow by a factor f from 1 to this (uniform in log f), and d0 and z0 are smeared to match
            (not where the covariance is not positive definite).
        misstatement: the stated errors alone are then up to this share too large or too small.
        beam: the event moves by up to this in x and y (cm) while the beam line it is measured from stays.
        drop: probability that a track is lost.
    """
    weight, perigee, used = inputs["weight"], inputs["perigee"].clone(), inputs["input"]
    uniform = lambda *shape: torch.rand(shape, generator=generator, device=weight.device, dtype=weight.dtype)  # noqa: E731
    n_events = len(weight)
    f = resolution ** uniform(n_events, 1)
    stated = f * (1 + misstatement) ** (2 * uniform(n_events, 1) - 1)
    noise = torch.randn((*weight.shape, 2, 1), generator=generator, device=weight.device, dtype=weight.dtype)
    root, failed = torch.linalg.cholesky_ex(inputs["covariance"][..., :2, :2])
    root = true_error_ratio * root.masked_fill((failed != 0)[..., None, None], 0.0)
    perigee[..., :2] += (f ** 2 - 1).sqrt().unsqueeze(-1) * (root @ noise).squeeze(-1)
    # a track moved by (x, y): its perigee to the fixed beam line slides along it
    move = torch.cat([beam * (2 * uniform(n_events, 2) - 1), weight.new_zeros(n_events, 1)], -1).unsqueeze(1)
    phi, theta = perigee[..., 2], perigee[..., 3]
    perigee[..., 0] += -move[..., 0] * torch.sin(phi) + move[..., 1] * torch.cos(phi)
    perigee[..., 1] -= (move[..., 0] * torch.cos(phi) + move[..., 1] * torch.sin(phi)) / torch.tan(theta)
    kept = used & (uniform(*weight.shape) >= drop)
    inputs = {**inputs, "perigee": torch.where(used.unsqueeze(-1), perigee, inputs["perigee"]),
              "covariance": torch.where(used[..., None, None], inputs["covariance"] * (stated ** 2)[..., None, None],
                                        inputs["covariance"]), "input": kept, "weight": weight * kept}
    return inputs, {**truth, **{key: truth[key] + move.to(truth[key].dtype) for key in ("track_origin", "vertices", "sv_position")}}
