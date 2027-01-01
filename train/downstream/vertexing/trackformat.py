"""
trackformat.py: Tracks, the one format in which tracks go from any source to any vertex head (ACTS's perigee tracks).

Kind: reconstruction. Takes a source's tracks (ParticleHead's output, or the TrackBuilder's); gives Tracks, which
HybridVertexHead and TrackVertexHead take.

Shapes: B events, T tracks, N hits.
"""
from typing import NamedTuple

import torch

from .helix_tools import MM_PER_CM


class Tracks(NamedTuple):
    """
    Tracks at their closest point to the beam line, float64.

    p_real: (B, T) probability that the track is a real particle (0: an empty slot, its other values stand-ins).
    parameters: (B, T, 6) d0, z0 (mm), phi, theta, q/p (1/GeV), time (unused: 0).
    covariance: (B, T, 6, 6) theirs, the errors as the source means them (HybridVertexHead: track_error_scale 1).
    beam: the beam line's x, y (cm); bz: the field (T) the tracks were made with.
    source: what made them, for messages.
    hits: (B, N, T) probability that the hit is the track's, or None; only for scoring, no vertex head may need it.
    decay_parameters, decay_covariance: as parameters and covariance, a second line for vertices away from the beam line, not pulled
        to it; None: the one line serves for both.
    state: (B, T, E) the particle head's track states, or None.
    """
    p_real: torch.Tensor
    parameters: torch.Tensor
    covariance: torch.Tensor
    beam: tuple
    bz: float
    source: str
    hits: torch.Tensor | None = None
    decay_parameters: torch.Tensor | None = None
    decay_covariance: torch.Tensor | None = None
    state: torch.Tensor | None = None

    def head_inputs(self):
        """HybridVertexHead.forward's arguments."""
        return {"class_probs": torch.stack([1 - self.p_real, self.p_real], -1), "track_parameters": self.parameters,
                "track_covariance": self.covariance}


def _with_time(parameters, covariance):
    """(B, T, 5) and (B, T, 5, 5) with the unused time: 0, variance 1, no correlation."""
    full = torch.eye(6, dtype=covariance.dtype, device=covariance.device).repeat(*covariance.shape[:2], 1, 1)
    full[..., :5, :5] = covariance
    return torch.cat([parameters, torch.zeros_like(parameters[..., :1])], -1), full


def _from_line(line, whiten):
    """Lines (B, T, 5) (cm, charge / pT) and their errors (particlehead.triangular) as Tracks' parameters and covariance."""
    line = line.double()
    sin, one = torch.sin(line[..., 3]), torch.ones_like(line[..., 3])
    scale = torch.stack([MM_PER_CM * one, MM_PER_CM * one, one, one, sin], -1)          # q/p = q/pT x sin(theta)
    derivatives = torch.diag_embed(scale)
    derivatives[..., 4, 3] = line[..., 4] * torch.cos(line[..., 3])
    # covariance = root root^T; whiten is lower triangular
    root = derivatives @ torch.linalg.solve_triangular(
        whiten.double(), torch.eye(5, dtype=line.dtype, device=line.device), upper=False)
    return _with_time(line * scale, root @ root.mT)


def from_particle_head(out, beam, bz):
    """ParticleHead's or FittedLine's output as Tracks (with FittedLine's decay lines); beam (x, y) cm and bz T: those its lines
    were made with (FittedLine: CURVATURE_BZ)."""
    decay = _from_line(out["decay_line"], out["decay_whiten"]) if "decay_line" in out else (None, None)
    return Tracks(out["class_probs"][..., 1].double(), *_from_line(out["line"], out["whiten"]), tuple(map(float, beam)), float(bz),
                  "particle head", out["mask_probs"], *decay, out.get("state"))


def from_track_builder(inputs, bz):
    """
    The TrackBuilder's tracks (its second dict, or TrackExport.batch's inputs; cm) as Tracks, with the errors the vertex fit
    used (x its track_error_scale). bz: T, the detector's Bz. Not kept: hit counts (the SV search's and the scorer's inputs)
    and Bz at each track.
    """
    scale = inputs["perigee"].new_tensor([MM_PER_CM, MM_PER_CM, 1.0, 1.0, 1.0])
    return Tracks(inputs["weight"], *_with_time(inputs["perigee"] * scale, inputs["covariance"] * scale[:, None] * scale),
                  tuple(inputs["beam"].tolist()), float(bz), "track builder")


def check_reference(tracks, beam, bz, tolerance=1e-6):
    """ValueError unless tracks were made with the consumer's beam line (x, y; cm) and field bz (T), to tolerance."""
    beam = tuple(map(float, beam))
    if max(abs(a - b) for a, b in zip((*tracks.beam, tracks.bz), (*beam, bz), strict=True)) > tolerance:
        raise ValueError(f"the {tracks.source}'s tracks were made with beam line {tracks.beam} cm and field {tracks.bz} T, "
                         f"not this vertex head's {beam} cm and {bz} T")
