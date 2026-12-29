"""
hybridheadv2.py: HybridHeadV2, all of v2 in one head: the hits and their backbone features in, the vertices out.

Kind: reconstruction, for use, not for training: its parts are trained by train_particle_head.py and
train_pair_vertex.py; track_vertex_trainer.load_hybridheadv2 puts them together from their checkpoints.

    ParticleHead (learned)    the tracks: each one's hits and state
    FittedLine (learned)      each track's line, fitted to its hits, and its errors
    find_pv (a fit)           the primary vertex
    PairVertexHead (learned)  the secondary vertices, from pairs of tracks

Shapes: B events, N hits, T tracks, L backbone feature layers, D feature width, K secondary vertices.
"""
import torch
import torch.nn as nn

from .fittedline import CURVATURE_BZ
from .helix_tools import K_CM
from .trackformat import from_particle_head


class HybridHeadV2(nn.Module):
    """
    Args:
        particle_head, fitted_line, pair_head: the trained ParticleHead, FittedLine and PairVertexHead.
        find_pv: Tracks -> HybridVertexHead's outputs without secondary vertices (track_vertex_trainer.vertex_finder);
            not a module: made for the device the head is used on.
        bz: T, the field. The vertices are found in curvature, without it; it only gives the momenta their unit and the
            charges their sign.
    """

    def __init__(self, particle_head, fitted_line, find_pv, pair_head, bz):
        super().__init__()
        if not bz:
            raise ValueError(f"bz must be the field in T, not {bz}: without one there is no momentum")
        self.particle_head, self.fitted_line, self.pair_head = particle_head, fitted_line, pair_head
        self.find_pv, self.bz = find_pv, bz

    @torch.no_grad()
    def forward(self, points, features, padding_mask, decays=True):
        """
        Args:
            points: (B, N, 4) normalized hits; features: (L, B, N, D) the backbone's, of the kind the particle head was
                trained on; padding_mask: (B, N) bool, the real hits.
            decays: the secondary vertices are the pairs ranked by P(decay); False: by P(any kind but none).

        Returns HybridVertexHead.forward's outputs (of the PV, the tracks and the secondary vertices),
        PairVertexHead.vertex_outputs' sv_kind and sv_probability, and the tracks' class_probs (B, T, 2) and mask_probs
        (B, N, T). Positions in cm (track_covariance: mm), momenta in GeV.
        """
        found = self.particle_head(points, features.float(), padding_mask, True)
        lines, beam = self.fitted_line(found, points, padding_mask), self.fitted_line.detector.beam_position
        tracks = from_particle_head(lines, beam, CURVATURE_BZ)
        result = self.find_pv(tracks)
        pv = result["vertex_estimate"], result["vertex_covariance"]
        pairs = self.pair_head.pairs(tracks, *pv)
        secondary = self.pair_head.vertex_outputs(self.pair_head(pairs, tracks), pairs, tracks, *pv, decays=decays)
        return self._in_gev({**result, **secondary, **{key: found[key] for key in ("class_probs", "mask_probs")}})

    def _in_gev(self, out):
        """out, made in curvature (pT in cm), with q/p in 1/GeV and momenta in GeV."""
        gev_per_cm = K_CM * self.bz                         # its sign: the charge of a clockwise track
        scale = out["track_parameters"].new_ones(6)         # d0, z0, phi, theta, q/p, time
        scale[4] = 1 / gev_per_cm
        return {**out, "track_parameters": out["track_parameters"] * scale,
                "track_covariance": out["track_covariance"] * scale[:, None] * scale,
                "sv_momentum": out["sv_momentum"] * abs(gev_per_cm)}
