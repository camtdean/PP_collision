"""
trackweights.py: LearnedWeights, TrackBuilder's learnable parts.
"""
import math

import torch
import torch.nn as nn


class LearnedWeights(nn.Module):
    """
    A learnable per-track weight, soft pT / beam-line gates and the Kalman fallback's covariance scale; all start at the
    plain fit.

    Args:
        hidden_dim: the weight network's hidden width.
        pt_threshold (GeV), beam_radius (cm), fallback_scale: where the gates and the scale start.
        gate_width_pt (GeV), gate_width_r (cm): the gates' starting widths.
    """
    def __init__(self, hidden_dim, pt_threshold, beam_radius, gate_width_pt, gate_width_r, fallback_scale):
        super().__init__()
        # 6 inputs: class_probs (2) + (q/(pT+1), theta, sin phi, cos phi) at the perigee; position excluded
        self.track_weight_network = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),  # weights must be >= 0
        )
        # start at the pure-maths weights: zero last layer, softplus(log(e - 1)) = 1
        nn.init.zeros_(self.track_weight_network[2].weight)
        nn.init.constant_(self.track_weight_network[2].bias, math.log(math.e - 1))
        # the usable cuts as learnable gates; widths and the scale as logs (> 0)
        self.pt_threshold = nn.Parameter(torch.tensor(float(pt_threshold)))
        self.beam_radius = nn.Parameter(torch.tensor(float(beam_radius)))
        self.log_gate_width_pt = nn.Parameter(torch.tensor(math.log(gate_width_pt)))
        self.log_gate_width_r = nn.Parameter(torch.tensor(math.log(gate_width_r)))
        self.log_kalman_fallback_scale = nn.Parameter(torch.tensor(math.log(fallback_scale)))

    def fallback_scale(self):
        """The covariance scale of tracks whose Kalman refit failed."""
        return self.log_kalman_fallback_scale.exp().double()

    def forward(self, class_probs, perigee, pT, beam_dca):
        """
        Each track's weight factor (B, T), whether it passes the cuts, and the soft gates' value (for the gradient),
        from class_probs (B, T, 2) and its perigee (B, T, 6), pT (GeV) and beam_dca (cm); filler without a fit.
        """
        pT, beam_dca = pT.nan_to_num(0.0), beam_dca.nan_to_num(1e6)
        q, phi, theta = torch.sign(perigee[..., 4]).nan_to_num(1.0), perigee[..., 2], perigee[..., 3]
        features = torch.stack([q / (pT + 1.0), theta.nan_to_num(torch.pi / 2), torch.sin(phi).nan_to_num(0.0),
                                torch.cos(phi).nan_to_num(1.0)], dim=-1)
        dtype = self.pt_threshold.dtype
        factor = self.track_weight_network(torch.cat([class_probs.to(dtype), features.to(dtype)], dim=-1)).squeeze(-1)
        soft = (torch.sigmoid((pT - self.pt_threshold) / self.log_gate_width_pt.exp())
                * torch.sigmoid((self.beam_radius - beam_dca) / self.log_gate_width_r.exp()))
        return factor.double(), (pT >= self.pt_threshold.detach()) & (beam_dca < self.beam_radius.detach()), soft
