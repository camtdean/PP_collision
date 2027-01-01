"""
trackscorer.py: TrackScorer, HybridVertexHead's per-track network: from TrackBuilder's tracks (and the backbone's features
of each track) the score for coming from a primary vertex and a factor on the z0 error.
"""
import math

import torch
import torch.nn as nn


class TrackScorer(nn.Module):
    """
    Each track's logit of coming from a primary vertex and log of its z0 error factor k (fp32 inside, float64 out).

    Args:
        kind: small: one hidden layer of 32 on the track alone, k = 1; attention: self-attention over the event's tracks.
        feature_dim: width of the backbone features of a track (attention; 0: none).
        width, layers, heads: the attention stack.
        p_start: the score every track starts with, in (0, 1).
        k_limit: k stays within 1 / k_limit to k_limit (> 1); it starts at 1.
    """
    def __init__(self, kind: str = "attention", feature_dim: int = 0, width: int = 128, layers: int = 2, heads: int = 4,
                 p_start: float = 0.95, k_limit: float = 10.0):
        super().__init__()
        if kind not in ("small", "attention") or not 0 < p_start < 1 or k_limit <= 1:
            raise ValueError("kind must be small or attention, p_start in (0, 1), k_limit > 1")
        if kind == "small" and feature_dim:
            raise ValueError("kind small takes no features (feature_dim)")
        self.kind, self.feature_dim, self.width, self.layers, self.heads = kind, feature_dim, width, layers, heads
        self.p_start, self.k_limit = p_start, k_limit
        if kind == "small":
            self.body = nn.Sequential(nn.Linear(7, 32), nn.GELU())
            self.output = nn.Linear(32, 1)
        else:
            self.embed = nn.Linear(13, width)
            self.embed_features = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width)) if feature_dim else None
            self.body = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True), layers, nn.LayerNorm(width), enable_nested_tensor=False)
            self.output = nn.Linear(width, 2)
        # every track starts at p_start and k = 1
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.output.bias[0] = math.log(p_start / (1 - p_start))

    def settings(self):
        """The arguments that rebuild this network."""
        return {k: getattr(self, k) for k in ("kind", "feature_dim", "width", "layers", "heads", "p_start", "k_limit")}

    def _track_inputs(self, tracks, z_reference):
        """The network's inputs per track (B, T, 7 or 13), float64."""
        d0, z0, phi, theta, qop = tracks["perigee"].unbind(-1)
        p_real = tracks["p_real"]
        momentum = [torch.sign(qop) / (torch.sin(theta) / qop.abs() + 1.0), theta, torch.sin(phi), torch.cos(phi)]
        if self.kind == "small":
            return torch.stack([1 - p_real, p_real, *momentum, d0.abs()], -1)
        given = torch.isinf(tracks["n_hits"])                   # given tracks: no hit count
        return torch.stack([
            p_real, *momentum, d0, z0 - z_reference.unsqueeze(-1), 0.5 * torch.log(tracks["covariance"][..., 0, 0]),
            0.5 * torch.log(tracks["covariance"][..., 1, 1]), tracks["n_hits"].masked_fill(given, 0.0) / 50,
            tracks["n_silicon_hits"] / 5, tracks["refit_failed"], given.to(d0.dtype)], -1)

    def forward(self, tracks, z_reference, features=None):
        """
        Args:
            tracks: the vertex fit's tracks (TrackBuilder.forward's second dict).
            z_reference: (B,) cm, the z that z0 is measured from.
            features: (B, T, feature_dim) the backbone's features of each track.

        Returns:
            dict: logit, log_k (B, T), float64; 0 for tracks not in the fit (input).
        """
        used = tracks["input"]
        expected = (*used.shape, self.feature_dim)
        if (features is None) != (self.feature_dim == 0) or (features is not None and tuple(features.shape) != expected):
            raise ValueError(f"track features {None if features is None else tuple(features.shape)}, this scorer takes "
                             f"{expected if self.feature_dim else None}")
        with torch.autocast(used.device.type, enabled=False):
            x = self._track_inputs(tracks, z_reference).float().masked_fill(~used.unsqueeze(-1), 0.0)
            if self.kind == "small":
                x = self.body(x)
            else:
                x = self.embed(x)
                if features is not None:
                    x = x + self.embed_features(features.float().masked_fill(~used.unsqueeze(-1), 0.0))
                # (an event without tracks attends to its empty slots: attention over nothing is NaN)
                x = self.body(x, src_key_padding_mask=~used & used.any(dim=1, keepdim=True))
            logit, *raw = self.output(x).double().masked_fill(~used.unsqueeze(-1), 0.0).unbind(-1)
        limit = math.log(self.k_limit)
        return {"logit": logit, "log_k": limit * torch.tanh(raw[0] / limit) if raw else torch.zeros_like(logit)}
