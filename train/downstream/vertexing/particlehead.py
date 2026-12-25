"""
particlehead.py: ParticleHead, the track finder's second version: each track also gets its line and the line's errors.

Kind: a downstream test (what the frozen backbone knows about particles) whose output also feeds the reconstruction.
Takes the backbone's features of the hits; gives the particles, their hits, lines and errors.

Shapes: B events, N hits, P track slots, L backbone feature layers, D feature width, E the head's width.
"""
import torch
import torch.nn as nn
from trackinghead import MambaAttentionHead


def triangular(raw, scale):
    """
    Whitening matrices W (..., n, n), lower triangular with a positive diagonal, from raw (..., n (n + 1) / 2): W x
    residual has independent components of error 1, the covariance is inv(W) inv(W)^T. raw 0: errors scale (n,), no correlation.
    """
    n = len(scale)
    row, column = torch.tril_indices(n, n, device=raw.device)
    matrix = raw.new_zeros(*raw.shape[:-1], n, n)
    diagonal = row == column
    # (exp of the diagonal alone: above raw 88 it overflows, and the gradient of all would be NaN)
    matrix[..., row, column] = torch.where(diagonal, raw.masked_fill(~diagonal, 0.0).exp(), raw)
    return matrix / scale


class ParticleHead(MambaAttentionHead):
    """
    The track finder (MambaAttentionHead: slots refined against the hits, each a track and its hits) with each slot's line,
    true_line's (d0 cm, z0 cm, phi, theta, charge / pT 1/GeV), and its error matrix. With a track finder's weights its tracks
    are the track finder's.

    Args:
        input_dim, num_feature_layers: D and L of the backbone features.
        use_points: also give the hits' coordinates (their embedding x a learned strength that starts at 0, added to the features).
        line_scale: multiplies the raw d0, z0 and charge / pT outputs, and the size of the five errors at raw output 0.
        num_prototypes: P, the most tracks of an event.
        embed_dim, num_heads, ffn_dim, num_self_attn_layers, dropout: width E, attention heads, feed-forward width, refinement
            layers and dropout, as the track finder's.
    """

    def __init__(self, input_dim, num_feature_layers, use_points=False, line_scale=(1.0, 10.0, 1.0, 1.0, 1.0),
                 num_prototypes=150, embed_dim=256, num_heads=4, ffn_dim=512, num_self_attn_layers=2, dropout=0.0):
        super().__init__(input_dim, embed_dim=embed_dim, num_layers=0, num_embedder_layers=0, num_feature_layers=num_feature_layers,
                         num_output_dim=embed_dim, num_prototypes=num_prototypes, num_heads=num_heads, ffn_dim=ffn_dim,
                         num_self_attn_layers=num_self_attn_layers, dropout=dropout)
        self.line_mlp, self.whiten_mlp = (nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim, n_out))
            for n_out in (6, 15))
        self.point_strength = nn.Parameter(torch.zeros(())) if use_points else None
        # a setting, not a weight: not in checkpoints
        self.register_buffer("line_scale", torch.tensor(line_scale), persistent=False)

    def load_track_finder(self, checkpoint, layer_weights=None):
        """
        Start from a track finder's checkpoint (path; its model_state_dict). Returns the names of the weights it does not have.

        layer_weights: the weights a layer-combined feature cache was made with (its meta's; for num_feature_layers 1): they must
        be the track finder's own, else ValueError.
        """
        state = {k.replace("module.", ""): v for k, v in torch.load(
            checkpoint, map_location="cpu", weights_only=False)["model_state_dict"].items()}
        own = torch.softmax(state["weighted_avg_weights"].float(), 0)
        if len(own) != len(self.weighted_avg_weights):
            given = torch.tensor([] if layer_weights is None else layer_weights)
            if given.shape != own.shape or not torch.allclose(given, own, atol=1e-4):
                raise ValueError(f"the features combine the backbone's layers with {given.tolist()}, not with this track finder's "
                                 f"weights {own.tolist()}")
            state["weighted_avg_weights"] = self.weighted_avg_weights.data
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"not a track finder this head extends: it also has {unexpected}")
        return missing

    def make_predictions(self, slots, point_features):
        """The track finder's class_probs and mask_probs of slots (P, B, E), and the slots' lines and errors: a dict."""
        class_probs, mask_probs = super().make_predictions(slots, point_features)
        raw = self.line_mlp(slots.transpose(0, 1))
        d0, z0, curvature = (raw[..., :3] * self.line_scale[[0, 1, 4]]).unbind(-1)
        return {"class_probs": class_probs, "mask_probs": mask_probs,
                "line": torch.stack([d0, z0, torch.atan2(raw[..., 4], raw[..., 3]), torch.pi * torch.sigmoid(raw[..., 5]),
                                     curvature], -1),
                "whiten": triangular(self.whiten_mlp(slots.transpose(0, 1)), self.line_scale)}

    def forward(self, x, feature=None, padding_mask=None, pretrain=True):
        """
        Args:
            x: (B, N, 4) normalized points (energy, eta, phi, r); feature: (L, B, N, D); padding_mask: (B, N) bool, the real hits.
            pretrain: from the backbone's features. False: from the points alone (feature unused), to compare with.

        Returns a dict: class_probs (B, P, 2) P(empty), P(real); mask_probs (B, N, P) probability that the hit is the slot's;
        line (B, P, 5); whiten (B, P, 5, 5) the line's errors (triangular); state (B, P, E) the slots; aux_list, before each
        refinement layer, the same without state.
        """
        if pretrain:
            hits = torch.einsum("lbnd,l->bnd", feature, torch.softmax(self.weighted_avg_weights, dim=0).to(feature.dtype))
        if not pretrain or self.point_strength is not None:
            points = self.embedder(x.masked_fill(~padding_mask.unsqueeze(-1), 0.0))[0]
            hits = hits + self.point_strength * points if pretrain else self.embedder_norm(points)
        hits = self.output_layer(self.norm(self.input_proj(hits)))
        slots, position = (e.weight.unsqueeze(1).expand(-1, len(x), -1) for e in (self.prototype_embed, self.pos_emb_embed))
        out, aux = self.make_predictions(slots, hits), []
        for layer in self.refinement_layers:
            aux.append(out)
            slots = layer(slots, hits.transpose(0, 1), position, padding_mask,
                          attn_mask=self.cal_attn_mask(out["mask_probs"], padding_mask))
            out = self.make_predictions(slots, hits)
        return {**out, "state": slots.transpose(0, 1), "aux_list": aux}
