"""
trackvertexhead.py: TrackVertexHead, vertices from tracks: a network groups the tracks, the vertex fit gives each group's position.

Kind: reconstruction, learned. Takes Tracks (trackformat.py) from any source and nothing else; gives each vertex's kind, its
tracks, position and error, and HybridVertexHead's outputs.

Shapes: B events, T tracks, V vertex slots, E the head's width.
"""
import copy

import torch
import torch.nn as nn
from trackinghead import FFNBlock, RefinementLayer

from .helix_tools import K_CM, MM_PER_CM, _expand
from .particletruth import KINDS
from .purevertexhead import _EMPTY
from .secondaryvertex import SecondaryVertices
from .tracks import STAND_IN_PERIGEE

_PV = KINDS.index("pv")
_N_INPUTS = 22          # _track_values' per track


def _in_cm(parameters, covariance):
    """Tracks' parameters (B, T, 6) and covariance (B, T, 6, 6) (mm) as perigee (B, T, 5) and covariance (B, T, 5, 5) in cm."""
    scale = parameters.new_tensor([1 / MM_PER_CM, 1 / MM_PER_CM, 1.0, 1.0, 1.0])
    return parameters[..., :5] * scale, covariance[..., :5, :5] * scale[:, None] * scale


def _curvature_covariance(perigee, covariance, bz):
    """The covariance (..., 5, 5) of perigees (..., 5) (cm, q/p), with the signed curvature (1/cm) in bz (T) for q/p."""
    theta, qop = perigee[..., 3], perigee[..., 4]
    sin, one = torch.sin(theta), torch.ones_like(theta)
    derivatives = torch.diag_embed(torch.stack([one, one, one, one, K_CM * bz / sin], -1))
    derivatives[..., 4, 3] = -K_CM * bz * qop * torch.cos(theta) / sin ** 2
    return derivatives @ covariance @ derivatives.mT


def usable_tracks(tracks, decay=True):
    """
    Which tracks (B, T) have P(real) > 0, a finite line and finite errors > 0, also in curvature: their decay line, or
    their PV line.
    """
    given = decay and tracks.decay_parameters is not None
    parameters, covariance = (tracks.decay_parameters, tracks.decay_covariance) if given else (tracks.parameters, tracks.covariance)
    # along the beam line the curvature's variance can round to below 0
    curvature = _curvature_covariance(*_in_cm(parameters, covariance), tracks.bz)
    return ((tracks.p_real > 0) & torch.isfinite(parameters[..., :5]).all(-1) & torch.isfinite(covariance[..., :5, :5]).all((-2, -1))
            & (covariance.diagonal(dim1=-2, dim2=-1)[..., :5] > 0).all(-1)
            & torch.isfinite(curvature).all((-2, -1)) & (curvature[..., 4, 4] > 0))


def _fit_tracks(tracks, decay, error_scale):
    """VertexFit's tracks: the decay lines or the PV lines, errors x error_scale; stand-ins with weight 0 where not usable."""
    given = decay and tracks.decay_parameters is not None
    perigee, covariance = _in_cm(*((tracks.decay_parameters, tracks.decay_covariance) if given
                                   else (tracks.parameters, tracks.covariance)))
    used = usable_tracks(tracks, decay)
    return {"perigee": torch.where(used.unsqueeze(-1), perigee, perigee.new_tensor(STAND_IN_PERIGEE)),
            "covariance": torch.where(used[..., None, None], covariance * error_scale ** 2, torch.eye(5).to(covariance)),
            "bz": torch.full_like(tracks.p_real, tracks.bz), "input": used, "weight": used.to(perigee.dtype),
            "beam": perigee.new_tensor(tracks.beam)}


class TrackVertexHead(nn.Module):
    """
    Vertex slots refined against an event's tracks; each slot gives a vertex's kind, its tracks and a rough position, from
    which the vertex fit finds the position and its error. The network and the decays use the tracks' decay lines, primary
    vertices their PV lines. The network sees the curvature, not the field, and works relative to the beam line; with state_dim also the
    particle head's state of each track.

    Args:
        vertex_fit: VertexFit.
        embed_dim, num_heads, ffn_dim, num_layers, dropout: width E, attention heads, feed-forward width, refinement layers, dropout.
        n_slots: V, the most vertices of an event.
        state_dim: width of Tracks.state, given to the network with each track's line (0: not used).
        position_scale: cm, multiplies the raw x, y, z of the rough position.
        input_scale: d0 (cm), z0 (cm) and curvature (1/cm) enter the network as asinh(value / this).
        error_scale: the five errors (cm, cm, rad, rad, 1/cm) enter as log(error / this).
        attn_mask_eps: added to the membership before the log of the attention bias.
        min_membership: a track with a smaller membership (membership x P(real)) is not the vertex's; the others count in the
            fit with their membership.
        pv_error_scale: multiplies the PV lines' errors in the fit, as HybridVertexHead's track_error_scale.
        pv_prior_sigma: cm, the fit's prior of a primary vertex in x, y (about the beam line) and z (about the rough position).
        decay_prior_sigma: cm, the prior of the other vertices about the rough position, on each axis.
        decay_cut_off: annealing_cut_off of the other vertices' fit, and of the first fit of a primary vertex, which
            gives the second, with vertex_fit's own, its start (large: no track is cut).
    """

    def __init__(self, vertex_fit, embed_dim=128, n_slots=40, num_heads=4, ffn_dim=256, num_layers=3, dropout=0.0, state_dim=0,
                 position_scale=(1.0, 1.0, 10.0), input_scale=(1.0, 10.0, 0.004), error_scale=(0.1, 0.1, 0.01, 0.01, 0.0002),
                 attn_mask_eps=1e-6, min_membership=0.5, pv_error_scale=2.5, pv_prior_sigma=(1.0, 1.0, 100.0),
                 decay_prior_sigma=100.0, decay_cut_off=1e6):
        super().__init__()
        self.vertex_fit, self.open_fit = vertex_fit, copy.copy(vertex_fit)
        self.open_fit.annealing_cut_off = decay_cut_off
        self.secondary = SecondaryVertices(self.open_fit)       # for its outputs only
        self.n_slots, self.num_heads, self.attn_mask_eps, self.min_membership = n_slots, num_heads, attn_mask_eps, min_membership
        self.input_scale, self.error_scale, self.pv_error_scale = input_scale, error_scale, pv_error_scale
        self.pv_prior_sigma, self.decay_prior_sigma = pv_prior_sigma, decay_prior_sigma
        self.state_norm = nn.LayerNorm(state_dim) if state_dim else None
        self.track_mlp = nn.Sequential(nn.Linear(_N_INPUTS + state_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim),
                                       FFNBlock(embed_dim, ffn_dim), nn.LayerNorm(embed_dim))
        self.slot_embed, self.slot_pos_embed = nn.Embedding(n_slots, embed_dim), nn.Embedding(n_slots, embed_dim)
        self.layers = nn.ModuleList(RefinementLayer(embed_dim, num_heads, ffn_dim, dropout=dropout) for _ in range(num_layers))
        self.kind_mlp, self.member_mlp, self.start_mlp = (nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim, n_out))
            for n_out in (len(KINDS), embed_dim, 3))
        # a setting, not a weight: not in checkpoints
        self.register_buffer("position_scale", torch.tensor(position_scale, dtype=torch.float32), persistent=False)

    def _track_values(self, tracks):
        """The network's input (B, T, _N_INPUTS), from each track's decay line (of a stand-in where not usable)."""
        fitted = _fit_tracks(tracks, True, 1.0)
        d0, z0, phi, theta, qop = fitted["perigee"].unbind(-1)
        covariance = _curvature_covariance(fitted["perigee"], fitted["covariance"], tracks.bz)
        sigma = covariance.diagonal(dim1=-2, dim2=-1).sqrt()
        row, column = torch.tril_indices(5, 5, -1, device=sigma.device)
        length = [torch.asinh(v / s) for v, s in zip((d0, z0, K_CM * tracks.bz * qop / torch.sin(theta)),
                                                     self.input_scale, strict=True)]
        return torch.cat([torch.stack([*length, torch.cos(phi), torch.sin(phi), theta, tracks.p_real], -1),
                          (sigma / sigma.new_tensor(self.error_scale)).log(),
                          covariance[..., row, column] / (sigma[..., row] * sigma[..., column])], -1)

    def _predict(self, slots, track_features, weight, beam):
        """kind, members and start of slots (V, B, E); weight (B, T): P(real), 0 where not usable."""
        slots = slots.transpose(0, 1)
        similarity = torch.einsum("bte,bve->bvt", track_features, self.member_mlp(slots))
        return {"kind": self.kind_mlp(slots), "members": torch.sigmoid(similarity) * weight.unsqueeze(1),
                "start": self.start_mlp(slots) * self.position_scale + beam}

    def forward(self, tracks):
        """
        Returns a dict: kind (B, V, 5) logits in the order of KINDS; members (B, V, T) the probability that the track is real and
        the vertex's; start (B, V, 3) cm, the rough position; aux_list, before each refinement layer, the same three.
        """
        used, like = usable_tracks(tracks), self.position_scale
        values = self._track_values(tracks).to(like.dtype)
        if self.state_norm is not None:
            if tracks.state is None:
                raise ValueError(f"the {tracks.source}'s tracks have no state")
            values = torch.cat([values, self.state_norm(tracks.state.to(like.dtype))], -1)
        features = self.track_mlp(values)
        weight, beam = (tracks.p_real * used).to(like.dtype), like.new_tensor([*tracks.beam, 0.0])
        seen = used | ~used.any(-1, keepdim=True)               # an event without tracks: its stand-ins, so attention stays finite
        slots, position = (e.weight.unsqueeze(1).expand(-1, len(used), -1) for e in (self.slot_embed, self.slot_pos_embed))
        out, aux = self._predict(slots, features, weight, beam), []
        for layer in self.layers:
            aux.append(out)
            slots = layer(slots, features.transpose(0, 1), position, seen, attn_mask=torch.log(
                out["members"].detach() + self.attn_mask_eps).repeat_interleave(self.num_heads, dim=0))
            out = self._predict(slots, features, weight, beam)
        return {**out, "aux_list": aux}

    @torch.no_grad()
    def fitted_vertices(self, out, tracks):
        """
        The vertex fit of each slot's tracks, from its rough position; not for training. Primary vertices (P(pv) above the
        decay, pair and other kinds' together): PV lines, prior on the beam line; the others: decay lines, a wide prior.

        Returns position (B, V, 3) cm, covariance (B, V, 3, 3) (NaN where not fitted), fitted (B, V) (at least one track),
        is_pv (B, V), state: the fits' (VertexFit), links 1 for the slot's tracks.
        """
        kind = out["kind"].double().softmax(-1)
        is_pv, start = kind[..., _PV] > kind[..., _PV + 1:].sum(-1), out["start"].double()
        members = out["members"].double()
        states = []
        for pv in (True, False):
            given = _fit_tracks(tracks, not pv, self.pv_error_scale if pv else 1.0)
            links = ((members >= self.min_membership) & given["input"].unsqueeze(1)).double()
            seed = torch.cat([given["beam"].expand_as(start[..., :2]), start[..., 2:]], -1) if pv else start
            state = self.open_fit.new_vertices(seed, links, given, guarded=True, score=members, prior_variance=[
                s ** 2 for s in (self.pv_prior_sigma if pv else [self.decay_prior_sigma] * 3)])
            which = links.any(-1) & (is_pv == pv)
            for fit in (self.open_fit, self.vertex_fit) if pv else (self.open_fit,):
                fit.fit(state, which, given, shared=False)
            states.append(state)
        state = {key: torch.where(_expand(is_pv, value), value, states[1][key]) for key, value in states[0].items()}
        fitted = state["links"].any(-1) & torch.isfinite(state["position"]).all(-1) & torch.isfinite(state["covariance"]).all((-2, -1))
        return {"position": state["position"].masked_fill(~fitted.unsqueeze(-1), torch.nan),
                "covariance": state["covariance"].masked_fill(~fitted[..., None, None], torch.nan),
                "fitted": fitted, "is_pv": is_pv, "state": state}

    @torch.no_grad()
    def vertex_outputs(self, out, fits, tracks, max_vertices=10, max_sv_per_event=40, pv_threshold=0.2, sv_threshold=0.5):
        """
        HybridVertexHead.forward's dict (same keys, shapes and dtypes) from forward's and fitted_vertices' (those not filled:
        NaN, False, 0), and sv_kind (B, K) index into KINDS (0: no vertex) and sv_single (B, K).

        The PV: of the primary vertices with P(pv) >= pv_threshold (below 0.5: two slots may share a vertex) the one with the largest
        summed membership. The others are SVs
        where P(decay) + P(pair) + P(other) >= sv_threshold, the most probable first: sv_is_valid with two tracks or more, sv_single
        with one (its position and the other sv keys are filled, its error is long along the track). sv_momentum is in GeV only if
        tracks.bz is the real field.

        Args: max_vertices: primary vertices kept; max_sv_per_event: K, SVs kept, singles included.
        """
        n_events, n_slots, n_tracks = out["members"].shape
        sizes = {"T": n_tracks, "V": max_vertices, "K": max_sv_per_event}
        result = {key: torch.full((n_events, *(sizes.get(n, n) for n in shape)), fill, dtype=dtype, device=out["members"].device)
                  for key, (shape, dtype, fill) in _EMPTY.items()}
        kind, state, fitted = out["kind"].double().softmax(-1), fits["state"], fits["fitted"]
        p_sv = kind[..., _PV + 1:].sum(-1)
        weight = self.vertex_fit.track_weights(state) * state["links"]

        def best(quality, ok, n):
            """The n slots (B, n) of highest quality, and which are ok; fewer slots than n: the last ones not ok."""
            order = quality.masked_fill(~ok, -1.0).argsort(dim=1, descending=True, stable=True)[:, :n]
            order = torch.cat([order, order.new_zeros(n_events, n - order.shape[1])], 1)
            return order, ok.gather(1, order) & (torch.arange(n, device=order.device) < n_slots)
        take = lambda value, order: value.gather(1, _expand(order, value).expand(-1, -1, *value.shape[2:]))  # noqa: E731

        used = usable_tracks(tracks, decay=False)
        perigee, covariance = _in_cm(tracks.parameters, tracks.covariance)
        result["track_parameters"] = torch.cat([perigee, torch.zeros_like(perigee[..., :1])], -1).masked_fill(~used.unsqueeze(-1), torch.nan)
        d0, z0, phi, theta = perigee[..., :4].unbind(-1)
        for key, value in {"track_position": (tracks.beam[0] - d0 * phi.sin(), tracks.beam[1] + d0 * phi.cos(), z0),
                           "track_direction": (theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()),
                           "track_sigma": self.pv_error_scale * covariance.diagonal(dim1=-2, dim2=-1)[..., :2].sqrt()}.items():
            value = value if torch.is_tensor(value) else torch.stack(value, -1)
            result[key] = value.masked_fill(~used.unsqueeze(-1), torch.nan)
        result["track_weight"], result["track_quality_mask"], result["track_input_mask"] = tracks.p_real * used, used, used.clone()

        order, kept = best((out["members"] * state["links"]).sum(-1).double(), fits["is_pv"] & fitted & (kind[..., _PV] >= pv_threshold),
                           max_vertices)
        pv_weight = take(weight, order) * kept.unsqueeze(-1)
        valid, pv = kept[:, 0], take(fits["position"], order).masked_fill(~kept.unsqueeze(-1), torch.nan)
        first = lambda value: take(value, order)[:, 0].masked_fill(~_expand(valid, value[:, 0]), torch.nan)  # noqa: E731
        most, index = pv_weight.max(1)
        result.update(
            primary_vertices=pv, primary_vertex_valid=kept, primary_vertex_n_tracks=(pv_weight >= 0.5).sum(-1),
            track_primary_vertex=torch.where(most >= 0.5, index, -1), vertex_estimate=pv[:, 0], fit_is_valid=valid,
            vertex_covariance=first(fits["covariance"]), chi_square=first(state["chi2"]), vertex_ndf=first(state["ndf"]),
            track_vertex_weight=pv_weight[:, 0], vertex_n_tracks=(pv_weight[:, 0] >= 0.5).sum(-1), vertex_fallback_step=valid.long() - 1)

        order, ok = best(p_sv, ~fits["is_pv"] & fitted & (p_sv >= sv_threshold), max_sv_per_event)
        state = {key: take(value, order) for key, value in state.items()}
        svs = self.secondary.outputs(state, ok, pv[:, 0], result["vertex_covariance"])
        several = state["links"].sum(-1) >= 2
        return {**result, **svs, "sv_track_mask": (state["links"] > 0) & ok.unsqueeze(-1), "sv_n_tracks": (state["links"].sum(-1) * ok).long(),
                "sv_is_valid": ok & several, "sv_single": ok & ~several,
                "sv_kind": ((take(kind, order)[..., _PV + 1:].argmax(-1) + _PV + 1) * ok)}
