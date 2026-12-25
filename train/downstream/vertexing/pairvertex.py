"""
pairvertex.py: PairVertexHead, vertices away from the beam line from pairs of tracks: the vertex fit gives each pair's own vertex,
a small network tells from how well it fits, and from the backbone's track states, what the pair is.

Kind: reconstruction, learned. Takes Tracks (trackformat.py) with their states and the PV (any vertex head's); gives
HybridVertexHead's outputs of the secondary vertices.

Shapes: B events, T tracks, P pairs of all events, K secondary vertices, E the track state's width.
"""
import copy

import torch
import torch.nn as nn

from .helix_tools import K_CM, _helix_centre
from .particletruth import KINDS
from .secondaryvertex import SecondaryVertices
from .trackvertexhead import _fit_tracks, usable_tracks

PAIR_KINDS = ("none", *KINDS[KINDS.index("pv") + 1:])
# a pair's values; chi2: of the fit to a point; radius: of the track's circle; no field needed
VALUES = ("log chi2 gain", "chi2 gain", "log chi2 own vertex", "log chi2 at the PV", "log smaller track chi2 at the PV",
          "log larger track chi2 at the PV", "log flight length", "log flight length x-y", "log flight length / error", "cos pointing",
          "cos pointing x-y", "log smaller radius", "log larger radius", "cos opening angle", "log flight length error",
          "P(real) positive", "P(real) negative", "usable tracks")


def _log(value):
    return value.clamp(min=1e-3, max=1e6).log()


def _cos(a, b):
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp(min=1e-12)


class _PairNetwork(nn.Module):
    """Logits (P, len(PAIR_KINDS)) of a pair's scaled values (P, len(VALUES)) and its tracks' scaled states (P, 2, E)."""

    def __init__(self, state_dim, state_width, width):
        super().__init__()
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, state_width), nn.LayerNorm(state_width), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(len(VALUES) + 2 * state_width, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, len(PAIR_KINDS)))

    def forward(self, values, states):
        return self.mlp(torch.cat([values, self.state_mlp(states).flatten(1)], -1))


class PairVertexHead(nn.Module):
    """
    Every pair of usable tracks of opposite charge fitted to its own vertex (the tracks' decay lines) and scored as none, decay,
    pair or other; the best pairs are the secondary vertices, each track in one at most.

    Args:
        vertex_fit: VertexFit.
        state_dim: E.
        state_width, width, n_networks: the networks' layer on each track's state, their hidden layers, and how many are averaged.
        prior_sigma: cm, the fit's prior about its start, on each axis.
        cut_off: annealing_cut_off of the fit (large: neither track is cut).
        max_radius: cm from the beam line, the largest of a pair's vertex.
        min_pv_sigma: cm, the smallest error of the PV used on each axis.

    Buffers, in the checkpoint: the values' and states' mean and spread (set_scales); cuts (2,), the lowest probability of a vertex in
    the list by P(decay) and in the one by P(any kind but none).
    """

    def __init__(self, vertex_fit, state_dim=256, state_width=32, width=64, n_networks=3, prior_sigma=100.0, cut_off=1e6,
                 max_radius=80.0, min_pv_sigma=0.001):
        super().__init__()
        self.open_fit = copy.copy(vertex_fit)
        self.open_fit.annealing_cut_off = cut_off
        self.secondary = SecondaryVertices(self.open_fit)       # for its pair seeds and outputs only
        self.prior_sigma, self.max_radius, self.min_pv_sigma = prior_sigma, max_radius, min_pv_sigma
        self.networks = nn.ModuleList(_PairNetwork(state_dim, state_width, width) for _ in range(n_networks))
        for name, n in (("value", len(VALUES)), ("state", state_dim)):
            self.register_buffer(name + "_mean", torch.zeros(n))
            self.register_buffer(name + "_spread", torch.ones(n))
        self.register_buffer("cuts", torch.tensor([0.5, 0.5], dtype=torch.double))

    @torch.no_grad()
    def pairs(self, tracks, pv, pv_covariance, chunk=20_000):
        """
        The pairs of tracks with a vertex fit, from the PV pv (B, 3) cm (NaN: none, no pairs) and its covariance (B, 3, 3): event (P,),
        tracks (P, 2) (the positive one first), values (P, len(VALUES)) and position (P, 3) cm, covariance (P, 3, 3) of the
        fitted vertex. chunk: pairs fitted at once.
        """
        given, used = _fit_tracks(tracks, True, 1.0), usable_tracks(tracks) & torch.isfinite(pv).all(-1, keepdim=True)
        charge, pv = given["perigee"][..., 4], pv.to(given["perigee"].dtype)
        event, *index = ((used & (charge > 0)).unsqueeze(2) & (used & (charge < 0)).unsqueeze(1)).nonzero(as_tuple=True)
        index = torch.stack(index, -1)
        pv_covariance = pv_covariance.to(pv.dtype)
        pv_covariance = pv_covariance + torch.diag_embed((self.min_pv_sigma ** 2 - pv_covariance.diagonal(dim1=-2, dim2=-1)).clamp(min=0))
        n_used = used.sum(-1).to(pv.dtype)
        parts = [(event[:0], index[:0], self.value_mean.new_zeros(0, len(VALUES)), pv[:0], pv.new_zeros(0, 3, 3))]
        for at, two in zip(event.split(chunk), index.split(chunk), strict=True) if len(event) else ():
            pair = {key: value if key == "beam" else value[at.unsqueeze(-1), two] for key, value in given.items()}
            values, position, covariance, ok = self._fit_pairs(pair, pv[at], pv_covariance[at], tracks.bz)
            values = torch.cat([values, tracks.p_real[at.unsqueeze(-1), two], n_used[at].unsqueeze(-1)], -1).to(self.value_mean.dtype)
            parts.append((at[ok], two[ok], values[ok], position[ok], covariance[ok]))
        return dict(zip(("event", "tracks", "values", "position", "covariance"), (torch.cat(part) for part in zip(*parts, strict=True)),
                        strict=True))

    def _starts(self, pair, pv):
        """A pair's starts (P, 3, 3): the tracks' two crossings in x-y (the PV where there is none within max_radius) and the PV."""
        crossings = self.secondary._sv_seeds(pair, pair["input"], pv)[0]
        centre, radius = _helix_centre(pair["perigee"], pair["bz"], pair["beam"])
        apart, radius = (centre[:, 1] - centre[:, 0]).norm(dim=-1), radius.abs()
        meet = (apart <= radius.sum(-1)) & (apart >= (radius[:, 0] - radius[:, 1]).abs())
        near = torch.isfinite(crossings).all(-1) & ((crossings[..., :2] - pair["beam"]).norm(dim=-1) < self.max_radius)
        return torch.cat([torch.where((meet.unsqueeze(-1) & near).unsqueeze(-1), crossings, pv.unsqueeze(1)), pv.unsqueeze(1)], 1)

    def _fit_pairs(self, pair, pv, pv_covariance, bz):
        """VALUES but the last three, position, covariance and whether there is a fit, of pairs (the tracks dict of (P, 2)) in the field bz."""
        fit, starts, n = self.open_fit, self._starts(pair, pv), len(pv)
        both = torch.ones(n, starts.shape[1], 2, dtype=pv.dtype, device=pv.device)
        state = fit.new_vertices(starts, both, pair, guarded=True, prior_variance=[self.prior_sigma ** 2] * 3)
        fit.fit(state, both[..., 0] > 0, pair, shared=False)
        ok = (torch.isfinite(state["chi2"]) & torch.isfinite(state["covariance"]).all((-2, -1)) & (state["weight"] > 0.5).all(-1)
              & ((state["position"][..., :2] - pair["beam"]).norm(dim=-1) < self.max_radius))
        best = state["chi2"].masked_fill(~ok, torch.inf).argmin(1)
        take = lambda value: value[torch.arange(n, device=best.device), best]  # noqa: E731
        first = torch.tensor([True, False], device=pv.device)
        momenta = [take(self.secondary._vertex_momentum(state, one.expand(both.shape))) for one in (first, ~first)]
        chi2, position, covariance = take(state["chi2"]), take(state["position"]), take(state["covariance"])

        at_pv = fit.new_vertices(pv.unsqueeze(1), both[:, :1], pair, guarded=True)
        pv_info = torch.linalg.inv(pv_covariance).unsqueeze(1)
        pv_chi2, *track_chi2 = (fit._kalman(at_pv, both[:, :1] * one, pv_info)[2][:, 0] for one in (first | True, first, ~first))
        flight, total = position - pv, momenta[0] + momenta[1]
        length = flight.norm(dim=-1).clamp(min=1e-6)
        along = flight / length.unsqueeze(-1)
        error = (along.unsqueeze(-2) @ (covariance + pv_covariance) @ along.unsqueeze(-1)).squeeze(-1).squeeze(-1).sqrt()
        radius = [p[:, :2].norm(dim=-1) / (K_CM * abs(bz)) for p in momenta]
        gain = pv_chi2 - chi2
        values = torch.stack([
            _log(gain), gain.clamp(-5, 50), _log(chi2), _log(pv_chi2), _log(torch.minimum(*track_chi2)), _log(torch.maximum(*track_chi2)),
            _log(length), _log(flight[:, :2].norm(dim=-1)), _log(length / error), _cos(total, flight), _cos(total[:, :2], flight[:, :2]),
            _log(torch.minimum(*radius)), _log(torch.maximum(*radius)), _cos(*momenta), _log(error)], -1)
        return values.nan_to_num(0.0, 1e3, -1e3), position, covariance, take(ok)

    def set_scales(self, values, states):
        """The mean and spread of the training pairs' values (P, len(VALUES)) and of the training tracks' states (n, E)."""
        for name, some in (("value", values), ("state", states)):
            getattr(self, name + "_mean").copy_(some.mean(0))
            getattr(self, name + "_spread").copy_(some.std(0, correction=0).clamp(min=1e-3))

    def logits(self, values, states):
        """Each network's logits (n_networks, P, len(PAIR_KINDS)) of pairs' values and their tracks' states (P, 2, E)."""
        values = ((values - self.value_mean) / self.value_spread).clamp(-8, 8)
        states = (states.to(values.dtype) - self.state_mean) / self.state_spread
        return torch.stack([network(values, states) for network in self.networks])

    def forward(self, pairs, tracks):
        """The probabilities (P, len(PAIR_KINDS)) of pairs' output, the networks' mean."""
        if tracks.state is None:
            raise ValueError(f"the {tracks.source}'s tracks have no state")
        return self.logits(pairs["values"], tracks.state[pairs["event"].unsqueeze(-1), pairs["tracks"]]).double().softmax(-1).mean(0)

    def score(self, probabilities, decays):
        """What the pairs are ranked by (P,): P(decay) (decays), or the probability of any kind but none."""
        return probabilities[:, PAIR_KINDS.index("decay")] if decays else 1 - probabilities[:, 0]

    @torch.no_grad()
    def vertex_outputs(self, probabilities, pairs, tracks, pv, pv_covariance, decays=True, cut=None, max_sv_per_event=40):
        """
        HybridVertexHead's sv outputs (B, K = max_sv_per_event), with sv_kind (index into KINDS; 0: no vertex), sv_single (none) and
        sv_probability (the score): the pairs by falling score, each track in one vertex at most.

        Args: probabilities, pairs: forward's and pairs'; decays: ranked by P(decay), else by P(any kind but none); cut: the lowest score
        (None: the head's own of that list).
        """
        score = self.score(probabilities, decays)
        n_events, n_tracks = tracks.p_real.shape
        kept = (score >= (self.cuts[0 if decays else 1] if cut is None else cut)).nonzero().squeeze(1)
        kept = kept[score[kept].argsort(descending=True, stable=True)]
        taken, count, chosen, slots = set(), [0] * n_events, [], []
        for k, b, (i, j) in zip(kept.tolist(), pairs["event"][kept].tolist(), pairs["tracks"][kept].tolist(), strict=True):
            if (b, i) in taken or (b, j) in taken or count[b] == max_sv_per_event:
                continue
            taken |= {(b, i), (b, j)}
            chosen.append(k)
            slots.append(count[b])
            count[b] += 1
        chosen, slots = (torch.tensor(some, dtype=torch.long, device=score.device) for some in (chosen, slots))
        at = pairs["event"][chosen], slots
        given = _fit_tracks(tracks, True, 1.0)
        shape = n_events, max_sv_per_event
        ok = torch.zeros(shape, dtype=torch.bool, device=score.device).index_put(at, torch.ones_like(slots, dtype=torch.bool))
        start = torch.full((*shape, 3), torch.nan, dtype=torch.double, device=score.device).index_put(at, pairs["position"][chosen])
        links = torch.zeros(*shape, n_tracks, dtype=torch.double, device=score.device)
        links[at[0].unsqueeze(-1), slots.unsqueeze(-1), pairs["tracks"][chosen]] = 1.0
        # the pairs' own fit again, from its result
        state = self.open_fit.new_vertices(start, links, given, guarded=True, prior_variance=[self.prior_sigma ** 2] * 3)
        self.open_fit.fit(state, ok, given, shared=False)
        result = self.secondary.outputs(state, ok, pv, pv_covariance)
        kind = probabilities[chosen, 1:].argmax(-1) + KINDS.index(PAIR_KINDS[1])
        return {**result, "sv_track_mask": links > 0, "sv_n_tracks": 2 * ok.long(), "sv_single": torch.zeros_like(ok),
                "sv_kind": torch.zeros(shape, dtype=torch.long, device=score.device).index_put(at, kind),
                "sv_probability": torch.full(shape, torch.nan, dtype=torch.double, device=score.device).index_put(at, score[chosen])}
