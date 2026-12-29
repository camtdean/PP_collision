"""
primaryvertex.py: PrimaryVertices, HybridVertexHead's primary vertices: ACTS's adaptive multi-vertex finder (AMVF) with
the settings of its shipped example (AdaptiveMultiVertexFinderAlgorithm, Gaussian track-density seeder): seed,
preselect tracks, fit all connected vertices together, keep or delete the new vertex, repeat on the tracks left.
"""
import math

import torch
import torch.nn as nn

from .helix_tools import _soft_below, _transport
from .vertexfit import _events


def _density_seed(d0, z0, covariance, weight, d0_significance, z0_significance):
    """
    z of the highest track density on the beam line (ACTS's Gaussian track density with the d0-z0 correlation:
    each track a Gaussian in (d0, z0 - z) at d0 = 0, within its z0_significance window; searched from each track's
    z0 with two Gaussian-shaped Newton steps, the first maximum in track order kept). NaN without one.

    d0, z0, weight: (B, T); covariance: (B, T, 2, 2) of (d0, z0); weight 0 = not used.
    """
    c_dd, c_zz, c_dz = covariance[..., 0, 0], covariance[..., 1, 1], covariance[..., 0, 1]
    det = c_dd * c_zz - c_dz * c_dz
    use = (weight > 0) & (c_dd > 0) & (d0 * d0 / c_dd <= d0_significance ** 2) & (c_zz > 0) & (det > 0)
    det = torch.where(use, det, 1.0)
    c0 = -(d0 * d0 * c_zz + z0 * z0 * c_dd + 2 * d0 * z0 * c_dz) / (2 * det)
    c1 = (d0 * c_dz + z0 * c_dd) / det
    c2 = -c_dd / (2 * det)
    disc = c1 * c1 - 4 * c2 * (c0 + 2 * z0_significance ** 2)
    use = use & (disc >= 0)
    root = disc.clamp(min=0).sqrt()
    upper, lower = (-c1 - root) / (2 * c2), (-c1 + root) / (2 * c2)
    c0 = c0 - torch.log(2 * math.pi * det.sqrt()) + torch.log(weight.clamp(min=1e-300))
    c0, c1, c2 = (torch.where(use, v, 0.0).unsqueeze(1) for v in (c0, c1, c2))
    lower, upper = (torch.where(use, v, 0.0).unsqueeze(1) for v in (lower, upper))

    def density(z):
        """Density and its first two derivatives at candidates z (B, C)."""
        z = z.unsqueeze(-1)
        inside = (z > lower) & (z < upper)
        delta = torch.where(inside, torch.exp(c0 + z * (c1 + z * c2)), 0.0)
        slope = c1 + 2 * z * c2
        return delta.sum(-1), (delta * slope).sum(-1), (2 * c2 * delta + slope * delta * slope).sum(-1)

    z, alive = z0.nan_to_num(), use.clone()
    values, candidates = [], []
    for step in range(3):
        y, dy, ddy = density(z)
        alive = alive & (ddy < 0) & (y > 0)
        values.append(torch.where(alive, y, -torch.inf))
        candidates.append(z)
        if step < 2:
            z = z + torch.where(alive, y * dy / torch.where(alive, dy * dy - y * ddy, 1.0), 0.0)
    values, candidates = torch.stack(values, -1).flatten(1), torch.stack(candidates, -1).flatten(1)  # track order
    best = values.argmax(dim=-1, keepdim=True)
    return torch.where(torch.isfinite(values.gather(1, best)), candidates.gather(1, best), torch.nan).squeeze(1)


class PrimaryVertices(nn.Module):
    """
    HybridVertexHead's primary-vertex search, on the vertex fit vertex_fit (VertexFit). Defaults: ACTS's
    AdaptiveMultiVertexFinderAlgorithm; cm.

    Args:
        seed_d0_significance, seed_z0_significance: the Gaussian track-density seeder.
        tracks_max_z_interval (cm), tracks_max_significance: a vertex's tracks: |z0 - z_seed| and the impact
            parameter significance at the seed (soft).
        maximum_vertex_contamination, max_merge_vertex_significance: keeping a vertex (>= 2 of its tracks still
            unused with compatibility below VertexFit's max_vertex_chi2; contamination; z separation).
        max_vertices: vertices kept per event at most (ACTS: no limit).
        pv_fallback, fallback_preselection: events where the finder keeps no vertex (ACTS: none) are searched again
            with the tracks' preselection relaxed, step by step, to each (tracks_max_z_interval cm,
            tracks_max_significance) of fallback_preselection (keeping a vertex as ACTS does). Off with hard_cuts.
        average_fallback: an event with input tracks and still no vertex gets the average of its tracks (beam_average),
            also with a single one (average_vertices); off (ACTS): it has no vertex.
        plain_fit: the PV is one fit from the density seed, always kept (plain_first); off (ACTS): the finder's first
            vertex.
        plain_fit_min_distance: cm in z; the finder's vertices farther than this from that PV follow it, the others go.
        beam_spot: each vertex's prior is the beam spot, centred on the beam line at z = beam_spot_z (cm), with widths
            beam_spot_sigma_xy and beam_spot_sigma_z (cm); off (ACTS): the density seed, with VertexFit's initial_variance.
    """
    def __init__(
        self,
        vertex_fit,
        seed_d0_significance: float = 3.5,
        seed_z0_significance: float = 12.0,
        tracks_max_z_interval: float = 0.1,
        tracks_max_significance: float = 5.0,
        maximum_vertex_contamination: float = 0.5,
        max_merge_vertex_significance: float = 3.0,
        max_vertices: int = 10,
        pv_fallback: bool = True,
        fallback_preselection: tuple = ((0.3, 7.0), (1.0, 10.0)),
        average_fallback: bool = False,
        plain_fit: bool = False,
        plain_fit_min_distance: float = 1.0,
        beam_spot: bool = False,
        beam_spot_sigma_xy: float = 0.01,
        beam_spot_z: float = 0.0,
        beam_spot_sigma_z: float = 10.0,
    ):
        super().__init__()
        if max_vertices < 1:
            raise ValueError("max_vertices must be at least 1")
        if beam_spot_sigma_xy <= 0 or beam_spot_sigma_z <= 0:
            raise ValueError("beam_spot_sigma_xy and beam_spot_sigma_z must be > 0")
        if plain_fit_min_distance < 0:
            raise ValueError("plain_fit_min_distance must be >= 0")
        self.vertex_fit = vertex_fit
        self.seed_d0_significance = seed_d0_significance
        self.seed_z0_significance = seed_z0_significance
        self.tracks_max_z_interval = tracks_max_z_interval
        self.tracks_max_significance = tracks_max_significance
        self.maximum_vertex_contamination = maximum_vertex_contamination
        self.max_merge_vertex_significance = max_merge_vertex_significance
        self.max_vertices = max_vertices
        self.pv_fallback = pv_fallback
        self.average_fallback = average_fallback
        self.plain_fit = plain_fit
        self.plain_fit_min_distance = plain_fit_min_distance
        self.beam_spot = beam_spot
        self.beam_spot_sigma_xy = beam_spot_sigma_xy
        self.beam_spot_z = beam_spot_z
        self.beam_spot_sigma_z = beam_spot_sigma_z
        self.fallback_preselection = tuple(tuple(float(v) for v in step) for step in fallback_preselection)

    def seed_z(self, tracks, weight):
        """The density seed's z (B,) of the tracks with weight (B, T) (NaN without one)."""
        return _density_seed(tracks["perigee"][..., 0], tracks["perigee"][..., 1], tracks["covariance"][..., :2, :2], weight,
                             self.seed_d0_significance, self.seed_z0_significance)

    def _seed_and_prior(self, tracks, z):
        """The seed (B, 3) on the beam line at z (B,), and the vertex prior's centre (B, 3) and variance (3,) (None: the
        fit's): the beam spot, or the seed."""
        seed = torch.cat([tracks["beam"].expand(len(z), 2), z.nan_to_num().unsqueeze(-1)], -1)
        if not self.beam_spot:
            return seed, seed, None
        return (seed, torch.cat([seed[:, :2], torch.full_like(seed[:, 2:], self.beam_spot_z)], -1),
                [self.beam_spot_sigma_xy ** 2] * 2 + [self.beam_spot_sigma_z ** 2])

    def single_vertex(self, tracks):
        """
        The training fit: one vertex per event from the density seed, with the finder's memberships but without its
        search: the vertex state (B, 1) and which events have a seed (B,). tracks as forward's.
        """
        pv_score = tracks.get("pv_score", torch.ones_like(tracks["weight"]))
        with torch.no_grad():
            z = self.seed_z(tracks, tracks["weight"] * pv_score)
        seed, prior, prior_variance = self._seed_and_prior(tracks, z)
        links = self._links(seed, tracks, (self.tracks_max_z_interval, self.tracks_max_significance))[0]
        return self.vertex_fit.fit_once(seed.unsqueeze(1), links.unsqueeze(1), tracks, prior=prior.unsqueeze(1),
                                        prior_variance=prior_variance, score=pv_score.unsqueeze(1)
                                        ), torch.isfinite(z)

    def forward(self, tracks):
        """
        The primary vertices of each event's tracks: the vertex states (B, K = max_vertices) and kept (B, K), the kept
        ones first, in the order found (the PV: slot 0), and step (B,): the fallback step that found them (0: as
        ACTS, -1: no vertex).

        tracks may hold pv_score (B, T), each track's score (0..1) for coming from a primary vertex: a factor on its
        membership of the vertices and on its weight in their fit and in the density seed. An event it leaves without
        a vertex is searched again without it, first with the same preselection (step 1; the fallback_preselection
        from step 2).
        """
        preselection = (self.tracks_max_z_interval, self.tracks_max_significance)
        state, kept = self._amvf(tracks, preselection)
        step = torch.where(kept.any(dim=1), 0, -1)
        searches = self.fallback_preselection if self.pv_fallback and not self.vertex_fit.hard_cuts else ()
        if "pv_score" in tracks:
            tracks, searches = {k: v for k, v in tracks.items() if k != "pv_score"}, (preselection, *searches)
        for k, preselection in enumerate(searches):
            # events without a vertex (only those): searched again
            missing = (step < 0).nonzero().squeeze(1)
            if not len(missing):
                break
            again, again_kept = self._amvf(_events(tracks, missing), preselection)
            use = again_kept.any(dim=1)
            found = (missing[use],)
            state = {key: value.index_put(found, again[key][use]) for key, value in state.items()}
            kept = kept.index_put(found, again_kept[use])
            step = step.index_put(found, step.new_tensor(k + 1))
        return state, kept, step

    def plain_first(self, tracks, state, kept, step):
        """
        forward's result with single_vertex's fit as the PV (step 0), and after it the finder's vertices farther than
        plain_fit_min_distance from it, max_vertices in all. Events without that fit (no seed, no track at it) keep the
        finder's.
        """
        plain, seeded = self.single_vertex(tracks)
        fitted = seeded & (plain["links"][:, 0] > 0.5).any(dim=1) & torch.isfinite(plain["position"][:, 0]).all(dim=1)
        fitted = fitted & torch.isfinite(plain["covariance"][:, 0]).all(dim=(-2, -1))
        plain = {**plain, "weight": plain["weight"].masked_fill(~fitted[:, None, None], 0.0)}
        near = (state["position"][..., 2] - plain["position"][..., 2]).abs() <= self.plain_fit_min_distance
        kept = torch.cat([fitted.unsqueeze(1), kept & ~(near & fitted.unsqueeze(1))], dim=1)
        order = (~kept).to(torch.int8).argsort(dim=1, stable=True)[:, :self.max_vertices]
        rows = torch.arange(len(order), device=order.device).unsqueeze(1)
        state = {key: torch.cat([plain[key], value], dim=1)[rows, order] for key, value in state.items()}
        return state, kept[rows, order], step.masked_fill(fitted, 0)

    @staticmethod
    def beam_average(tracks):
        """The mean z0 (B,) (cm) of the input tracks, weighted by weight x pv_score / z0 error^2, and its variance, larger
        by their chi2 / (tracks - 1) where they disagree by more than their errors. NaN without tracks."""
        z0, variance = tracks["perigee"][..., 1], tracks["covariance"][..., 1, 1]
        # (never 0: scores alone do not leave an event without an average)
        weight = tracks["weight"] * tracks["input"] * tracks.get("pv_score", torch.ones_like(z0)).clamp(min=1e-12)
        share = weight / variance
        share = share / share.sum(-1, keepdim=True)
        z = (share * z0).sum(-1)
        chi2 = (weight / weight.amax(-1, keepdim=True) * (z0 - z.unsqueeze(-1)) ** 2 / variance).sum(-1)
        return z, (share ** 2 * variance).sum(-1) * (chi2 / (tracks["input"].sum(-1) - 1).clamp(min=1)).clamp(min=1)

    def average_vertices(self, tracks, state, kept, step):
        """
        forward's result with beam_average, on the beam line, as the PV of the events that have tracks and no vertex, and
        which events those are (B,). Its covariance: VertexFit's initial_variance in x and y (not measured) and the
        average's in z; its tracks: all input ones; step: one more than the last search's.
        """
        rows = ((step < 0) & tracks["input"].any(dim=1)).nonzero().squeeze(1)
        averaged = torch.zeros_like(step, dtype=torch.bool).index_fill(0, rows, True)
        if not len(rows):
            return state, kept, step, averaged
        tracks = _events(tracks, rows)
        z, variance = self.beam_average(tracks)
        used = tracks["input"].to(z.dtype).unsqueeze(1)
        position = torch.cat([tracks["beam"].expand(len(rows), 2), z.unsqueeze(-1)], -1).unsqueeze(1)
        new = self.vertex_fit.new_vertices(position, used, tracks, score=(
            tracks["pv_score"].unsqueeze(1) if "pv_score" in tracks else None))
        new["weight"] = used
        new["covariance"][..., 2, 2] = variance.unsqueeze(1)
        new["compatibility"] = self.vertex_fit.compatibility(new, new["position"])
        new["chi2"], new["ndf"] = (used * new["compatibility"]).sum(-1), 2 * used.sum(-1) - 3
        slot = (rows, torch.zeros_like(rows))
        return ({key: value.index_put(slot, new[key][:, 0]) for key, value in state.items()},
                kept.index_put(slot, kept.new_tensor(True)),
                step.masked_fill(averaged, len(self.fallback_preselection) + 2), averaged)

    def _links(self, seed, tracks, preselection):
        """Each track's membership (B, T) of a vertex seeded at seed (B, 3): |z0 - z_seed| and the impact significance
        at the seed below preselection (z interval cm, significance) (soft), x its pv_score; and the tracks transported
        to the seed (_transport's)."""
        q, cov, pca = _transport(tracks["perigee"], tracks["covariance"], tracks["bz"], tracks["beam"],
                                 seed.nan_to_num().unsqueeze(1))
        significance = (q[..., 0] ** 2 / cov[..., 0, 0] + q[..., 1] ** 2 / cov[..., 1, 1]).clamp(min=1e-30).sqrt()
        dz = (tracks["perigee"][..., 1] - seed[:, 2:]).abs()
        return (_soft_below(dz, preselection[0], self.vertex_fit.width("cm"))
                * _soft_below(significance, preselection[1], self.vertex_fit.width("sigma"))
                * tracks["input"].to(dz.dtype) * tracks.get("pv_score", 1.0)), q, cov, pca

    def _amvf(self, tracks, preselection):
        """ACTS's AMVF over each event's input tracks (weight 0: not used) with the tracks' preselection (z interval
        cm, significance): the vertex states (B, K) and kept (B, K), the kept ones first, in the order found."""
        vertex_fit, track_weight, perigee = self.vertex_fit, tracks["weight"], tracks["perigee"]
        n_events, n_tracks = track_weight.shape
        K = self.max_vertices
        state = vertex_fit.empty_vertices(n_events, K, n_tracks, track_weight.dtype, track_weight.device)
        kept = torch.zeros(n_events, K, dtype=torch.bool, device=track_weight.device)
        pool = tracks["input"].clone()
        alive = pool.sum(-1) >= 2
        events = torch.arange(n_events, device=track_weight.device)
        score = tracks.get("pv_score", torch.ones_like(track_weight))
        for _ in range(n_tracks):                   # each pass takes >= 1 track from the pool of alive events
            # only the events still searched (their indices: rows) are computed
            rows = (alive & ~kept.all(dim=1)).nonzero().squeeze(1)
            z = self.seed_z(_events(tracks, rows), (track_weight * score * pool)[rows])
            seeded = torch.isfinite(z)
            rows, z = rows[seeded], z[seeded]
            if not len(rows):
                break
            searched = _events(tracks, rows)
            seed, prior, prior_variance = self._seed_and_prior(searched, z)
            links, *transport = self._links(seed, searched, preselection)
            # no track: move the seed to the nearest unused track's z0 and try again
            empty = (~(links > 0.5).any(dim=1)).nonzero().squeeze(1)
            if len(empty):
                z0 = perigee[rows[empty], :, 1]
                nearest = torch.where(pool[rows[empty]], (z0 - seed[empty, 2:]).abs(), torch.inf).argmin(dim=1, keepdim=True)
                seed = seed.index_put((empty,), torch.cat([seed[empty, :2], z0.gather(1, nearest)], -1))
                links, *transport = (old.index_put((empty,), new) for old, new in zip(
                    (links, *transport), self._links(seed[empty], _events(searched, empty), preselection), strict=True))
            found = (links > 0.5).any(dim=1)
            rows = rows[found]
            alive = torch.zeros_like(alive).index_fill(0, rows, True)
            if not len(rows):
                break
            slot = (~kept).to(torch.int8).argmax(dim=1)
            new = torch.zeros_like(kept)
            new[rows, slot[rows]] = True
            # the new vertex's state (its prior: the beam spot, or the density seed, also where the seed moved)
            fresh = vertex_fit.new_vertices(seed[found].unsqueeze(1), links[found].unsqueeze(1), _events(tracks, rows),
                                            prior[found].unsqueeze(1), transport=[v[found].unsqueeze(1) for v in transport],
                                            prior_variance=prior_variance, score=score[rows].unsqueeze(1))
            for key, value in fresh.items():
                state[key] = state[key].index_put((rows, slot[rows]), value[:, 0])
            # the vertices to fit: the new one and every kept vertex connected to it through shared tracks
            linked = state["links"] > 0.5
            together = new.clone()
            for _ in range(K):
                shares = ((linked & together.unsqueeze(-1)).any(dim=1, keepdim=True) & linked).any(dim=-1)
                together = together | (shares & kept)
            vertex_fit.fit(state, together, tracks)
            # the new vertex: >= 2 of its tracks still unused and compatible; those leave the pool (if none, the
            # least compatible of its unused tracks, or the unused track nearest the fitted vertex in z)
            new_links, compatibility = linked[events, slot], state["compatibility"][events, slot]
            compatible = new_links & pool & (compatibility < vertex_fit.max_vertex_chi2)
            good = alive & (compatible.sum(-1) >= 2)
            remove = compatible & alive.unsqueeze(-1)
            none = alive & ~compatible.any(dim=-1)
            unused = new_links & pool & (compatibility > 0)
            z_new = state["position"][events, slot, 2:]
            nearest = torch.where(pool, (perigee[..., 1] - z_new).abs(), torch.inf).argmin(dim=-1)
            drop = torch.where(unused.any(dim=-1), torch.where(unused, compatibility, -torch.inf).argmax(dim=-1), nearest)
            remove = remove | (torch.nn.functional.one_hot(drop, n_tracks).bool() & none.unsqueeze(-1))
            pool = pool & ~remove
            # kept: good, contamination <= maximum_vertex_contamination, not within max_merge_vertex_significance
            # sigma in z of another vertex
            w = state["weight"][events, slot] * new_links
            contamination = (w * (1 - w)).sum(-1) / (w * w).sum(-1).clamp(min=1e-300)
            merged = (kept & ((state["position"][..., 2] - z_new).abs() < self.max_merge_vertex_significance * (
                state["covariance"][..., 2, 2] + state["covariance"][events, slot, 2, 2].unsqueeze(1)).sqrt())
                      ).any(dim=1)
            keep = good & (contamination <= self.maximum_vertex_contamination) & ~merged
            kept = kept | (new & keep.unsqueeze(-1))
            rejected = new & ~keep.unsqueeze(-1)
            if rejected.any():
                # the vertex goes; the others it was fitted with are refitted without it
                state["links"] = state["links"].masked_fill(rejected.unsqueeze(-1), 0.0)
                state["weight"] = state["weight"].masked_fill(rejected.unsqueeze(-1), 0.0)
                state["compatibility"] = state["compatibility"].masked_fill(rejected.unsqueeze(-1), torch.inf)
                state["seed"] = state["seed"].masked_fill(rejected.unsqueeze(-1), torch.nan)
                vertex_fit.fit(state, together & ~rejected & rejected.any(dim=1, keepdim=True), tracks)
            alive = alive & (pool.sum(-1) >= 2)
        return state, kept
