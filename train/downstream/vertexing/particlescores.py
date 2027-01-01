"""
particlescores.py: how well tracks find the true particles, and how good their z0 is; and how well any vertex head's SVs find
the true decays.

Kind: the score of the particle head's downstream test, for any track finder, and of the reconstruction's SVs, for any vertex
head. Takes their output and the truth (particletruth.event_truth); gives a record of plain arrays and its summary.

Shapes: B events, N hits, P track slots, T true particles; sv_record: K SVs, T tracks.
"""
import numpy as np
import torch

from .hitfit import assign_hits
from .particletruth import KINDS
from .scores import event_record, match_svs, pull_spread, summary

HIT_RANGES = ((3, 9), (10, 19), (20, None))         # particle_summary's ranges of the particles' hits, ends included
PT_EDGES = (0.15, 0.25, 0.5)                        # GeV, between decay_summary's ranges of a decay's lowest pT


def own_particle(out, truth, mask, threshold=0.5):
    """
    Each slot's true particle (P,), by the double-majority rule: it has more than half of the slot's hits, and the slot more than
    half of its hits. -1: none, or not a real slot (P(real) <= threshold). Each hit goes to the real slot with the largest
    mask_probs x P(real), as in the track finder's evaluation (loss.assign_points_to_masks, option 2).

    Args: out: one event's class_probs (P, 2) and mask_probs (N, P); truth: event_truth's; mask: (N,) bool, the real hits.
    """
    real = out["class_probs"][:, 1] > threshold
    slot, assigned = assign_hits(out["mask_probs"] * out["class_probs"][:, 1] * real, mask)
    slot_hits = (slot == torch.arange(len(real), device=slot.device)[:, None]) & assigned
    if not len(truth["hits"]):
        return torch.full_like(slot_hits[:, 0], -1, dtype=torch.long)
    shared = slot_hits.double() @ truth["hits"].double().mT
    own = (2 * shared > slot_hits.sum(-1, keepdim=True)) & (2 * shared > truth["n_hits"])
    return torch.where(own.any(-1), own.int().argmax(-1), -1)


@torch.no_grad()
def particle_record(out, truths, mask, threshold=0.5, first_event=0):
    """
    The record of a batch of B events (dict of arrays); batches: concatenate each key's.

    Args:
        out: a track finder's class_probs (B, P, 2), mask_probs (B, N, P), and ParticleHead's line and whiten or neither.
        truths: event_truth's of each event; mask: (B, N) bool, the real hits.
        threshold: P(real) above which a slot is a track; first_event: the number of the batch's first event.

    Returns, per true particle: event, n_hits, from_pv (from a primary vertex), found (some slot's own_particle), z0_residual and
    z0_sigma, that slot's error and stated error (cm; NaN: not found, or no line); per event: n_slots (tracks), n_fake (tracks
    that are no true particle's, a particle with too few hits to be in truths included).
    """
    record = {key: [] for key in ("event", "n_hits", "from_pv", "found", "z0_residual", "z0_sigma", "n_slots", "n_fake")}
    for b, truth in enumerate(truths):
        own = own_particle({key: out[key][b] for key in ("class_probs", "mask_probs")}, truth, mask[b], threshold)
        slot = (own >= 0).nonzero().squeeze(1)
        found = torch.zeros_like(truth["n_hits"], dtype=torch.bool)
        found[own[slot]] = True
        residual, sigma = torch.full((2, len(found)), torch.nan, dtype=torch.float64, device=found.device)
        if "line" in out:
            residual[own[slot]] = out["line"][b, slot, 1].double() - truth["line"][own[slot], 1].double()
            sigma[own[slot]] = torch.linalg.inv(out["whiten"][b, slot].double())[:, 1].norm(dim=-1)
        n_slots = (out["class_probs"][b, :, 1] > threshold).sum()
        for key, value in {
                "event": torch.full_like(truth["n_hits"], first_event + b), "n_hits": truth["n_hits"],
                "from_pv": truth["vertex_kind"][truth["particle_vertex"]] == KINDS.index("pv"), "found": found,
                "z0_residual": residual, "z0_sigma": sigma, "n_slots": n_slots[None], "n_fake": n_slots[None] - len(slot)}.items():
            record[key].append(value.detach().cpu().numpy())
    return {key: np.concatenate(values) for key, values in record.items()}


def particle_summary(record):
    """The record's scores as text lines."""
    n_hits, found, n_slots = record["n_hits"], record["found"], record["n_slots"].sum()
    share = lambda values: f"{100 * values.mean():.1f}%" if len(values) else "-"  # noqa: E731
    ranges = [f"{low}-{high} hits" if high else f"{low}+ hits" for low, high in HIT_RANGES]
    in_range = [(n_hits >= low) & (n_hits <= (high or np.inf)) for low, high in HIT_RANGES]
    has_line = record["from_pv"] & np.isfinite(record["z0_residual"])
    purity = 1 - record["n_fake"].sum() / n_slots if n_slots else np.nan
    residual, sigma = record["z0_residual"][has_line], record["z0_sigma"][has_line]
    at = [f"{v:.3f} cm" for v in np.percentile(np.abs(residual), [50, 90])] if len(residual) else ["-"] * 2
    spread, error = pull_spread(residual, sigma)
    return [
        f"events {len(record['n_slots'])}, particles {len(found)}",
        "particles found: " + ", ".join(f"{name} {share(found[at])}" for name, at in zip(ranges, in_range, strict=True))
        + f", all {share(found)}",
        f"tracks: purity {100 * purity:.1f}%, fakes per event {record['n_fake'].mean():.2f}",
        f"PV particles' |z0 error| of those found: median {at[0]}, 90% {at[1]}",
        f"PV particles' z0 pull spread: {spread:.3g} +- {error:.2g}"]


def track_particle(hits, truths, mask):
    """
    Each track's true particle (B, T): the one with more than half of the track's hits; of several tracks of one particle only
    the one with most of its hits. -1: none. The same rule for every source of tracks.

    Args: hits (B, N, T) probability that the hit is the track's (each hit goes to its most probable track); truths: event_truth's
    of each event; mask (B, N) bool, the real hits.
    """
    track, assigned = assign_hits(hits, mask)
    own = torch.full((len(hits), hits.shape[-1]), -1, device=hits.device)
    for b, truth in enumerate(truths):
        if not len(truth["hits"]):
            continue
        n = truth["hits"].shape[1]
        on = (track[b] == torch.arange(hits.shape[-1], device=hits.device)[:, None]) & assigned[b]
        shared = on[:, :n].double() @ truth["hits"].double().mT                              # (T, particles)
        shared = shared * (2 * shared > on.sum(-1, keepdim=True))
        most, best = shared.max(0)                                                           # each particle's track
        own[b, best[most > 0]] = most.nonzero().squeeze(1)
    return own


def true_svs(truth, own):
    """An event's true SVs, the indices (S,) of its vertices away from the PV with two or more particles, and each track's (T,), an
    index into them (-1: none); own (T,) track_particle's, an array."""
    kind, size, vertex = (truth[key].detach().cpu().numpy() for key in ("vertex_kind", "vertex_size", "particle_vertex"))
    true = np.nonzero((kind != KINDS.index("pv")) & (size >= 2))[0]
    track_vertex = np.append(vertex, -2)[own]                                                # (own -1: the last)
    return true, np.where(track_vertex[:, None] == true, np.arange(len(true)), -1).max(-1, initial=-1)


def sv_record(sv_members, sv_valid, sv_position, own, truths):
    """
    The SVs of a batch of B events against the true vertices, away from the PV, of two or more particles. An SV with one track is
    neither real nor fake; one with more is real if it is the first to share two tracks with a true vertex of any kind
    (scores.match_svs), else a fake.

    Args: sv_members (B, K, T) bool each SV's tracks; sv_valid (B, K), those with one track included; sv_position (B, K, 3) cm;
    own (B, T) track_particle's; truths: event_truth's (line: charge / pT in 1/GeV).

    Returns, per event: n_decay (true decays, from the truth alone), n_decay_found, n_real, n_fake, n_single; per true decay:
    decay_event, lowest_pt (GeV, of its particles), found, distance (cm, of the SV from it; NaN: not found, or no position).
    """
    a = lambda t: t.detach().cpu().numpy()  # noqa: E731
    members, valid, position, own = a(sv_members), a(sv_valid), a(sv_position), a(own)
    record = {key: [] for key in ("n_decay", "n_decay_found", "n_real", "n_fake", "n_single", "decay_event", "lowest_pt", "found", "distance")}
    for b, truth in enumerate(truths):
        vertex, kind, pt = a(truth["particle_vertex"]), a(truth["vertex_kind"]), 1 / np.abs(a(truth["line"])[:, 4])
        true, track_sv = true_svs(truth, own[b])
        n_members = members[b].sum(-1)
        real, match = (v[0] for v in match_svs(valid[b][None], members[b][None], track_sv[None], len(true)))
        distance, found = np.full(len(true), np.nan), np.zeros(len(true), bool)
        found[match[real]] = True
        distance[match[real]] = np.linalg.norm(position[b][real] - a(truth["vertex_position"])[true[match[real]]], axis=-1)
        decay = kind[true] == KINDS.index("decay")
        for key, value in {
                "n_decay": [decay.sum()], "n_decay_found": [found[decay].sum()], "n_real": [real.sum()],
                "n_fake": [(valid[b] & (n_members >= 2) & ~real).sum()], "n_single": [(valid[b] & (n_members == 1)).sum()],
                "decay_event": np.full(decay.sum(), b), "lowest_pt": np.array([pt[vertex == v].min() for v in true[decay]], float),
                "found": found[decay], "distance": distance[decay]}.items():
            record[key].append(np.asarray(value))
    return {key: np.concatenate(values) for key, values in record.items()}


def decay_summary(record, goal_pt=0.25, window=1.0):
    """
    The true decays of an sv_record by the lowest pT of their particles: {"goal": those from goal_pt (GeV) on, "slower": the rest,
    "all", "by_pt": {range: ...}}, each {"decays", "found", "within": found and within window (cm) of the true position}.
    """
    pt, found, within = record["lowest_pt"], record["found"], record["distance"] < window
    count = lambda at: {"decays": int(at.sum()), "found": int((at & found).sum()), "within": int((at & within).sum())}  # noqa: E731
    edges = (0.0, *PT_EDGES, np.inf)
    return {"goal": count(pt >= goal_pt), "slower": count(pt < goal_pt), "all": count(np.ones_like(found)),
            "by_pt": {f"{low:g}-{high:g} GeV" if high < np.inf else f"{low:g}+ GeV": count((pt >= low) & (pt < high))
                      for low, high in zip(edges[:-1], edges[1:], strict=True)}}


def threshold_for_fakes(records_by_threshold, fakes_per_real):
    """Of {threshold: sv_record} the threshold that finds most decays with at most fakes_per_real fakes per real SV (the higher one
    of equals; inf: none)."""
    allowed = [(r["n_decay_found"].sum(), threshold) for threshold, r in records_by_threshold.items()
               if r["n_fake"].sum() <= fakes_per_real * r["n_real"].sum()]
    return float(max(allowed)[1]) if allowed else float("inf")


def _sv_valid(result):
    """The SVs of a vertex head's outputs (B, K), those of one track included."""
    return result["sv_is_valid"] | result["sv_single"] if "sv_single" in result else result["sv_is_valid"]


def sv_matches(result, own, truths):
    """PairVertexHead's SVs of a batch, one after another: sv_probability, whether real (sv_record's rule) and whether a real decay."""
    valid, members, score = (value.cpu().numpy() for value in (_sv_valid(result), result["sv_track_mask"], result["sv_probability"]))
    real, decay = np.zeros_like(valid), np.zeros_like(valid)
    for b, truth in enumerate(truths):
        true, track_sv = true_svs(truth, own[b].cpu().numpy())
        match = match_svs(valid[b][None], members[b][None], track_sv[None], len(true))
        real[b] = match[0][0]
        decay[b, real[b]] = truth["vertex_kind"].cpu().numpy()[true[match[1][0][real[b]]]] == KINDS.index("decay")
    return score[valid], real[valid], decay[valid]


def cut_for_fakes(score, real, decay, fakes_per_real):
    """The lowest score of the SVs (sv_matches) to keep so that they hold the most real decays with at most fakes_per_real fakes per
    real SV; of equals the highest; inf: none."""
    order = np.argsort(-score, kind="stable")
    n_real, n_decay = np.cumsum(real[order]), np.cumsum(decay[order])
    last = np.append(np.diff(score[order]) != 0, True)[:len(order)]                      # equal scores: all or none
    allowed = np.nonzero((np.arange(1, len(order) + 1) - n_real <= fakes_per_real * n_real) & last)[0]
    return float(score[order][allowed[np.argmax(n_decay[allowed])]]) if len(allowed) else float("inf")


def vertex_record(result, own, truths):
    """A vertex head's outputs (HybridVertexHead.forward's keys, TrackVertexHead's sv_single counted too) on a batch: scores.event_record
    and sv_record in one record, for concat_records and paired. own (B, T) track_particle's; truths: event_truth's."""
    svs = [true_svs(truth, mine) for truth, mine in zip(truths, own.cpu().numpy(), strict=True)]
    position = np.full((len(truths), max((len(true) for true, _ in svs), default=0), 3), np.nan)
    pv = np.full((len(truths), 1, 3), np.nan)
    for b, (truth, (true, _)) in enumerate(zip(truths, svs, strict=True)):
        position[b, :len(true)] = truth["vertex_position"].cpu().numpy()[true]
        if truth["has_pv"]:
            pv[b, 0] = truth["vertex_position"][0].cpu().numpy()
    truth = {"vertices": pv, "sv_position": position, "track_sv": np.stack([track_sv for _, track_sv in svs])}
    return {**event_record(result, {key: torch.from_numpy(value) for key, value in truth.items()}),
            **sv_record(result["sv_track_mask"], _sv_valid(result), result["sv_estimate"], own, truths)}


def vertex_summary(record, trained_on, scored_on, goal_pt=0.25, window=1.0):
    """The scores of a vertex_record as text lines; trained_on, scored_on: the tracks' sources."""
    n = {key: int(record[key].sum()) for key in ("n_real", "n_fake", "n_single")}
    decays = decay_summary(record, goal_pt, window)
    line = lambda name, c: (f"{name}: {c['decays']} decays, found {c['found']}, found and within {window:g} cm {c['within']}"  # noqa: E731
                            + (f" ({100 * c['within'] / c['decays']:.1f}%)" if c["decays"] else ""))
    return [f"trained on tracks of: {trained_on}; scored on tracks of: {scored_on}", *summary(record),
            line(f"decay goal, all particles from {goal_pt:g} GeV on", decays["goal"]),
            *(line(f"  lowest pT {name}", c) for name, c in decays["by_pt"].items()),
            f"SVs of two or more tracks: {n['n_real']} real, {n['n_fake']} fake"
            + (f" ({n['n_fake'] / n['n_real']:.2f} per real one)" if n["n_real"] else "") + f"; of one track: {n['n_single']}"]
