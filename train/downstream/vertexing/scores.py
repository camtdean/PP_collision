"""
scores.py: the numbers a vertex head is judged by, from its outputs and the truth: a record of plain arrays per event
(event_record), and scores, paired comparisons and pulls of records. NumPy only.
"""
import numpy as np

# a record's keys with one entry per real SV or per true decay (particlescores.sv_record), each group's first its events; the
# others: per event
_ENTRY_KEYS = (("sv_event", "sv_length_residual", "sv_length_sigma"), ("decay_event", "lowest_pt", "found", "distance"))


def match_svs(valid, members, track_sv, n_sv):
    """
    Reconstructed SVs (K) against the true ones (n_sv): real when they share >= 2 tracks, one per true SV (the first).

    Args: valid (B, K); members (B, K, T) each one's tracks; track_sv (B, T) each track's true SV (-1: none).
    Returns: real (B, K), the others being fakes; match (B, K) the true SV of the real ones.
    """
    if not n_sv:
        return np.zeros_like(valid), np.zeros(valid.shape, int)
    shared = np.where(valid[..., None], (members[:, :, None] & (track_sv[:, None, None] == np.arange(n_sv)[:, None])).sum(-1), 0)
    match, real = shared.argmax(-1), shared.max(-1) >= 2
    return real & ~((match[:, :, None] == match[:, None]) & real[:, None]
                    & np.tri(valid.shape[1], k=-1, dtype=bool)).any(-1), match


def event_record(out, truth):
    """
    The record of a batch of B events (dict of arrays).

    Args:
        out: a vertex head's outputs (HybridVertexHead.forward's keys).
        truth: vertices (B, V, 3) cm the true primary vertices, the PV first (NaN: none); track_sv (B, T) each track's
            true SV (-1: none); sv_position (B, S, 3) cm.

    Returns, per event: true_z (cm), has_pv, reco_z and sigma_z (NaN: no PV found), n_input_tracks, from_average (the
    PV is its tracks' average), n_sv_true, n_sv_real (the true SVs found, match_svs), n_sv_fake (the other reconstructed
    SVs); per real SV: sv_event, sv_length_residual (reconstructed - true decay length, cm; NaN without a true PV),
    sv_length_sigma (its stated error).
    """
    a = lambda t: t.detach().cpu().numpy()  # noqa: E731
    vertices, sv_position = a(truth["vertices"]).astype(float), a(truth["sv_position"]).astype(float)
    n_events, found = len(vertices), a(out["fit_is_valid"])
    pv = vertices[:, 0] if vertices.shape[1] else np.full((n_events, 3), np.nan)
    record = {
        "true_z": pv[:, 2], "has_pv": np.isfinite(pv).all(-1),
        "reco_z": np.where(found, a(out["vertex_estimate"])[:, 2], np.nan),
        "sigma_z": np.where(found, np.sqrt(a(out["vertex_covariance"])[:, 2, 2]), np.nan),
        "n_input_tracks": a(out["track_input_mask"]).sum(-1), "n_sv_true": np.isfinite(sv_position).all(-1).sum(-1),
        "from_average": a(out["vertex_from_average"])}
    valid = a(out["sv_is_valid"])
    real, match = match_svs(valid, a(out["sv_track_mask"]), a(truth["track_sv"]), sv_position.shape[1])
    record.update(n_sv_real=real.sum(-1), n_sv_fake=(valid & ~real).sum(-1))
    event, slot = real.nonzero()
    length = a(out["sv_displacement"])[event, slot]
    true_length = np.linalg.norm(sv_position[event, match[event, slot]] - pv[event], axis=-1) if len(event) else length
    return {**record, "sv_event": event, "sv_length_residual": length - true_length,
            "sv_length_sigma": length / a(out["sv_decay_length_significance"])[event, slot]}


def concat_records(records):
    """The records of successive batches as one (event_record's, sv_record's, or both in one)."""
    first = np.cumsum([0] + [len(r["true_z"] if "true_z" in r else r["n_decay"]) for r in records])
    joined = {key: np.concatenate([r[key] for r in records]) for key in records[0]}
    for event, *_ in _ENTRY_KEYS:
        if event in joined:
            joined[event] = np.concatenate([r[event] + n for r, n in zip(records, first, strict=False)])
    return joined


def _take(record, events):
    """The record of the events (indices; repeats allowed), their SVs and decays with them."""
    taken = {key: value[events] for key, value in record.items() if not any(key in keys for keys in _ENTRY_KEYS)}
    for event, *keys in _ENTRY_KEYS:
        if event in record:
            start = np.searchsorted(record[event], events)
            count = np.searchsorted(record[event], events, side="right") - start
            at = np.repeat(start - np.cumsum(count) + count, count) + np.arange(count.sum())
            taken.update({event: np.repeat(np.arange(len(events)), count), **{key: record[key][at] for key in keys}})
    return taken


def select(record, first=0, last=None):
    """The record of the events first to last (excluded; None: the end)."""
    return _take(record, np.arange(len(record["true_z"]))[first:last])


def score(record, window=0.25):
    """The share of the events with a true PV whose reconstructed z is within window (cm) of it (a missed PV is not),
    and its error (NaN without events)."""
    good = (np.abs(record["reco_z"] - record["true_z"]) < window)[record["has_pv"]]
    if not len(good):
        return np.nan, np.nan
    return good.mean(), np.sqrt(good.mean() * (1 - good.mean()) / len(good))


def _check_same_events(record_a, record_b):
    """ValueError unless both records hold the same events in the same order."""
    if not (np.array_equal(record_a["true_z"], record_b["true_z"], equal_nan=True)
            and np.array_equal(record_a["has_pv"], record_b["has_pv"])):
        raise ValueError("the two records do not hold the same events")


def paired_average(pairs, statistic, samples=1000, seed=0):
    """The mean over pairs (record_a, record_b) of statistic(record_b) - statistic(record_a), and its error from samples
    bootstrap draws of the events, the same ones in every pair. The pairs: the same events, each altered in another way;
    ValueError where the events within a pair, or the pairs' numbers of events, differ."""
    for a, b in pairs:
        _check_same_events(a, b)
    n = len(pairs[0][0]["true_z"])
    if any(len(a["true_z"]) != n for a, _ in pairs):
        raise ValueError("the pairs do not hold the same number of events")
    mean = lambda take: np.mean([statistic(take(b)) - statistic(take(a)) for a, b in pairs])  # noqa: E731
    rng, differences = np.random.default_rng(seed), []
    for _ in range(samples):
        events = rng.integers(n, size=n)
        differences.append(mean(lambda r: _take(r, events)))  # noqa: B023
    differences = np.array(differences)[np.isfinite(differences)]
    return mean(lambda r: r), differences.std() if len(differences) > 1 else np.nan


def paired(record_a, record_b, statistic, samples=1000, seed=0):
    """statistic(record_b) - statistic(record_a) and its error, from samples bootstrap draws of the events both records
    hold (in the same order: else ValueError)."""
    return paired_average([(record_a, record_b)], statistic, samples, seed)


def pull_spread(residual, sigma):
    """The outlier-resistant spread of residual / sigma (1.4826 x the median absolute deviation from the median; 1 for
    honest errors), and its error for Gaussian pulls (NaN with fewer than two)."""
    pull = residual / sigma
    pull = pull[np.isfinite(pull)]
    if len(pull) < 2:
        return np.nan, np.nan
    spread = 1.4826 * np.median(np.abs(pull - np.median(pull)))
    return spread, 1.166 * spread / np.sqrt(len(pull))


def summary(record, window=0.25):
    """The record's scores as text lines."""
    has_pv = record["has_pv"]
    dz = (record["reco_z"] - record["true_z"])[has_pv]
    missed, few = np.isnan(dz), record["n_input_tracks"][has_pv] < 2
    share = lambda mask: f"{100 * mask.mean():.1f}%" if len(mask) else "-"  # noqa: E731
    at = np.nanpercentile(np.abs(dz), [50, 68, 90]) if (~missed).any() else [np.nan] * 3
    real, fake, true = (record[key].sum() for key in ("n_sv_real", "n_sv_fake", "n_sv_true"))
    number = lambda pair, scale=1: f"{scale * pair[0]:.3g} +- {scale * pair[1]:.2g}"  # noqa: E731
    averaged, average = record.get("from_average", np.zeros_like(has_pv)), []
    if averaged.any():
        found = {**record, "reco_z": np.where(averaged, np.nan, record["reco_z"])}
        average = [f"PV only the tracks' average (no vertex found): {averaged[has_pv].sum()} events; without those within "
                   f"{window} cm: {number(score(found, window), 100)}%"]
    return [
        f"events {len(has_pv)}, with a true PV {has_pv.sum()}",
        f"PV within {window} cm in z: {number(score(record, window), 100)}%",
        f"PV found: {share(~missed)}; of the missed, with fewer than 2 input tracks: {share(few[missed])}",
        *average,
        f"PV |dz| of those found: median {at[0]:.4f}, 68% {at[1]:.4f}, 90% {at[2]:.4f} cm",
        f"PV z pull spread: {number(pull_spread(dz, record['sigma_z'][has_pv]))}",
        f"SVs: {real} real (of {true} true), {fake} fake",
        f"SV decay length pull spread: {number(pull_spread(record['sv_length_residual'], record['sv_length_sigma']))}"]


def checks(record_a, record_b, untrained=None, window=0.25, target=0.8, sv_loss=0.1, spread=(0.8, 1.2)):
    """
    The design's success checks of a head b against the baseline a, on the same events: lines of text, each with pass, fail
    or can't tell (within its error of the limit, or nothing to judge).

    Args: untrained: the untrained hybrid's record, which the SVs are held against (None: can't tell); window (cm):
    score's; target: the least S; sv_loss: the largest share of the real SVs lost; spread: the pull spreads allowed (the
    SVs' fails only when more than twice its error outside).
    """
    def verdict(value, error, low=-np.inf, high=np.inf, fails_at=1):
        outside = max(low - value, value - high)
        if not np.isfinite([value, error]).all() or -error < outside < fails_at * error:
            return "can't tell"
        return "pass" if outside <= 0 else "fail"
    statistic = lambda r: score(r, window)[0]  # noqa: E731
    s, s_error = score(record_b, window)
    difference, error = paired(record_a, record_b, statistic)
    svs = (f"real SVs at most {100 * sv_loss:.0f}% fewer than the untrained hybrid's (needs its record: --untrained)", "can't tell")
    if untrained is not None:       # n - (1 - sv_loss) n_untrained >= 0, with its paired error
        _check_same_events(untrained, record_b)
        n_untrained, margin = untrained["n_sv_real"].sum(), record_b["n_sv_real"] - (1 - sv_loss) * untrained["n_sv_real"]
        svs = (f"real SVs {record_b['n_sv_real'].sum()} of the untrained hybrid's {n_untrained}, at most {100 * sv_loss:.0f}% "
               "lost", verdict(margin.sum(), margin.std() * np.sqrt(len(margin)), low=0.0) if n_untrained else "can't tell")
    pv = record_b["has_pv"]
    pulls = [("PV z", (record_b["reco_z"] - record_b["true_z"])[pv], record_b["sigma_z"][pv], 1),
             ("SV decay length", record_b["sv_length_residual"], record_b["sv_length_sigma"], 2)]
    lines = [(f"PV within {window} cm in z, {100 * s:.2f} +- {100 * s_error:.2f}%, at least {100 * target:.0f}%",
              verdict(s, s_error, low=target)),
             (f"better than the baseline by {100 * difference:+.2f}%, more than twice the error {100 * error:.2f}%",
              "can't tell" if not np.isfinite([difference, error]).all() else "pass" if difference > 2 * error else "fail"),
             svs]
    for name, residual, sigma, fails_at in pulls:
        value, value_error = pull_spread(residual, sigma)
        lines.append((f"{name} pull spread {value:.2f} +- {value_error:.2f}, {spread[0]} to {spread[1]}",
                      verdict(value, value_error, *spread, fails_at)))
    return lines
