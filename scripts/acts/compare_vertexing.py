#!/usr/bin/env python3
"""
compare_vertexing.py: the primary-vertex reconstructions on the per-point CSV of eval_vertex_reconstruction.py, side by
side against the truth PV:

    python scripts/acts/compare_vertexing.py --csv <per-point csv> --detector <detector yaml> \
        [--tracks finder|truth|both] [--max_events 0] [--out <dir>] [--range 1.0] [--sv_range 2.0]

- HybridVertexHead: HybridVertexHead with the detector file's settings on the track finder's tracks (pred_assignment) or truth
  tracks (seg_target), every track with class probability 1.
- ACTS AMVF: ACTS's own vertex finder as shipped (acts_vertexing.py: AMVF, Gaussian seeder; its first vertex) on the
  same tracks with the same errors (x track_error_scale); needs the detector file's ACTS image.
- HybridVertexHead, AMVF events: HybridVertexHead on the events where AMVF found a vertex.

Writes to --out (default: compare/ beside the CSV's folder), named after the CSV (<name>_per_point_data.csv),
<name>_reco_vertices.csv (one row per event and track set: the truth PV, the eval's own PV and each reconstruction's
PV, cm), <name>_residuals.png (PV residual reco - true in x, y, z and 3D, one row per track set; values beyond --range
go in the end bins) and <name>_secondary.png (SVs per event: the true ones, the findable true ones, HybridVertexHead's and
those of them matched to a true SV, the rest being fakes; the SV residual of all HybridVertexHead's SVs and of the matched
ones, within --sv_range), and prints the PV error table and an SV summary.

SV definitions (truth from the CSV; the same for both track sets, and as eval_vertex_reconstruction.py --save_events'):
- a track's truth origin: the production vertex (vtx_x/y/z) of the particle that owns most of its hits (seg_target);
- a true SV: a truth origin of no primary vertex, more than --origin_tolerance from the true PV, shared by >= 2 tracks of
  the set (so it counts only tracks the set has: with finder tracks, reconstructed ones; trackexport.track_truth);
- candidate track: HybridVertexHead's displaced_mask (its SV candidate cuts);
- findable: a true SV with >= 2 candidate tracks (the like-for-like truth for HybridVertexHead's SVs);
- matched: a HybridVertexHead SV whose tracks (weight >= 0.5) include >= 2 of a true SV's, one per true SV, which is
  then found (scores.match_svs);
- SV residual: matched SVs against their true SV's position; all SVs against their tracks' median truth origin (for
  an unmatched SV that is mostly the PV, so its residual says little).

With --records instead of --csv: plots of vertexing heads from their saved per-event records (.npz with has_pv, true_pv
and reco_pv in cm, NaN: none found; for the decay plot also lowest_pt, found and distance per decay):

    python scripts/acts/compare_vertexing.py --records "v2=<folder>/*/*/svs_fitted.npz" "v1.5=<...>" \
        [--reference "original=<...>"] [--beam_line original] --out <dir> [--name pp_test_9k]

- each NAME=PATTERN is one head; its files (parts of the events, seeds) are pooled, so its curves are the seeds' mean;
- every head must be scored on the same events; --reference heads are drawn as dashed gray lines;
- --beam_line heads return the beam line as x and y instead of measuring them: they are drawn in z only, with a note;
- a note gives each --records head's number of trainings (seeds: how often its files repeat the events);
- the +- of a share is its statistical error from the number of distinct true PVs or decays (seeds repeat them);
- writes <name>_pv_within.png (share of all true PVs reconstructed within a distance, a missed PV counting as a
  failure), <name>_pv_residuals.png and, if the records hold decays, <name>_decays.png (decays found within 1 cm by
  their lowest daughter pT, only for heads whose records hold them).
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "train", "downstream"))
import vertexing as vh  # noqa: E402
from vertexing.scores import match_svs  # noqa: E402
from vertexing.trackexport import track_truth  # noqa: E402

PARAMS = ("d0", "z0", "phi", "theta", "qop")
TRACK_COLUMNS = ["trackId", *PARAMS, *(f"var_{a}" for a in PARAMS),
                 *(f"cov_{a}{b}" for a in PARAMS for b in PARAMS if a != b)]   # CsvTrackParameterReader's columns
COLUMNS = ("batch_idx", "E_norm", "eta_norm", "phi_norm", "r_norm", "pred_assignment", "seg_target", "reco_vtx_x",
           "reco_vtx_y", "reco_vtx_z", "test_truth_vtx_x", "test_truth_vtx_y", "test_truth_vtx_z", "test_truth_pv_index",
           "vtx_x", "vtx_y", "vtx_z")
TRACK_KEYS = ("track_parameters", "track_covariance", "track_weight", "track_input_mask", "displaced_mask")
SV_TRACK_KEYS = ("sv_track_mask", "sv_track_weight")


def read_columns(path, max_events):
    """The CSV columns compare_vertexing uses (empty fields NaN) for the first max_events events (0: all), in ~64 MB
    blocks with numpy's parser."""
    with open(path) as f:
        header = f.readline().strip().split(",")
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            sys.exit(f"{path}: no column(s) {missing}; rerun the eval (eval_vertex_reconstruction.py)")
        use = [header.index(c) for c in COLUMNS]
        blocks, events = [], set()
        while True:
            lines = f.readlines(64 << 20)
            if not lines:
                break
            # numpy's parser has no empty fields: NaN for them (a field can be empty only between or after commas)
            text = "".join(lines).replace("\r\n", "\n").replace(",,", ",nan,").replace(",,", ",nan,").replace(",\n", ",nan\n")
            block = np.loadtxt(text.splitlines(), delimiter=",", usecols=use, ndmin=2)
            blocks.append(block)
            events.update(np.unique(block[:, 0]).tolist())
            if max_events and len(events) > max_events:
                break
    data = np.concatenate(blocks)
    first = np.unique(data[:, 0])[:max_events] if max_events else np.unique(data[:, 0])
    data = data[np.isin(data[:, 0], first)]
    return {c: data[:, k] for k, c in enumerate(COLUMNS)}


def load_events(col, tracks, origin_tolerance):
    """Per event with at least one track: its batch_idx, a function giving (class_probs, mask_probs, points,
    padding_mask) as HybridVertexHead takes them (built on demand), the true PV, the eval's PV (cm) and the truth
    of its track slots (trackexport.track_truth)."""
    label = np.where(np.isnan(col[tracks]), -999999, col[tracks]).astype(np.int64)
    truth_id = np.where(np.isnan(col["seg_target"]), 0, col["seg_target"]).astype(np.int64)
    hit_vertex = np.where(np.isnan(col["test_truth_pv_index"]), -1, col["test_truth_pv_index"]).astype(np.int64)
    origin = np.stack([col[f"vtx_{a}"] for a in "xyz"], axis=1)
    points = np.stack([col[k] for k in ("E_norm", "eta_norm", "phi_norm", "r_norm")], axis=1)
    true_vertex = np.stack([col[f"test_truth_vtx_{a}"] for a in "xyz"], axis=1)
    eval_vertex = np.stack([col[f"reco_vtx_{a}"] for a in "xyz"], axis=1)
    order = np.argsort(col["batch_idx"], kind="stable")
    _, starts = np.unique(col["batch_idx"][order], return_index=True)
    events = []
    for hits in np.split(order, starts[1:]):
        keep = (label[hits] != -999999) & (label[hits] != (-1 if tracks == "pred_assignment" else 0))
        if not keep.any():
            continue
        _, slot = np.unique(label[hits][keep], return_inverse=True)
        track = np.zeros(len(hits), dtype=np.int64)
        track[keep] = slot
        pv = true_vertex[hits[:1]]
        truth = track_truth(*map(torch.tensor, (track, keep, truth_id[hits], origin[hits], hit_vertex[hits],
                                                pv[np.isfinite(pv).all(axis=1)])), slot.max() + 1,
                            sv_min_distance=origin_tolerance)

        def inputs(hits=hits, keep=keep, slot=slot):
            mask = torch.zeros(1, len(hits), slot.max() + 1)
            mask[0, torch.tensor(np.flatnonzero(keep)), torch.tensor(slot)] = 0.9
            class_probs = torch.zeros(1, slot.max() + 1, 2)
            class_probs[..., 1] = 1.0       # every track counts fully, as for ACTS
            return (class_probs, mask, torch.tensor(points[hits], dtype=torch.float32)[None],
                    torch.ones(1, len(hits), dtype=torch.bool))
        events.append((int(col["batch_idx"][hits[0]]), inputs, true_vertex[hits[0]], eval_vertex[hits[0]], truth))
    return events


def run_chunk(head, inputs):
    """HybridVertexHead once over several events (padded to common hit and track counts, as the eval runs it), split
    back into one output per event with its own track count."""
    pad = torch.nn.functional.pad
    n_hits, n_tracks = max(i[1].shape[1] for i in inputs), max(i[0].shape[1] for i in inputs)
    out = head(torch.cat([pad(i[0], (0, 0, 0, n_tracks - i[0].shape[1])) for i in inputs]),
               torch.cat([pad(i[1], (0, n_tracks - i[1].shape[2], 0, n_hits - i[1].shape[1])) for i in inputs]),
               torch.cat([pad(i[2], (0, 0, 0, n_hits - i[2].shape[1])) for i in inputs]),
               torch.cat([pad(i[3], (0, n_hits - i[3].shape[1]), value=False) for i in inputs]))
    return [{k: (v[b:b + 1, :i[0].shape[1]] if k in TRACK_KEYS else v[b:b + 1, ..., :i[0].shape[1]]
                 if k in SV_TRACK_KEYS else v[b:b + 1]) for k, v in out.items()} for b, i in enumerate(inputs)]


def secondary_vertices(outs, events):
    """HybridVertexHead's SVs against the true ones: per event the number found, true, findable (>= 2 candidate tracks) and
    matched (E,); the residuals (N, 3) cm of all SVs (against their tracks' median truth origin) and of the matched
    ones (against their true SV); the findable true SVs found."""
    counts, residual, matched_residual, found_findable = [], [], [], 0
    for o, e in zip(outs, events, strict=True):
        valid, members, candidate = (o[key].numpy().astype(bool) for key in ("sv_is_valid", "sv_track_mask", "displaced_mask"))
        origin, track_sv, position = (e[4][key].numpy() for key in ("track_origin", "track_sv", "sv_position"))
        real, match = match_svs(valid, members, track_sv[None], len(position))
        findable = np.array([(candidate[0] & (track_sv == t)).sum() >= 2 for t in range(len(position))], dtype=bool)
        counts.append((valid.sum(), len(position), findable.sum(), real.sum()))
        for k in np.flatnonzero(valid[0]):
            estimate = o["sv_estimate"][0, k].double().numpy()
            tracks = origin[members[0, k]]
            tracks = tracks[np.isfinite(tracks).all(axis=1)]
            if len(tracks):
                residual.append(estimate - np.median(tracks, axis=0))
            if real[0, k]:
                matched_residual.append(estimate - position[match[0, k]])
                found_findable += int(findable[match[0, k]])
    return (*np.array(counts, dtype=int).reshape(-1, 4).T, np.array(residual).reshape(-1, 3),
            np.array(matched_residual).reshape(-1, 3), found_findable)


def acts_vertices(head, outs):
    """ACTS's own vertex finder (acts_vertexing.py) on each event's HybridVertexHead input tracks (track_input_mask), errors
    scaled by track_error_scale: the first vertex found per event (E, 3) cm (NaN without one) and the vertices per
    event."""
    with tempfile.TemporaryDirectory() as tmp:
        for e, o in enumerate(outs):
            params = o["track_parameters"][0].double().numpy().copy()
            params[:, :2] *= vh.MM_PER_CM                                         # d0, z0: cm -> mm
            cov = o["track_covariance"][0].double().numpy() * head.tracks.track_error_scale ** 2
            keep = o["track_input_mask"][0].numpy()
            with open(os.path.join(tmp, f"event{e:09d}-tracks.csv"), "w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")   # LF only: ACTS keeps a CR in the last column
                writer.writerow(TRACK_COLUMNS)
                for i, (p, c) in enumerate(zip(params[keep], cov[keep], strict=True)):
                    writer.writerow([i, *p[:5], *np.diag(c)[:5], *(c[a, b] for a in range(5) for b in range(5) if a != b)])
        command = head.tracks.acts.worker_command()
        if command[:2] == ["singularity", "exec"]:
            command = [*command[:2], "--bind", tmp, *command[2:]]
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "acts_vertexing.py")
        detector = head.tracks.detector
        field = ["--field_map", detector.field_map, "--field_map_kind", detector.field_map_kind] if detector.field_map else []
        subprocess.run([*command, script, tmp, "--bz_tesla", str(detector.Bz), *field], check=True)
        found = []
        for e in range(len(outs)):
            with open(os.path.join(tmp, f"event{e:09d}-vertices.csv"), newline="") as f:
                found.append([[float(r[k]) for k in "xyz"] for r in csv.DictReader(f)])
    first = np.array([v[0] if v else [np.nan] * 3 for v in found]).reshape(-1, 3) / vh.MM_PER_CM + [*detector.beam_position, 0.0]
    return first, np.array([len(v) for v in found])


def table_row(label, residual):
    """The PV table's row for residuals (E, 3) reco - true, cm (NaN: no vertex)."""
    residual = residual[np.isfinite(residual).all(axis=1)]
    if not len(residual):
        return f"{label} {0:6d}"
    err, bias = np.linalg.norm(residual, axis=1), np.median(residual, axis=0)
    sigma = np.std(residual, axis=0)
    return (f"{label} {len(err):6d} " + " ".join(f"{np.percentile(err, q):7.4f}" for q in (50, 68, 90))
            + f" {(err < 1.0).mean():6.1%} " + " ".join(f"{v:7.4f}" for v in (*bias, *sigma)))


STYLE = {"ACTS AMVF": dict(histtype="stepfilled", alpha=0.35, color="tab:gray"),
         "truth": dict(histtype="stepfilled", alpha=0.35, color="tab:gray"),
         "HybridVertexHead": dict(histtype="step", lw=1.6, color="tab:blue"),
         "HybridVertexHead, AMVF events": dict(histtype="step", lw=1.2, ls="--", color="tab:orange"),
         "HybridVertexHead, matched": dict(histtype="step", lw=1.6, color="tab:green")}
# the SV figure's legend labels (their styles)
SV_ALL, SV_MATCHED = "HybridVertexHead SVs, all (matched + fakes)", "HybridVertexHead SVs, matched to a true SV"
STYLE.update({SV_ALL: STYLE["HybridVertexHead"], SV_MATCHED: STYLE["HybridVertexHead, matched"]})


def residual_panels(row, tracks, runs, limit, what, unit):
    """Histograms of residuals (N, 3) reco - true in x, y, z and 3D on four axes, one histogram per run (values
    beyond limit, 3D 1.5 x limit, in the end bins)."""
    for k, (ax, name) in enumerate(zip(row, ("x", "y", "z", "3D"), strict=True)):
        edges = np.linspace(0 if k == 3 else -limit, 1.5 * limit if k == 3 else limit, 61)
        for label, residual in runs.items():
            residual = residual[np.isfinite(residual).all(axis=1)]
            value = np.linalg.norm(residual, axis=1) if k == 3 else residual[:, k]
            if not len(value):
                continue
            sigma = np.std(value) if k < 3 else np.median(value)
            ax.hist(np.clip(value, edges[0], edges[-1]), bins=edges, label=f"{label} ({len(value)}, "
                    f"{'sigma' if k < 3 else 'median'} {sigma:.3f})", **STYLE[label])
        ax.set_xlabel(f"{'|reco - true|' if k == 3 else f'reco - true, {name}'} (cm)")
        ax.set_ylabel(unit)
        ax.set_title(f"{tracks} tracks: {what} residual {name}")
        ax.legend(fontsize=7, loc="upper right")


def sv_counts(ax, tracks, n_found, n_true, n_findable, n_matched):
    """Histogram of SVs per event: the true ones, the findable true ones (>= 2 candidate tracks), HybridVertexHead's and
    those matched to a true SV; the last bin: 5 or more."""
    max_sv = 5
    edges = np.arange(-0.5, max_sv + 1.5, 1)
    ax.set_xlim(-0.5, max_sv + 0.5)
    ax.set_xticks(np.arange(max_sv + 1), [*map(str, range(max_sv)), f"{max_sv}+"])
    ax.hist(np.minimum(n_true, max_sv), bins=edges, label=f"true SVs ({n_true.sum()})", histtype="step", lw=1.2, color="black")
    ax.hist(np.minimum(n_findable, max_sv), bins=edges, label=f"true SVs, findable: >= 2 candidate tracks ({n_findable.sum()})",
            **STYLE["truth"])
    ax.hist(np.minimum(n_found, max_sv), bins=edges, label=f"{SV_ALL} ({n_found.sum()})", **STYLE[SV_ALL])
    ax.hist(np.minimum(n_matched, max_sv), bins=edges, label=f"{SV_MATCHED} ({n_matched.sum()})", **STYLE[SV_MATCHED])
    ax.set_xlabel("SVs per event")
    ax.set_ylabel("events")
    ax.set_yscale("log")
    ax.set_title(f"{tracks} tracks: SVs per event")
    ax.legend(fontsize=7, loc="upper right")


def figure(path, rows, columns, draw):
    """A PNG of len(rows) rows of columns panels; draw(axes_row, row) fills each row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(rows), columns, figsize=(4.5 * columns, 4.2 * len(rows)), squeeze=False)
    for axes_row, row in zip(axes, rows, strict=True):
        draw(axes_row, row)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


HEAD_COLORS = ("#257de0", "#f47230", "#00b894")   # told apart with colour-blind vision too; at most three heads
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# the PV panels: name, axis (None: 3D distance), plotted range (cm)
PV_PANELS = (("x", 0, 0.25), ("y", 1, 0.25), ("z", 2, 1.0), ("3D", None, 1.0))
PV_WINDOW = 0.25                                  # cm: a PV within this in z counts as reconstructed (the score S)
DECAY_WINDOW = 1.0                                # cm: the same for a decay, in 3D
MIN_FIT_ENTRIES = 100                             # fewer residuals are not fitted
MIN_ALPHA = 0.5                                   # below it a fit is hardly Gaussian anywhere: no clear peak
PT_EDGES = (0.0, 0.15, 0.25, 0.5, np.inf)         # GeV


def load_heads(specs):
    """{name: its records' arrays, the files of NAME=PATTERN joined}."""
    heads = {}
    for spec in specs:
        name, _, pattern = spec.partition("=")
        paths = sorted(glob.glob(os.path.expanduser(pattern)))
        if not paths:
            sys.exit(f"{spec}: no files (expected NAME=PATTERN)")
        parts = [dict(np.load(path)) for path in paths]
        heads[name] = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    return heads


def seed_count(record):
    """How often a head's records repeat each true PV: once per seed."""
    return int(np.unique(record["true_pv"][record["has_pv"]], axis=0, return_counts=True)[1].max())


def true_events(name, record):
    """The distinct true PVs (N, 3) of a head's records; exits unless each is there equally often (once per seed)."""
    truth, times = np.unique(record["true_pv"][record["has_pv"]], axis=0, return_counts=True)
    if len(np.unique(times)) > 1:
        sys.exit(f"{name}: some events are in its files {times.min()} times, others {times.max()} (a part missing or "
                 "matched twice?)")
    return truth


def pv_residual(record, axis):
    """reco - true (cm) of the events with a true PV along axis (None: the 3D distance); NaN: no PV found."""
    residual = (record["reco_pv"] - record["true_pv"])[record["has_pv"]]
    return np.linalg.norm(residual, axis=1) if axis is None else residual[:, axis]


def head_styles(heads, references):
    """Line style and legend name per head: a colour each, the reference heads dashed gray."""
    if len(heads) > len(HEAD_COLORS):
        sys.exit(f"--records takes at most {len(HEAD_COLORS)} heads")
    return {**{name: dict(label=name, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=2) for name in references},
            **{name: dict(label=name, color=color, lw=2, zorder=3)
               for name, color in zip(heads, HEAD_COLORS, strict=False)}}


def trainings_note(heads):
    """The plots' note on how many trainings each head's results are averaged over."""
    return f"Trainings averaged: {', '.join(f'{seed_count(record)} for {name}' for name, record in heads.items())}."


def plain_axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def share_error(share, record, entries=None):
    """Statistical error (%) of a share (%) of entries of the record (default: its true PVs), each counted once however
    many seeds repeat it."""
    entries = record["has_pv"].sum() if entries is None else entries
    return np.sqrt(share * (100 - share) * seed_count(record) / entries)


def within_panel(ax, heads, styles, panel):
    """Share of all true PVs reconstructed within a distance; the legend gives it at PV_WINDOW."""
    name, axis, limit = panel
    distances = np.linspace(0, limit, 401)
    for head, record in heads.items():
        size = np.sort(np.abs(pv_residual(record, axis)))                # NaN last: never within
        share = 100 * np.searchsorted(size, distances, side="right") / len(size)
        at_window = 100 * np.mean(size < PV_WINDOW)
        label = f"{styles[head]['label']}: {at_window:.1f} \u00b1 {share_error(at_window, record):.1f}%"
        ax.plot(distances, share, **{**styles[head], "label": label})
    if limit > PV_WINDOW:
        ax.axvline(PV_WINDOW, color=GRID, lw=1.5, zorder=1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, 100)
    plain_axes(ax, "3D residual (cm)" if axis is None else f"|reco - true| in {name} (cm)",
               "true PVs within it (%)", name)
    ax.legend(title=f"within {PV_WINDOW} cm", frameon=False, loc="lower right", fontsize=9, title_fontsize=9)


def crystal_ball(x, mean, sigma, alpha, power):
    """The double-sided crystal ball, 1 at its peak: a Gaussian up to alpha sigma on each side, then power-law tails."""
    size = np.abs(x - mean) / sigma
    tail = np.exp(-alpha ** 2 / 2) * (1 + alpha / power * (np.maximum(size, alpha) - alpha)) ** -power
    return np.where(size < alpha, np.exp(-size ** 2 / 2), tail)


def fit_crystal_ball(residual, limit):
    """crystal_ball's (mean, sigma, alpha, power) of the residuals within limit, by maximum likelihood in 400 bins;
    None: too few of them, or no fit converged."""
    from scipy.optimize import minimize
    counts, edges = np.histogram(residual, bins=400, range=(-limit, limit))
    if counts.sum() < MIN_FIT_ENTRIES:
        return None
    centres = (edges[1:] + edges[:-1]) / 2

    def shape(p):                                                        # sigma, alpha > 0 and power > 1 for any p
        return p[0] * limit, np.exp(p[1]), np.exp(p[2]), 1 + np.exp(p[3])

    def loss(p):
        density = crystal_ball(centres, *shape(p)) + 1e-300
        return -(counts * np.log(density / density.sum())).sum()

    width = np.log(max(np.median(np.abs(residual[np.abs(residual) <= limit])), 1e-3 * limit))
    fits = [minimize(loss, (0.0, width, np.log(alpha), np.log(2.0)), method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-3}) for alpha in (0.7, 1.3)]
    best = min((fit for fit in fits if fit.success), key=lambda fit: fit.fun, default=None)
    return None if best is None else shape(best.x)


def spread_panel(ax, heads, styles, panel):
    """Distribution of the PV residual, in % of all true PVs per bin; values beyond the range are not drawn.
    In x, y and z with the crystal ball fit to the values drawn (dotted). The legend gives the median size of all, drawn
    or not, and the fit's sigma, unless it has no clear peak."""
    name, axis, limit = panel
    edges = np.linspace(0 if axis is None else -limit, limit, 51)
    for head, record in heads.items():
        residual = pv_residual(record, axis)
        median = np.nanmedian(np.abs(residual))
        found = residual[np.isfinite(residual)]
        shares = 100 * np.histogram(found, bins=edges)[0] / len(residual)
        label = f"{styles[head]['label']}: {median:.3f} cm"
        if axis is not None and (fit := fit_crystal_ball(found, limit)):
            x = np.linspace(-limit, limit, 1001)
            curve = crystal_ball(x, *fit)
            ax.plot(x, curve * shares.sum() * (edges[1] - edges[0]) / (curve.mean() * 2 * limit),
                    color=styles[head]["color"], lw=1.2, ls=":", zorder=4)
            label += f", \u03c3 {fit[1]:.3f} cm" if fit[2] >= MIN_ALPHA else ", no clear peak"
        ax.stairs(shares, edges, **{**styles[head], "label": label})
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 1.5 * ax.dataLim.ymax)                                # room for the legend above the peak
    plain_axes(ax, "3D residual (cm)" if axis is None else f"reco - true in {name} (cm)", "true PVs per bin (%)", name)
    ax.legend(title="median size" if axis is None else "median size, width of the peak", frameon=False,
              loc="upper right", fontsize=9, title_fontsize=9)


def decay_panel(ax, heads, styles):
    """Share of the decays found within DECAY_WINDOW and its statistical error, by their lowest daughter pT."""
    width, ticks, top = 0.8 / len(heads), {}, 0.0
    for k, (head, record) in enumerate(heads.items()):
        good = record["found"] & (record["distance"] < DECAY_WINDOW)
        for b, (low, high) in enumerate(zip(PT_EDGES, PT_EDGES[1:], strict=False)):
            mine = (record["lowest_pt"] >= low) & (record["lowest_pt"] < high)
            share = 100 * good[mine].mean() if mine.any() else np.nan
            error = share_error(share, record, mine.sum()) if mine.any() else 0.0
            top = np.nanmax([top, share + error])
            x = b + (k - (len(heads) - 1) / 2) * width
            ax.bar(x, share, 0.9 * width, color=styles[head]["color"], label=styles[head]["label"] if b == 0 else None)
            ax.errorbar(x, share, error, color=INK, lw=1, capsize=3)
            ax.annotate(f"{share:.0f}", (x, share + error), (0, 3), textcoords="offset points", ha="center",
                        color=INK, fontsize=9)
            pt = f"{low:g}-{high:g}" if np.isfinite(high) else f"over {low:g}"
            ticks[b] = f"{pt}\n{mine.sum() // seed_count(record):,} decays"
    ax.set_xticks(list(ticks), list(ticks.values()))
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, max(100, 1.06 * top))                                 # room for the numbers above the error bars
    plain_axes(ax, "lowest daughter pT (GeV)", f"decays found within {DECAY_WINDOW:g} cm (%)", "")
    ax.grid(visible=False, axis="x")
    ax.legend(title="bars: statistical error", frameon=False, loc="upper left", fontsize=9, title_fontsize=9)


def record_figure(path, title, columns, draw, note=""):
    """A PNG of the panels draw(axes) fills, columns x columns of them, under a title, with a note at the bottom."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(columns, columns, figsize=(11, 8.5) if columns > 1 else (8, 5), squeeze=False)
    draw(axes.ravel())
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.01, 0.01, note, color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def pv_panels(axes, draw, heads, styles, beam_line):
    """The x, y, z and 3D panels, each filled by draw; the beam_line heads only in z, with a note in the others."""
    for ax, panel in zip(axes, PV_PANELS, strict=True):
        measured = {name: r for name, r in heads.items() if panel[0] == "z" or name not in beam_line}
        if measured:
            draw(ax, measured, styles, panel)
        else:
            plain_axes(ax, "", "", panel[0])
        if len(measured) < len(heads):
            ax.set_title(f"{', '.join(beam_line)} not shown: x, y not measured (beam line)", color=MUTED, loc="right",
                         fontsize=9)


def compare_records(args):
    """The --records plots: PV within a distance, PV residuals and decays."""
    names = [spec.partition("=")[0] for spec in (*args.records, *args.reference)]
    if len(set(names)) < len(names):
        sys.exit(f"--records and --reference need a different name for each head: {', '.join(names)}")
    if not set(args.beam_line) <= set(names):
        sys.exit(f"--beam_line takes names given to --records or --reference: {', '.join(names)}")
    heads, references = load_heads(args.records), load_heads(args.reference)
    events = {name: true_events(name, r) for name, r in {**heads, **references}.items()}
    first = next(iter(events))
    for name, truth in events.items():
        if not np.array_equal(truth, events[first]):
            sys.exit(f"{name} and {first} were not scored on the same events")
    styles, everyone = head_styles(heads, references), {**heads, **references}
    out_dir, count, trainings = args.out or ".", len(events[first]), trainings_note(heads)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, args.name.replace(" ", "_") + "_{}.png")
    for kind, panel, title, note in (
            ("pv_within", within_panel, "Primary vertices reconstructed within a distance", ""),
            ("pv_residuals", spread_panel, "Primary vertex residuals",
             "Dotted: double-sided crystal ball fits; \u03c3 is the width of their Gaussian part.")):
        record_figure(path.format(kind), f"{title}: {args.name}, every head on the same {count:,} true PVs", 2,
                      lambda axes, panel=panel: pv_panels(axes, panel, everyone, styles, args.beam_line),
                      f"{trainings} {note}".strip())
    decays = {name: r for name, r in everyone.items() if len(r.get("lowest_pt", ()))}
    if decays:
        record_figure(path.format("decays"), f"Decays found: {args.name}", 1,
                      lambda axes: decay_panel(axes[0], decays, styles), trainings)
    return 0


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv")
    source.add_argument("--records", nargs="+", metavar="NAME=PATTERN", help="plot these heads' saved records instead")
    parser.add_argument("--reference", nargs="+", default=[], metavar="NAME=PATTERN",
                        help="--records: dashed gray lines")
    parser.add_argument("--beam_line", nargs="+", default=[], metavar="NAME",
                        help="--records: heads that return the beam line as x and y, drawn in z only")
    parser.add_argument("--name", default="records", help="--records: the event set's name, for titles and file names")
    parser.add_argument("--detector", help="--csv: detector file (scripts/acts/detectors/<name>/<name>.yaml)")
    parser.add_argument("--tracks", choices=("finder", "truth", "both"), default="both")
    parser.add_argument("--max_events", type=int, default=0, help="the CSV's first events (0: all)")
    parser.add_argument("--out", help="output folder (default: compare/ beside the CSV's folder)")
    parser.add_argument("--range", type=float, default=1.0, help="plotted PV residual range, cm (3D: 1.5x)")
    parser.add_argument("--sv_range", type=float, default=2.0, help="plotted SV residual range, cm (3D: 1.5x)")
    parser.add_argument("--origin_tolerance", type=float, default=0.1, help="cm: a true SV's least distance from the true PV")
    parser.add_argument("--chunk_events", type=int, default=32, help="events per HybridVertexHead call (as the eval)")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.records:
        return compare_records(args)
    if not args.detector:
        parser.error("--csv needs --detector")
    out_dir = args.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.csv))), "compare")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(args.csv).replace("_per_point_data.csv", "").replace(".csv", "")
    reco_path, plot_path, sv_path = (os.path.join(out_dir, f"{name}_{k}")
                                     for k in ("reco_vertices.csv", "residuals.png", "secondary.png"))

    head = vh.HybridVertexHead.from_detector(args.detector).eval()
    head.tracks.start_acts()       # boots while the CSV loads
    timing = dict.fromkeys(("reading the CSV", "HybridVertexHead", "ACTS AMVF"), 0.0)
    t0 = time.perf_counter()
    col = read_columns(args.csv, args.max_events)
    timing["reading the CSV"] += time.perf_counter() - t0
    rows, table, panels, sv = [], [], {}, {}
    for tracks in (("finder", "truth") if args.tracks == "both" else (args.tracks,)):
        t0 = time.perf_counter()
        events = load_events(col, "pred_assignment" if tracks == "finder" else "seg_target", args.origin_tolerance)
        timing["reading the CSV"] += time.perf_counter() - t0
        truth = np.array([e[2] for e in events]).reshape(-1, 3)
        print(f"{tracks} tracks: {len(events)} events ({int(np.isfinite(truth).all(axis=1).sum())} with a true PV) "
              f"from {args.csv}; detector {args.detector}", flush=True)
        outs = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for k in range(0, len(events), args.chunk_events):
                outs += run_chunk(head, [e[1]() for e in events[k:k + args.chunk_events]])
        timing["HybridVertexHead"] += time.perf_counter() - t0
        ours = np.array([o["vertex_estimate"][0].double().numpy() for o in outs]).reshape(-1, 3)
        runs = {"HybridVertexHead": ours}
        acts, n_found = np.full_like(ours, np.nan), np.zeros(len(outs), dtype=int)
        if head.tracks.use_acts:
            t0 = time.perf_counter()
            acts, n_found = acts_vertices(head, outs)
            timing["ACTS AMVF"] += time.perf_counter() - t0
            runs.update({"ACTS AMVF": acts, "HybridVertexHead, AMVF events": np.where(np.isfinite(acts), ours, np.nan)})
        sv[tracks] = secondary_vertices(outs, events)
        panels[tracks] = {k: v - truth for k, v in runs.items()}
        table += [table_row(f"{tracks:7s} {name:24s}", residual) for name, residual in panels[tracks].items()]
        for e, o, a, n in zip(events, outs, acts, n_found, strict=True):
            rows.append([e[0], tracks, int((o["track_weight"][0] > 0).sum()), *e[2], *e[3],
                         *o["vertex_estimate"][0].double().tolist(), int(o["vertex_fallback_step"]),
                         int(o["vertex_n_tracks"]), int(o["sv_is_valid"].sum()), len(e[4]["sv_position"]),
                         *a, int(n)])

    with open(reco_path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["batch_idx", "tracks", "n_tracks", *(f"true_{a}" for a in "xyz"), *(f"eval_{a}" for a in "xyz"),
                         *(f"vh_{a}" for a in "xyz"), "vh_fallback_step", "vh_n_tracks", "vh_n_sv", "true_n_sv",
                         *(f"acts_{a}" for a in "xyz"),
                         "acts_n_vertices"])
        writer.writerows(rows)
    figure(plot_path, list(panels), 4, lambda axes, tracks: residual_panels(axes, tracks, panels[tracks], args.range,
                                                                            "PV", "events"))
    figure(sv_path, list(sv), 5, lambda axes, tracks: (
        sv_counts(axes[0], tracks, *sv[tracks][:4]),
        residual_panels(axes[1:], tracks, {SV_ALL: sv[tracks][4], SV_MATCHED: sv[tracks][5]},
                        args.sv_range, "SV", "SVs")))

    print(f"\n{'tracks':7s} {'vertexing':24s} {'events':>6s} {'median':>7s} {'68%':>7s} {'90%':>7s} {'<1cm':>6s} "
          f"{'bias x':>7s} {'bias y':>7s} {'bias z':>7s} {'sig x':>7s} {'sig y':>7s} {'sig z':>7s}   (PV residual "
          "reco - true, cm: 3D error quantiles; bias = median, sig = standard deviation)", *table, sep="\n")
    print()
    for tracks, (n, t, f, m, r, mr, found_findable) in sv.items():
        median = lambda v: np.median(np.linalg.norm(v, axis=1)) if len(v) else float("nan")  # noqa: E731
        print(f"{tracks:7s} SVs: HybridVertexHead {n.sum()}, {m.sum()} matched to a true SV; true {t.sum()}, with >= 2 "
              f"candidate tracks {f.sum()}; found {m.sum()} of all ({m.sum() / max(t.sum(), 1):.1%}), {found_findable} of "
              f"those with >= 2 candidate tracks ({found_findable / max(f.sum(), 1):.1%}); residual median: matched "
              f"SVs to their true SV {median(mr):.3f} cm, all SVs to their tracks' truth origin {median(r):.3f} cm")
    print(f"\nwrote {reco_path}, {plot_path} and {sv_path}")
    print("time: " + ", ".join(f"{name} {seconds:.1f} s" for name, seconds in timing.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
