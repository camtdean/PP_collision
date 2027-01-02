#!/usr/bin/env python3
"""
tpc_vertex.py: a primary vertex from sPHENIX's TPC tracks alone (SpacepointDumper's tpc_track_* branches, ana.595):

    python scripts/sphenix/tpc_vertex.py --in <dump.root> [<dump.root> ...] --tune_files 0 1 2 3 4 \
        --vertices <data_root>/vertices_test.npz --out <tpc_vertices.npz>

Each track's z at its closest point to the beam axis is the PV's z within an error (two Gaussians of one centre), or
unrelated to it (uniform in |z| < --max_z). The error's size and the chance of belonging to the PV depend on the
track's distance to the axis, pT, pz / pT and number of clusters (TrackModel). The PV is the z where the product over
the event's tracks and the beam's Gaussian in z is largest; x and y are the mean of the tracks' closest points,
weighted by their chance of belonging to that z.

The model's numbers and the beam's width are fitted to the true PV z of the --tune_files (positions in --in); score the
vertex on other files only. Writes --vertices (spacepoints_to_dataset.py's file of the same dumps, in the same order)
with its reco_* replaced by this vertex, for sphenix_records.py, and the fitted numbers beside it (.json).

Needs uproot and scipy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

TRACK = ("x", "y", "z", "px", "py", "pz", "nclusters")
MIN_PT = 0.05               # GeV: lower pT counts as this
MIN_DISTANCE = 0.05         # cm: added to the distance to the axis, for its logarithm
MIN_ERROR = 0.01            # cm: added to the z error, so the fit cannot shrink it to zero around one track
FULL_TRACK = 48             # clusters of a track through every TPC layer


class TrackModel:
    """p(track z | PV z) with the numbers p: NAMES in order, START where the fit begins."""
    NAMES = ("log_error", "log_pt_term", "log_angle_power", "belongs", "belongs_distance", "belongs_distance2",
             "belongs_pt", "belongs_clusters", "belongs_angle", "z_shift", "tail_share", "log_tail_width")
    START = (-2.5, 0, -1, 0, -1, 0, 0, 1, 0, 0, -1, 1)

    def __init__(self, p, max_z):
        self.p, self.max_z = dict(zip(self.NAMES, p, strict=True)), max_z

    def describe(self, tracks):
        """(z, error, chance of belonging to the PV), each (T,), of tracks (T, 7: TRACK)."""
        x, y, z, px, py, pz, clusters = tracks.T
        p, pt = self.p, np.hypot(px, py).clip(MIN_PT)
        slope = pz / pt
        angle, distance = 1 + slope ** 2, np.log(np.hypot(x, y) + MIN_DISTANCE)
        error = MIN_ERROR + np.exp(p["log_error"]) * np.sqrt(
            1 + np.exp(p["log_pt_term"]) * angle ** np.exp(p["log_angle_power"]) / pt ** 2)
        belongs = (p["belongs"] + p["belongs_distance"] * distance + p["belongs_distance2"] * distance ** 2
                   + p["belongs_pt"] * np.log(pt) + p["belongs_clusters"] * np.log(clusters / FULL_TRACK)
                   + p["belongs_angle"] * np.log(angle))
        return z - p["z_shift"] * slope, error, sigmoid(belongs)

    def density(self, z, tracks):
        """(belonging part, whole) of p(track z | PV z), for PV z (..., T) or (..., 1) and tracks (T, 7)."""
        track_z, error, belongs = self.describe(tracks)
        tail, width = sigmoid(self.p["tail_share"]), 1 + np.exp(self.p["log_tail_width"])
        pull = (track_z - z) / error
        peak = ((1 - tail) * np.exp(-pull ** 2 / 2) + tail / width * np.exp(-(pull / width) ** 2 / 2)) / (
            error * np.sqrt(2 * np.pi))
        return belongs * peak, belongs * peak + (1 - belongs) / (2 * self.max_z)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def fit(events, max_z):
    """The TrackModel of highest likelihood for events, a list of (true PV z, tracks (T, 7))."""
    from scipy.optimize import minimize
    tracks = np.concatenate([t for _, t in events])
    true_z = np.repeat([z for z, _ in events], [len(t) for _, t in events])
    result = minimize(lambda p: -np.log(TrackModel(p, max_z).density(true_z, tracks)[1]).mean(), TrackModel.START,
                      method="BFGS")
    if not np.isfinite(result.fun):
        raise RuntimeError(f"the fit failed: {result.message}")
    return TrackModel(result.x, max_z)


def find_vertex(tracks, model, beam_z, beam_width, step):
    """(x, y, z) in cm of the PV of tracks (T, 7), z searched in steps of step (cm); None without a track
    that can belong to it."""
    if not len(tracks):
        return None
    grid = np.arange(-model.max_z, model.max_z + step / 2, step)
    log_p = np.log(model.density(grid[:, None], tracks)[1]).sum(axis=1) - ((grid - beam_z) / beam_width) ** 2 / 2
    z = grid[np.argmax(log_p)]
    peak, whole = model.density(z, tracks)
    if not peak.any():
        return None
    return (*np.average(tracks[:, :2], axis=0, weights=peak / whole), z)


def read(path):
    """{event number: (true PV z, tracks (T, 7))} of a dump; tracks with a non-finite value are skipped and counted."""
    import uproot
    with uproot.open(path) as f:
        a = f["spacepoints"].arrays(["event", "truth_pv_z", *(f"tpc_track_{k}" for k in TRACK)], library="np")
    events, skipped = {}, 0
    for i, n in enumerate(a["event"]):
        tracks = np.stack([a[f"tpc_track_{k}"][i] for k in TRACK], axis=1).astype(float)
        finite = np.isfinite(tracks).all(axis=1)
        events[int(n)] = (float(a["truth_pv_z"][i]), tracks[finite])
        skipped += (~finite).sum()
    if skipped:
        print(f"{path}: {skipped} tracks with a non-finite value skipped")
    return events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="inputs", nargs="+", required=True, help="SpacepointDumper ROOT files")
    parser.add_argument("--tune_files", type=int, nargs="+", required=True, help="positions in --in fitted to")
    parser.add_argument("--vertices", required=True, help="spacepoints_to_dataset.py's vertices_<split>.npz")
    parser.add_argument("--out", required=True, help="the .npz written")
    parser.add_argument("--max_z", type=float, default=60.0, help="cm: PVs are searched, and tracks unrelated to the "
                        "PV spread, within this |z|")
    parser.add_argument("--step", type=float, default=0.02, help="cm: step of the search in z")
    args = parser.parse_args(argv)

    dumps = [read(path) for path in args.inputs]
    tuning = [event for i in args.tune_files for event in dumps[i].values()]
    beam_z, beam_width = np.mean([z for z, _ in tuning]), np.std([z for z, _ in tuning])
    if not beam_width > 0:
        raise SystemExit(f"--tune_files: {len(tuning)} events, which do not give the beam's width in z")
    model = fit(tuning, args.max_z)

    vertices = dict(np.load(args.vertices))
    found = []
    for i, n, truth in zip(vertices["input_file"], vertices["event"], vertices["truth_pv"], strict=True):
        true_z, tracks = dumps[i][int(n)]
        if abs(true_z - truth[2]) > 1e-3:
            raise ValueError(f"file {i} event {n}: another true PV in --vertices than in --in")
        found.append((find_vertex(tracks, model, beam_z, beam_width, args.step), len(tracks)))
    position = np.array([v for v, _ in found if v is not None]).reshape(-1, 3)
    del vertices["reco_cov"]                                    # sPHENIX's own vertices'
    vertices.update(reco_n=np.array([v is not None for v, _ in found], dtype=np.int64),
                    reco_ntracks=np.array([n for v, n in found if v is not None], dtype=np.int64),
                    **{f"reco_{axis}": position[:, k] for k, axis in enumerate("xyz")})
    np.savez(args.out, **vertices)
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"tune_files": [args.inputs[i] for i in args.tune_files], "beam_z": beam_z, "beam_width": beam_width,
         "max_z": args.max_z, "step": args.step, **model.p}, indent=1) + "\n")
    print(f"{len(found)} events, a vertex in {vertices['reco_n'].sum()} -> {args.out}")


if __name__ == "__main__":
    main()
