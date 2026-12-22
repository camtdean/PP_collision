#!/usr/bin/env python3
"""
Measure the beam line's position and the tracks' error scale from exported tracks (export_vertex_tracks.py), without truth or
retraining (vertexing/calibration.py). Run from train/downstream:

    python calibrate_vertices.py --export <folder> --detector <detector file> [--track_scorer <file>] --out calibration.json

Apply it with score_vertices.py score --calibration, or as calibration: {beam_xy: [x, y], error_scale: s} under the detector
file's vertex_head. One file per track scorer: the error scale is measured with its scores and error factors applied.
"""
import argparse

import torch
from score_vertices import load_export, load_head, scorer_hash
from vertexing.calibration import calibrate


def main(argv=None):
    parser = argparse.ArgumentParser(description="Self-calibration of the hybrid's tracks")
    add = parser.add_argument
    add("--export", required=True, nargs="+", help="export folder(s), in order")
    add("--detector", required=True, help="the detector file the export was made with")
    add("--track_scorer", default=None, help="trained scorer (train_track_scorer.py) the calibration is for (default: none)")
    add("--out", required=True, help="the calibration (.json)")
    add("--first", type=int, default=0, help="first event used")
    add("--last", type=int, default=None, help="end of the events used (default: all)")
    add("--seed", type=int, default=0, help="of the random halves of the tracks")
    add("--batch_size", type=int, default=512, help="events per call")
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    export, saved = load_export(args)
    head = load_head(args.detector, saved.get("scorer"), saved.get("state_dict")).to(args.device)
    calibration, info = calibrate(head, export.to(args.device), args.seed, args.batch_size)
    calibration.save(args.out, {**info, "fingerprint": export.fingerprint, "track_scorer": scorer_hash(args.track_scorer)})
    (x, y), scale, (x_error, y_error) = *calibration.settings().values(), info["beam_xy_error"]
    print(f"{info['n_events']} events, {info['n_tracks']} tracks, {info['n_splits']} split events\n"
          f"beam line moved by x {x:+.4f} +- {x_error:.4f}, y {y:+.4f} +- {y_error:.4f} cm\n"
          f"error scale {scale:.3f} +- {info['error_scale_error']:.3f} (last change {100 * info['last_change']:+.1f}%)\n"
          f"wrote {args.out}")
    if not info["settled"]:
        print("WARNING: the error scale has not settled: it still changed in the last round")


if __name__ == "__main__":
    main()
