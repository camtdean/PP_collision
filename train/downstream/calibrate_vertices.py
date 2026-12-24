#!/usr/bin/env python3
"""
Measure the beam line's position, the tracks' error scale and the primary vertex's from exported tracks (export_vertex_tracks.py), without truth or
retraining (vertexing/calibration.py). Run from train/downstream:

    python calibrate_vertices.py --export <simulation> --detector <detector file> --out simulation.json
    python calibrate_vertices.py --export <data> --detector <detector file> --reference simulation.json --out calibration.json

With --reference the errors are scaled only by what differs from the simulation, which the vertex cuts and the track scorers are
made for: the simulation itself gets a scale of 1. With --keep_track_errors only the vertex's stated error is scaled: no
simulation is needed.
Apply it with score_vertices.py score --calibration, or as calibration: {beam_xy: [x, y], error_scale: s,
vertex_error_scale: v} under the detector
file's vertex_head. One file serves every head: no track scorer enters it.
"""
import argparse

import torch
from score_vertices import check_detector, load_head
from vertexing.calibration import Calibration, calibrate
from vertexing.trackexport import DATA_SETTINGS, TrackExport, check_fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(description="Self-calibration of the hybrid's tracks")
    add = parser.add_argument
    add("--export", required=True, nargs="+", help="export folder(s), in order")
    add("--detector", required=True, help="the detector file the export was made with")
    add("--reference", default=None, help="the simulation's calibration, from this command (default: none, absolute scale)")
    add("--keep_track_errors", action="store_true", help="leave the track errors as they are, scale only the vertex's")
    add("--out", required=True, help="the calibration (.json)")
    add("--first", type=int, default=0, help="first event used")
    add("--last", type=int, default=None, help="end of the events used (default: all)")
    add("--seed", type=int, default=0, help="of the random halves of the tracks")
    add("--batch_size", type=int, default=512, help="events per call")
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.keep_track_errors and args.reference:
        parser.error("--reference scales the track errors, --keep_track_errors keeps them")
    export, reference = TrackExport(args.export, args.first, args.last, features=False), (1.0, 0.0)
    check_detector(export, args.detector)
    if args.reference:
        simulation = Calibration.load(args.reference)[1]
        check_fingerprint(simulation["fingerprint"], export.fingerprint, ignore=DATA_SETTINGS)
        reference = simulation["measured_scale"], simulation["measured_scale_error"]
    calibration, info = calibrate(load_head(args.detector).to(args.device), export.to(args.device), args.seed, args.batch_size,
                                  reference=reference, scale_tracks=not args.keep_track_errors)
    calibration.save(args.out, {**info, "fingerprint": export.fingerprint})
    (x, y), scale, vertex_scale, (x_error, y_error) = *calibration.settings().values(), info["beam_xy_error"]
    print(f"{info['n_events']} events, {info['n_tracks']} tracks, {info['n_splits']} split events\n"
          f"beam line moved by x {x:+.4f} +- {x_error:.4f}, y {y:+.4f} +- {y_error:.4f} cm\n"
          f"error scale {scale:.3f} +- {info['error_scale_error']:.3f} (last change {100 * info['last_change']:+.1f}%): measured "
          f"{info['measured_scale']:.3f}, {'the simulation ' + format(reference[0], '.3f') if args.reference else 'no reference'}\n"
          f"vertex error scale {vertex_scale:.3f} +- {info['vertex_error_scale_error']:.3f}\n"
          f"wrote {args.out}")
    if not info["settled"]:
        print("WARNING: the error scale has not settled: it still changed in the last round")


if __name__ == "__main__":
    main()
