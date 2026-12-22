#!/usr/bin/env python3
"""
Score HybridVertexHead on exported tracks (export_vertex_tracks.py), and compare two results. Run from train/downstream:

    python score_vertices.py score --export <folder> --detector <detector file> [--track_scorer <file>] \\
        [--calibration <file>] --out a.npz
    python score_vertices.py compare a.npz b.npz [--first 2000]

compare also reads the evaluation's --save_events files; both files must hold the same events. Needs no backbone or ACTS.
"""
import argparse

import numpy as np
import torch
from vertexing import HybridVertexHead
from vertexing.calibration import Calibration
from vertexing.scores import checks, concat_records, event_record, paired, score, select, summary
from vertexing.trackexport import DATA_SETTINGS, TrackExport, check_fingerprint, make_fingerprint, shared_events


def load_head(detector, scorer=None, state_dict=None, beam_spot=False, **settings):
    """HybridVertexHead of the detector file for exported tracks (already through ACTS), with a TrackScorer of the settings
    scorer and its weights, and further settings."""
    head = HybridVertexHead.from_detector(detector, use_acts=False, acts_energy_loss=False, scorer=scorer, beam_spot=beam_spot,
                                          **settings)
    if state_dict is not None:
        head.scorer.load_state_dict(state_dict)
    return head.eval()


def check_detector(export, detector):
    """ValueError unless the export was made with this detector file."""
    ours = make_fingerprint({"detector": detector}, {})["files"]["detector"]
    if export.fingerprint["files"].get("detector") != ours:
        raise ValueError(f"the export was made with another detector file than {detector}")


@torch.no_grad()
def score_export(head, export, batch_size=512):
    """scores.event_record of all events of a TrackExport, through the full vertex finder, and average_z (cm): each
    event's PrimaryVertices.beam_average instead, with no finder or fit."""
    records = []
    for events in torch.arange(len(export)).split(batch_size):
        tracks, inputs, features, truth = export.batch(events)
        use_features = head.scorer is not None and head.scorer.feature_dim > 0
        features = features if use_features else None
        record = event_record(head.from_tracks(tracks, inputs, features), truth)
        inputs = inputs if head.calibration is None else head.calibration(inputs)
        scored = inputs if head.scorer is None else head.apply_scorer(inputs, features)
        record["average_z"] = head.primary.beam_average(scored)[0].cpu().numpy()
        records.append(record)
    return concat_records(records)


def full_summary(record):
    """scores.summary's lines, and how the average of the tracks (average_z, where the record has it) does instead."""
    if "average_z" not in record:
        return summary(record)
    average = {**record, "reco_z": record["average_z"]}
    (s, error), (gain, gain_error) = score(average), paired(average, record, lambda r: score(r)[0])
    return [*summary(record),
            f"without the finder and fit (error-weighted average of the tracks): {100 * s:.3g} +- {100 * error:.2g}% within "
            f"0.25 cm, |dz| median {np.nanmedian(np.abs(average['reco_z'] - record['true_z'])[record['has_pv']]):.4f} cm; "
            f"the finder and fit add {100 * gain:+.3g} +- {100 * gain_error:.2g}%"]


def load_export(args):
    """The TrackExport of the options --export, --first, --last, --detector and --track_scorer, and the scorer's file ({}:
    none); ValueError where they do not belong together."""
    export = TrackExport(args.export, args.first, args.last, features=False)
    check_detector(export, args.detector)
    if not args.track_scorer:
        return export, {}
    saved = torch.load(args.track_scorer, map_location="cpu", weights_only=True)
    check_fingerprint(saved["fingerprint"], export.fingerprint, ignore=DATA_SETTINGS)
    return TrackExport(args.export, args.first, args.last) if saved["scorer"]["feature_dim"] else export, saved


def scorer_hash(path):
    """The SHA-256 of a track scorer's file (None: no scorer)."""
    return make_fingerprint({"track_scorer": path}, {})["files"]["track_scorer"]


def load_calibration(path, export, track_scorer):
    """The settings in a calibration file (calibrate_vertices.py); ValueError unless it was measured on tracks made like
    export's, with this scorer file."""
    calibration, info = Calibration.load(path)
    check_fingerprint(info["fingerprint"], export.fingerprint, ignore=DATA_SETTINGS)
    if info["track_scorer"] != scorer_hash(track_scorer):
        raise ValueError(f"{path} was measured with another track scorer (or with or without one)")
    return calibration.settings()


def run_score(args):
    """The score command."""
    export, saved = load_export(args)
    if saved:
        seen = shared_events(export.ranges, saved["ranges"])
        if seen:
            print(f"WARNING: the scorer was trained or selected on {seen} of these events: leave them out (--first, --last)")
    head = load_head(args.detector, saved.get("scorer"), saved.get("state_dict"),
                     args.beam_spot or saved.get("head_settings", {}).get("beam_spot", False), **(
                         {"calibration": load_calibration(args.calibration, export, args.track_scorer)} if args.calibration
                         else {})).to(args.device)
    record = score_export(head, export.to(args.device), args.batch_size)
    np.savez_compressed(args.out, **record)
    print("\n".join([*full_summary(record), f"wrote {args.out}"]))


def run_compare(args):
    """The compare command."""
    a, b = (select(dict(np.load(path)), args.first, args.last) for path in (args.a, args.b))
    for path, record in ((args.a, a), (args.b, b)):
        print("\n  ".join([path, *full_summary(record)]))
    print(f"difference, {args.b} - {args.a}:")
    for name, scale, unit, statistic in (
            ("PV within 0.25 cm in z", 100, "%", lambda r: score(r)[0]),
            ("real SVs per 1000 events", 1000, "", lambda r: r["n_sv_real"].mean()),
            ("fake SVs per 1000 events", 1000, "", lambda r: r["n_sv_fake"].mean())):
        difference, error = paired(a, b, statistic)
        print(f"  {name}: {scale * difference:+.3g} +- {scale * error:.2g}{unit}")
    for number, (text, verdict) in enumerate(checks(a, b), 1):
        print(f"check {number}, {text}: {verdict}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score HybridVertexHead on exported tracks")
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("score", help="run the full vertex finder on an export")
    one.add_argument("--export", required=True, nargs="+", help="export folder(s), in order")
    one.add_argument("--detector", required=True, help="the detector file the export was made with")
    one.add_argument("--track_scorer", default=None, help="trained scorer (train_track_scorer.py; default: the untrained hybrid)")
    one.add_argument("--calibration", default=None, help="self-calibration to apply (calibrate_vertices.py; default: none)")
    one.add_argument("--beam_spot", action="store_true", help="constrain the primary vertices to the detector file's beam spot")
    one.add_argument("--out", required=True, help="the scores per event (.npz)")
    one.add_argument("--batch_size", type=int, default=512, help="events per call")
    one.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    one.set_defaults(run=run_score)
    two = commands.add_parser("compare", help="two results on the same events: b against a")
    two.add_argument("a", help="the baseline's .npz")
    two.add_argument("b", help="the other's .npz")
    two.set_defaults(run=run_compare)
    for command in (one, two):
        command.add_argument("--first", type=int, default=0, help="first event used")
        command.add_argument("--last", type=int, default=None, help="end of the events used (default: all)")
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
