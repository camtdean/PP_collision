#!/usr/bin/env python3
"""
Score a trained TrackVertexHead beside B's vertex finder (HybridVertexHead) on the same tracks of the same events. Run from
train/downstream:

    python score_track_vertex.py --vertex_head <checkpoint> --tracks fitted|builder --feature_cache_val <folder> \\
        --codes_root <data with particle codes> --detector <detector file> --out_dir <folder>

Kind: the reconstruction's score. --tracks fitted: the tracks it was trained on (its particle head and FittedLine); builder: B's
(the TrackBuilder on the same hits, through ACTS where the detector file has it). Writes learned_<tracks>.npz, finder_<tracks>.npz
(particlescores.vertex_record) and summary_<tracks>.txt. With --pair_head also PairVertexHead's two lists, at its own cuts, with the
vertex head's PV: pair_decays_<tracks>.npz (by P(decay)) and pair_svs_<tracks>.npz (by P(any kind but none)).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))        # fm4npp

from particle_trainer import _outputs
from score_vertices import load_head
from track_vertex_trainer import PAIR_LISTS, load_fitted_line, load_pair_head, load_vertex_head, pair_outputs
from train_particle_head import add_data_arguments, make_loader, read_meta
from train_track_vertex import frozen_particle_head
from vertexing import HybridVertexHead
from vertexing.fittedline import CURVATURE_BZ
from vertexing.particlescores import decay_summary, threshold_for_fakes, track_particle, vertex_record, vertex_summary
from vertexing.scores import concat_records, paired, score
from vertexing.trackformat import from_particle_head, from_track_builder


def make_parser():
    parser = argparse.ArgumentParser(description="Score the vertex head and B's vertex finder on the same tracks")
    add_data_arguments(parser, training=False)
    add = parser.add_argument
    add("--vertex_head", required=True, help="the trained vertex head's checkpoint; it names its particle head and FittedLine")
    add("--pair_head", default=None, help="the checkpoint of the pair step trained on it")
    add("--tracks", choices=("fitted", "builder"), default="fitted")
    add("--out_dir", required=True, help="folder for the records and summary")
    add("--batch_size", type=int, default=16, help="events per batch")
    add("--sv_thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        help="the vertex head's sv_threshold: the one that finds most decays with at most --fakes_per_real is used")
    add("--fakes_per_real", type=float, default=1.0)
    add("--finder_min_pt", type=float, default=None, help="GeV, B's track cut noise_pt_threshold (default: the detector file's)")
    add("--finder_max_d0", type=float, default=None, help="cm, B's track cut valid_radius (default: the detector file's)")
    return parser


def make_source(args, settings):
    """
    (out, points, mask) -> a batch's Tracks and B's outputs on them, and the tracks' source by name.

    B's finder on the fitted lines works in curvature (CURVATURE_BZ), with its pT cut as the same cut in radius.
    """
    cuts = {key: value for key, value in (("noise_pt_threshold", args.finder_min_pt), ("valid_radius", args.finder_max_d0))
            if value is not None}
    if args.tracks == "fitted":
        finder = load_head(args.detector, field_map=None, **cuts).to(args.device)
        detector = finder.tracks.detector
        fitted_line = load_fitted_line(settings["fitted_line"], detector, settings["particle_head"], args.device)
        finder.tracks.noise_pt_threshold *= CURVATURE_BZ / detector.Bz
        detector.Bz = CURVATURE_BZ

        def source(out, points, mask):
            tracks = from_particle_head(fitted_line(out, points, mask), detector.beam_position, CURVATURE_BZ)
            return tracks, finder(**tracks.head_inputs())
        return source, "particle head"
    finder = HybridVertexHead.from_detector(args.detector, **cuts).to(args.device).eval()
    # all tracks with their own errors for the vertex head: B's cuts and error scale are its finder's
    every = HybridVertexHead.from_detector(args.detector, noise_pt_threshold=0.0, valid_radius=float("inf"),
                                           track_error_scale=1.0).to(args.device).eval()
    name = "track builder with ACTS" if finder.tracks.use_acts else "track builder, hit fit"

    def source(out, points, mask):
        inputs = {"class_probs": out["class_probs"], "mask_probs": out["mask_probs"], "points": points, "padding_mask": mask}
        return from_track_builder(every.tracks(**inputs)[1], every.tracks.detector.Bz)._replace(source=name), finder(**inputs)
    return source, name


@torch.no_grad()
def main(args):
    """Scores with make_parser's options; returns the records {"learned", "finder"} and, with a pair head, {"pair_decays", "pair_svs"}."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    files = {key: os.path.join(args.out_dir, f"{key}_{args.tracks}") for key in ("learned", "finder", "pair_decays", "pair_svs", "summary")}
    if os.path.exists(files["summary"] + ".txt"):
        raise FileExistsError(f"{files['summary']}.txt exists: choose another folder")
    vertex_fit = load_head(args.detector, field_map=None).vertex_fit
    vertex_head, settings = load_vertex_head(args.vertex_head, vertex_fit, args.device)
    head = frozen_particle_head(settings["particle_head"], read_meta(args.feature_cache_val), args.device)
    if args.pair_head:
        pair_head, pair_settings = load_pair_head(args.pair_head, vertex_fit, args.device)
        if pair_settings["vertex_head"] != os.path.abspath(args.vertex_head):
            raise ValueError(f"{args.pair_head} was trained on {pair_settings['vertex_head']}, not on {args.vertex_head}")
    source, name = make_source(args, settings)
    learned, finder = {threshold: [] for threshold in args.sv_thresholds}, []
    pair_lists = {"pair_decays": [], "pair_svs": []} if args.pair_head else {}
    for batch in make_loader(args, args.feature_cache_val, args.data_root_val, "test", args.val_events):
        out, truths, mask = _outputs(head, batch, True)
        own = track_particle(out["mask_probs"], truths, mask)
        tracks, found = source(out, batch[0].to(mask.device), mask)
        finder.append(vertex_record(found, own, truths))
        vertices = vertex_head(tracks)
        fits = vertex_head.fitted_vertices(vertices, tracks)
        for threshold, records in learned.items():
            records.append(vertex_record(vertex_head.vertex_outputs(vertices, fits, tracks, sv_threshold=threshold), own, truths))
        if args.pair_head:
            result, tracks = vertex_head.vertex_outputs(vertices, fits, tracks), tracks._replace(state=out["state"])
            pairs = pair_head.pairs(tracks, result["vertex_estimate"], result["vertex_covariance"])
            for key, decays in PAIR_LISTS.items():
                pair_lists[f"pair_{key}"].append(vertex_record(
                    pair_outputs(pair_head, (tracks, own, truths, result, pairs), decays), own, truths))
    learned, finder = {threshold: concat_records(records) for threshold, records in learned.items()}, concat_records(finder)
    threshold = threshold_for_fakes(learned, args.fakes_per_real)
    allowed = threshold in learned
    records = {"learned": learned[threshold if allowed else max(learned)], "finder": finder,
               **{key: concat_records(some) for key, some in pair_lists.items()}}
    share = lambda key: lambda r: decay_summary(r)["goal"][key] / max(decay_summary(r)["goal"]["decays"], 1)  # noqa: E731
    differences, compared = [], [("vertex head", "B's finder", finder, records["learned"])]
    compared += [(name, other, records[theirs], records[key]) for key, name in (("pair_decays", "pair step's decays"), ("pair_svs", "pair step's SVs"))
                 if key in records for other, theirs in (("B's finder", "finder"), ("vertex head", "learned"))]
    for label, statistic in (("S", lambda r: score(r)[0]), ("goal decays found", share("found")), ("found within 1 cm", share("within"))):
        for new, other, theirs, ours in compared:
            value, error = paired(theirs, ours, statistic)
            differences.append(f"{label}, {new} minus {other}: {100 * value:+.1f} +- {100 * error:.1f}%")
    text = "\n".join([
        "== vertex head, " + (f"sv_threshold {threshold:g}, chosen on these events for at most {args.fakes_per_real:g} fakes per real SV" if allowed
                             else f"sv_threshold {max(learned):g}: none has at most {args.fakes_per_real:g} fakes per real SV"),
        *vertex_summary(records["learned"], settings["source"], name),
        *(line for key, label in (("pair_decays", "decays"), ("pair_svs", "all SVs")) if key in records for line in (
            f"== pair step, list of {label}, its own cut", *vertex_summary(records[key], pair_settings["source"], name))),
        "== B's finder", *vertex_summary(finder, "nothing (not trained)", name), "== paired", *differences])
    os.makedirs(args.out_dir, exist_ok=True)
    for key, record in records.items():
        np.savez(files[key] + ".npz", **record)
    with open(files["summary"] + ".txt", "w") as f:
        f.write(text + "\n")
    print(text)
    return records


if __name__ == "__main__":
    main(make_parser().parse_args())
