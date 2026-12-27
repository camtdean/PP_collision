#!/usr/bin/env python3
"""
Score a trained PairVertexHead beside B's vertex finder (HybridVertexHead) on the same tracks of the same events. Run from
train/downstream:

    python score_track_vertex.py --pair_head <checkpoint> --tracks fitted|builder --feature_cache_val <folder> \\
        --codes_root <data with particle codes> --detector <detector file> --out_dir <folder>

Kind: the reconstruction's score. --tracks fitted: the tracks it was trained on (its particle head and FittedLine); builder: B's
(the TrackBuilder on the same hits, through ACTS where the detector file has it). Writes the head's two lists, at its own cuts and
with the PV it was trained with (vertex_finder), decays_<tracks>.npz (by P(decay)) and svs_<tracks>.npz (by P(any kind but none)),
B's finder_<tracks>.npz (all particlescores.vertex_record) and summary_<tracks>.txt. Data without mother codes (--no_mother_codes)
score the PV only: the summary leaves out the SVs, and the records' SV entries count no decay.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))        # fm4npp

from particle_trainer import _outputs
from score_vertices import load_head
from track_vertex_trainer import PAIR_LISTS, frozen_particle_head, load_fitted_line, load_pair_head, pair_outputs, vertex_finder
from train_particle_head import add_data_arguments, make_loader, read_meta
from vertexing import HybridVertexHead
from vertexing.fittedline import CURVATURE_BZ
from vertexing.particlescores import decay_summary, track_particle, vertex_record, vertex_summary
from vertexing.scores import concat_records, paired, score
from vertexing.trackformat import from_particle_head, from_track_builder


def make_parser():
    parser = argparse.ArgumentParser(description="Score the pair step and B's vertex finder on the same tracks")
    add_data_arguments(parser, training=False)
    add = parser.add_argument
    add("--pair_head", required=True, help="the trained pair step's checkpoint; it names its particle head and FittedLine")
    add("--tracks", choices=("fitted", "builder"), default="fitted")
    add("--out_dir", required=True, help="folder for the records and summary")
    add("--first_event", type=int, default=0, help="first of the cache's events scored; --val_events counts from it")
    add("--no_mother_codes", action="store_true", help="--codes_root has no mother codes (mid): score the PV only")
    add("--batch_size", type=int, default=16, help="events per batch")
    add("--finder_min_pt", type=float, default=None, help="GeV, B's track cut noise_pt_threshold (default: the detector file's)")
    add("--finder_max_d0", type=float, default=None, help="cm, B's track cut valid_radius (default: the detector file's)")
    return parser


def make_source(args, settings):
    """(out, points, mask) -> a batch's Tracks, with the particle head's states, and B's outputs on them; and the tracks' source by name."""
    if args.tracks == "fitted":
        detector = load_head(args.detector, field_map=None).tracks.detector
        fitted_line = load_fitted_line(settings["fitted_line"], detector, settings["particle_head"], args.device)
        find = vertex_finder(args.detector, args.finder_min_pt, args.finder_max_d0, find_secondary=True, device=args.device)

        def source(out, points, mask):
            tracks = from_particle_head(fitted_line(out, points, mask), detector.beam_position, CURVATURE_BZ)
            return tracks, find(tracks)
        return source, "particle head"
    cuts = {key: value for key, value in (("noise_pt_threshold", args.finder_min_pt), ("valid_radius", args.finder_max_d0))
            if value is not None}
    finder = HybridVertexHead.from_detector(args.detector, **cuts).to(args.device).eval()
    # all tracks with their own errors for the pair step: B's cuts and error scale are its finder's
    every = HybridVertexHead.from_detector(args.detector, noise_pt_threshold=0.0, valid_radius=float("inf"),
                                           track_error_scale=1.0).to(args.device).eval()
    name = "track builder with ACTS" if finder.tracks.use_acts else "track builder, hit fit"

    def source(out, points, mask):
        inputs = {"class_probs": out["class_probs"], "mask_probs": out["mask_probs"], "points": points, "padding_mask": mask}
        tracks = from_track_builder(every.tracks(**inputs)[1], every.tracks.detector.Bz)
        return tracks._replace(source=name, state=out["state"]), finder(**inputs)
    return source, name


@torch.no_grad()
def main(args):
    """Scores with make_parser's options; returns the records {"decays", "svs", "finder"}."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    files = {key: os.path.join(args.out_dir, f"{key}_{args.tracks}") for key in (*PAIR_LISTS, "finder", "summary")}
    if os.path.exists(files["summary"] + ".txt"):
        raise FileExistsError(f"{files['summary']}.txt exists: choose another folder")
    pair_head, settings = load_pair_head(args.pair_head, load_head(args.detector, field_map=None).vertex_fit, args.device)
    head = frozen_particle_head(settings["particle_head"], read_meta(args.feature_cache_val), args.device)
    find_pv = vertex_finder(args.detector, **settings["finder"], device=args.device)
    source, name = make_source(args, settings)
    records = {key: [] for key in (*PAIR_LISTS, "finder")}
    loader = make_loader(args, args.feature_cache_val, args.data_root_val, "test", args.val_events, first=args.first_event,
                         mother_codes=not args.no_mother_codes)
    for batch in loader:
        out, truths, mask = _outputs(head, batch, True)
        own = track_particle(out["mask_probs"], truths, mask)
        tracks, found = source(out, batch[0].to(mask.device), mask)
        records["finder"].append(vertex_record(found, own, truths))
        result = find_pv(tracks)
        pairs = pair_head.pairs(tracks, result["vertex_estimate"], result["vertex_covariance"])
        for key, decays in PAIR_LISTS.items():
            records[key].append(vertex_record(pair_outputs(pair_head, (tracks, own, truths, result, pairs), decays), own, truths))
    records = {key: concat_records(some) for key, some in records.items()}
    share = lambda key: lambda r: decay_summary(r)["goal"][key] / max(decay_summary(r)["goal"]["decays"], 1)  # noqa: E731
    # without mother codes the PV only: the same in both lists
    lists = ["svs"] if args.no_mother_codes else list(PAIR_LISTS)
    lines = lambda key, trained_on: [line for line in vertex_summary(records[key], trained_on, name)  # noqa: E731
                                     if not (args.no_mother_codes and line.lstrip().startswith(("SV", "decay", "lowest pT")))]
    statistics = [("S", lambda r: score(r)[0]), ("goal decays found", share("found")), ("found within 1 cm", share("within"))]
    differences = []
    for label, statistic in statistics[:1] if args.no_mother_codes else statistics:
        for key in lists:
            value, error = paired(records["finder"], records[key], statistic)
            differences.append(f"{label}, list of {key} minus B's finder: {100 * value:+.1f} +- {100 * error:.1f}%")
    text = "\n".join([
        f"{args.feature_cache_val}, events {args.first_event} to {args.first_event + len(records['finder']['has_pv']) - 1}",
        *(line for key in lists for line in (f"== pair step, list of {key}, its own cut", *lines(key, settings["source"]))),
        "== B's finder", *lines("finder", "nothing (not trained)"), "== paired", *differences])
    os.makedirs(args.out_dir, exist_ok=True)
    for key, record in records.items():
        np.savez(files[key] + ".npz", **record)
    with open(files["summary"] + ".txt", "w") as f:
        f.write(text + "\n")
    print(text)
    return records


if __name__ == "__main__":
    main(make_parser().parse_args())
