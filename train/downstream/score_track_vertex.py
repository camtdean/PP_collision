#!/usr/bin/env python3
"""
Score a trained PairVertexHead beside B's vertex finder (HybridVertexHead) on the same tracks of the same events, and
optionally a trained TrackVertexHead and B with its trained TrackScorer. Run from train/downstream:

    python score_track_vertex.py --pair_head <checkpoint> --tracks fitted|builder --feature_cache_val <folder> \\
        --codes_root <data with particle codes> --detector <detector file> --out_dir <folder>

Kind: the reconstruction's score. --tracks fitted: the tracks it was trained on (its particle head and FittedLine); builder: B's
(the TrackBuilder on the same hits, through ACTS where the detector file has it). Writes the head's two lists, at its own cuts and
with the PV of its saved finder settings (vertex_finder; checkpoints without plain_fit in them were trained with
B's finder's PV and get the plain fit's), decays_<tracks>.npz (by P(decay)) and svs_<tracks>.npz (by P(any kind but
none)), B's finder_<tracks>.npz (all particlescores.vertex_record) and summary_<tracks>.txt. Data without mother codes
(--no_mother_codes) score the PV only: the summary leaves out the SVs, and the records' SV entries count no decay.

--vertex_head adds the slot head (slots_<tracks>.npz) on the same tracks; it must have been trained on the pair step's.
--track_scorer with --track_finder adds the full B (scored_<tracks>.npz): the tracks of its own track finder, through
the TrackBuilder, with the detector file's cuts.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))        # fm4npp

from particle_trainer import _outputs
from score_vertices import load_head, vertex_settings
from track_vertex_trainer import (
    PAIR_LISTS,
    frozen_particle_head,
    load_fitted_line,
    load_pair_head,
    load_vertex_head,
    pair_outputs,
    vertex_finder,
)
from train_particle_head import add_data_arguments, make_loader, read_meta
from vertexing import HybridVertexHead
from vertexing.fittedline import CURVATURE_BZ
from vertexing.particlehead import ParticleHead
from vertexing.particlescores import decay_summary, track_particle, vertex_record, vertex_summary
from vertexing.scores import concat_records, paired, score
from vertexing.trackformat import from_particle_head, from_track_builder


def make_parser():
    parser = argparse.ArgumentParser(description="Score the pair step and B's vertex finder on the same tracks")
    add_data_arguments(parser, training=False)
    add = parser.add_argument
    add("--pair_head", required=True, help="the trained pair step's checkpoint; it names its particle head and FittedLine")
    add("--tracks", choices=("fitted", "builder"), default="fitted")
    add("--vertex_head", default=None, help="a trained slot head's checkpoint, to score it too")
    add("--track_scorer", default=None, help="B's trained scorer (train_track_scorer.py), to score the full B too")
    add("--track_finder", default=None, help="the track finder's checkpoint --track_scorer was trained with")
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
        find = vertex_finder(args.detector, args.finder_min_pt, args.finder_max_d0, find_secondary=True,
                             plain_fit=False, device=args.device)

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


def make_slot_head(args, settings, vertex_fit):
    """tracks -> --vertex_head's outputs; ValueError unless it was trained on the tracks of the pair step's settings."""
    head, own = load_vertex_head(args.vertex_head, vertex_fit, args.device)
    if different := [key for key in ("particle_head", "fitted_line") if own[key] != settings[key]]:
        raise ValueError(f"{args.vertex_head} and {args.pair_head} were trained with another {' and '.join(different)}")

    def find(tracks):
        out = head(tracks)
        return head.vertex_outputs(out, head.fitted_vertices(out, tracks), tracks)
    return find


def make_scored_finder(args, meta):
    """
    batch -> B's outputs with --track_scorer on the tracks of --track_finder, and each track's true particle.
    meta: the feature cache's description. ValueError if the detector file's vertex settings are not the scorer's.
    """
    saved = torch.load(args.track_scorer, map_location="cpu", weights_only=True)
    if saved["scorer"]["feature_dim"]:
        raise ValueError(f"{args.track_scorer} needs the tracks' backbone features, which are not made here")
    then, now = saved["vertex_settings"], vertex_settings(args.detector)
    if changed := sorted(key for key in {*then, *now} if then.get(key) != now.get(key)):
        raise ValueError(f"{args.track_scorer} was trained with other vertex settings than {args.detector}: "
                         f"{', '.join(changed)}")
    beam_spot = saved.get("head_settings", {}).get("beam_spot", False)
    finder = HybridVertexHead.from_detector(args.detector, scorer=saved["scorer"], beam_spot=beam_spot)
    finder.scorer.load_state_dict(saved["state_dict"])
    finder = finder.to(args.device).eval()
    # a ParticleHead with the track finder's weights finds its tracks; its lines are not used
    track_finder = ParticleHead(meta["embed_dim"], 1)
    track_finder.load_track_finder(args.track_finder, meta["layer_weights"])
    track_finder = track_finder.to(args.device).eval()

    def find(batch):
        out, truths, mask = _outputs(track_finder, batch, True)
        found = finder(class_probs=out["class_probs"], mask_probs=out["mask_probs"], points=batch[0].to(mask.device),
                       padding_mask=mask)
        return found, track_particle(out["mask_probs"], truths, mask)
    return find


def make_scoring(args):
    """
    The heads of the options: batch -> {name: vertex_record}, the names "finder", PAIR_LISTS' and, if asked for, "slots"
    and "scored"; what the pair step was trained on, and the tracks' source by name.
    """
    vertex_fit, meta = load_head(args.detector, field_map=None).vertex_fit, read_meta(args.feature_cache_val)
    pair_head, settings = load_pair_head(args.pair_head, vertex_fit, args.device)
    head = frozen_particle_head(settings["particle_head"], meta, args.device)
    find_pv = vertex_finder(args.detector, **settings["finder"], device=args.device)
    source, name = make_source(args, settings)
    slot_head = make_slot_head(args, settings, vertex_fit) if args.vertex_head else None
    scored_finder = make_scored_finder(args, meta) if args.track_scorer else None

    def score_batch(batch):
        out, truths, mask = _outputs(head, batch, True)
        own = track_particle(out["mask_probs"], truths, mask)
        tracks, found = source(out, batch[0].to(mask.device), mask)
        records = {"finder": vertex_record(found, own, truths)}
        result = find_pv(tracks)
        pairs = pair_head.pairs(tracks, result["vertex_estimate"], result["vertex_covariance"])
        for key, decays in PAIR_LISTS.items():
            outputs = pair_outputs(pair_head, (tracks, own, truths, result, pairs), decays)
            records[key] = vertex_record(outputs, own, truths)
        if slot_head:
            records["slots"] = vertex_record(slot_head(tracks), own, truths)
        if scored_finder:
            records["scored"] = vertex_record(*scored_finder(batch), truths)
        return records
    return score_batch, settings["source"], name


def _goal_share(key):
    """Statistic of a vertex_record: the share of the goal decays that are key ("found" or "within")."""
    def share(record):
        goal = decay_summary(record)["goal"]
        return goal[key] / max(goal["decays"], 1)
    return share


def _differences(records, names, base, pv_only):
    """Lines: S and the goal decays of records' heads names (key: its name in the text) minus those of base."""
    statistics = [("S", lambda record: score(record)[0])]
    if not pv_only:
        statistics += [("goal decays found", _goal_share("found")), ("found within 1 cm", _goal_share("within"))]
    lines = []
    for label, statistic in statistics:
        for key in names:
            value, error = paired(records[base[0]], records[key], statistic)
            lines.append(f"{label}, {names[key]} minus {base[1]}: {100 * value:+.1f} +- {100 * error:.1f}%")
    return lines


def summary_text(records, trained_on, scored_on, pv_only):
    """
    The summary of main's records. trained_on: the pair step's tracks; scored_on: the tracks' source; pv_only: without
    the SVs, and the pair step's PV once (it is the same in both lists).
    """
    names = {key: f"list of {key}" for key in (["svs"] if pv_only else PAIR_LISTS)}
    parts = [(key, f"pair step, {name}, its own cut", trained_on, scored_on) for key, name in names.items()]
    if "slots" in records:
        names["slots"] = "slot head"
        parts.append(("slots", "slot head", trained_on, scored_on))
    parts.append(("finder", "B's finder", "nothing (not trained)", scored_on))
    if "scored" in records:
        parts.append(("scored", "B with its scorer", "its track finder", "its track finder"))
    text = []
    for key, title, *sources in parts:
        lines = vertex_summary(records[key], *sources)
        if pv_only:
            lines = [line for line in lines if not line.lstrip().startswith(("SV", "decay", "lowest pT"))]
        text += [f"== {title}", *lines]
    text += ["== paired", *_differences(records, names, ("finder", "B's finder"), pv_only)]
    if "scored" in records:
        text += _differences(records, names, ("scored", "B with its scorer"), pv_only)
    return text


@torch.no_grad()
def main(args):
    """Scores with make_parser's options; returns make_scoring's records of all events, by name."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    if bool(args.track_scorer) != bool(args.track_finder):
        raise ValueError("track_scorer and track_finder go together")
    summary = os.path.join(args.out_dir, f"summary_{args.tracks}.txt")
    if os.path.exists(summary):
        raise FileExistsError(f"{summary} exists: choose another folder")
    score_batch, trained_on, scored_on = make_scoring(args)
    loader = make_loader(args, args.feature_cache_val, args.data_root_val, "test", args.val_events,
                         first=args.first_event, mother_codes=not args.no_mother_codes)
    batches = [score_batch(batch) for batch in loader]
    records = {key: concat_records([batch[key] for batch in batches]) for key in batches[0]}
    last = args.first_event + len(records["finder"]["has_pv"]) - 1
    text = "\n".join([f"{args.feature_cache_val}, events {args.first_event} to {last}",
                      *summary_text(records, trained_on, scored_on, args.no_mother_codes)])
    os.makedirs(args.out_dir, exist_ok=True)
    for key, record in records.items():
        np.savez(os.path.join(args.out_dir, f"{key}_{args.tracks}.npz"), **record)
    with open(summary, "w") as f:
        f.write(text + "\n")
    print(text)
    return records


if __name__ == "__main__":
    main(make_parser().parse_args())
