#!/usr/bin/env python3
"""
Train PairVertexHead (vertexing/pairvertex.py) on the pairs of tracks of a trained, frozen ParticleHead with FittedLine's lines, with
the vertex finder's PV; without --fitted_line, FittedLine is trained first. Run from train/downstream:

    python train_pair_vertex.py --particle_head <checkpoint> --feature_cache <folder> --feature_cache_val <folder> \\
        --codes_root <data with particle codes> --detector <detector file> --out_dir <folder>

Kind: reconstruction. Takes the caches the particle head was trained with; the last --held_events training events are held out and
choose the head's cuts, the validation events are only scored. Writes to --out_dir/pair_head, and --out_dir/fitted_line where it is
trained, what particle_trainer.train does (pair_head/record.npz: of the held-out events), and to pair_head of the validation events
record_decays.npz and record_svs.npz (particlescores.vertex_record) and summary.txt. The pairs are kept in memory, not on disk.
"""
import argparse
import functools
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))        # fm4npp

from particle_trainer import train
from score_vertices import load_head
from track_vertex_trainer import (
    StoredPairs,
    add_track_arguments,
    event_pairs,
    make_tracks,
    pair_batch_losses,
    pair_loader,
    pair_records,
    pair_validation,
    stored_tracks,
    tracks_loader,
    vertex_finder,
)
from train_particle_head import add_data_arguments
from vertexing.pairvertex import PairVertexHead
from vertexing.particlescores import vertex_summary


def make_parser():
    parser = argparse.ArgumentParser(description="Train the pair step on a frozen particle head's tracks")
    add_data_arguments(parser)
    add_track_arguments(parser)
    add = parser.add_argument
    add("--vertex_batch_size", type=int, default=32, help="events per batch of the vertex finder")
    add("--finder_min_pt", type=float, default=0.1, help="GeV, the vertex finder's track cut noise_pt_threshold")
    add("--finder_max_d0", type=float, default=30.0, help="cm, its track cut valid_radius")
    add("--finder_error_scale", type=float, default=1.0, help="its factor on the tracks' errors; 1: FittedLine's own")
    add("--held_events", type=int, default=2000, help="training events held out to choose the cuts")
    add("--fakes_per_real", type=float, default=1.0, help="most fakes per real SV in each list, on the held-out events")
    add("--epochs", type=int, default=20)
    add("--pair_batch_size", type=int, default=8192, help="pairs per step")
    add("--max_lr", type=float, default=2e-3, help="highest learning rate")
    add("--warmup_epochs", type=int, default=0, help="epochs up to --max_lr")
    add("--weight_decay", type=float, default=1e-2)
    add("--width", type=int, default=64, help="the networks' hidden layers")
    add("--state_width", type=int, default=32, help="their layer on each track's state")
    add("--n_networks", type=int, default=3, help="networks averaged")
    add("--full_val_every", type=int, default=10, help="epochs between validations on all held-out events")
    add("--quick_val_events", type=int, default=500, help="events of the other epochs' validation")
    return parser


def main(args):
    """Trains with make_parser's options; returns the validation events' records {"decays", "svs"}."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    conventional = load_head(args.detector, field_map=None)            # its vertex fit, hit errors and beam line only
    detector, beam = conventional.tracks.detector, conventional.tracks.detector.beam_position
    fitted_line, events, val_events, settings = make_tracks(args, detector)
    if not 0 < args.held_events < len(events):
        raise ValueError(f"held_events must be between 0 and the {len(events)} training events")
    pair_settings = {"state_dim": events[0]["state"].shape[-1], **{key: getattr(args, key) for key in (
        "width", "state_width", "n_networks")}}
    torch.manual_seed(args.seed)
    pair_head = PairVertexHead(conventional.vertex_fit, **pair_settings).to(args.device)
    finder = {"min_pt": args.finder_min_pt, "max_d0": args.finder_max_d0, "error_scale": args.finder_error_scale,
              "plain_fit": True}
    find_pv = vertex_finder(args.detector, **finder, device=args.device)

    def pairs(some):
        return event_pairs(find_pv, pair_head, tracks_loader(stored_tracks(some, fitted_line, beam), beam, args.vertex_batch_size))
    rows = pair_loader(pair_head, pairs(events[:-args.held_events]), args.pair_batch_size, args.seed)
    held = StoredPairs(pairs(events[-args.held_events:]), args.vertex_batch_size)
    print(f"{len(events) - args.held_events} training events with {len(rows.sampler.sampler)} pairs, {args.held_events} held out", flush=True)
    folder = os.path.join(args.out_dir, "pair_head")
    train(pair_head, rows, held, pair_batch_losses, functools.partial(pair_validation, fakes_per_real=args.fakes_per_real),
          {**settings, "pair_head": pair_settings, "finder": finder}, folder)
    records, text = pair_records(pair_head, list(pairs(val_events))), []
    for (name, record), cut in zip(records.items(), pair_head.cuts.tolist(), strict=True):
        np.savez(os.path.join(folder, f"record_{name}.npz"), **record)
        text += [f"== validation events, list of {name}, cut {cut:.3g} from {args.held_events} held-out training events",
                 *vertex_summary(record, "particle head", "particle head")]
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))
    return records


if __name__ == "__main__":
    main(make_parser().parse_args())
