#!/usr/bin/env python3
"""
Train TrackVertexHead (vertexing/trackvertexhead.py) on the tracks of a trained, frozen ParticleHead with FittedLine's lines; without
--fitted_line, FittedLine is trained first. Run from train/downstream:

    python train_track_vertex.py --particle_head <checkpoint> --feature_cache <folder> --feature_cache_val <folder> \\
        --codes_root <data with particle codes> --detector <detector file> --out_dir <folder>

Kind: reconstruction. Takes the caches the particle head was trained with; writes to --out_dir/vertex_head, and
--out_dir/fitted_line where it is trained, what particle_trainer.train does. The tracks are kept in memory, not on disk.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))        # fm4npp

from particle_trainer import train
from score_vertices import load_head
from track_vertex_trainer import (
    add_track_arguments,
    make_tracks,
    stored_tracks,
    tracks_loader,
    vertex_batch_losses,
    vertex_validation,
)
from train_particle_head import add_data_arguments
from vertexing.particlescores import vertex_summary
from vertexing.trackvertexhead import TrackVertexHead


def make_parser():
    parser = argparse.ArgumentParser(description="Train the vertex head on a frozen particle head's tracks")
    add_data_arguments(parser)
    add_track_arguments(parser)
    add = parser.add_argument
    add("--epochs", type=int, default=30, help="the vertex head's epochs")
    add("--vertex_batch_size", type=int, default=32, help="events per step of the vertex head")
    add("--max_lr", type=float, default=1e-3, help="the vertex head's highest learning rate")
    add("--warmup_epochs", type=int, default=1, help="the vertex head's epochs up to --max_lr")
    add("--weight_decay", type=float, default=1e-4)
    add("--embed_dim", type=int, default=128, help="the vertex head's width")
    add("--num_layers", type=int, default=3, help="its refinement layers")
    add("--n_slots", type=int, default=40, help="most vertices of an event")
    add("--dropout", type=float, default=0.0)
    add("--no_states", action="store_true", help="the vertex head sees the tracks' lines only, not the particle head's states")
    add("--full_val_every", type=int, default=10, help="the vertex head's epochs between validations on all events")
    add("--quick_val_events", type=int, default=500, help="events of the other epochs' validation")
    return parser


def main(args):
    """Trains with make_parser's options; returns the vertex head's last row of the log."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    # only the vertex fit and the detector's hit errors and beam line are used: no field map, no ACTS
    conventional = load_head(args.detector, field_map=None)
    detector, beam = conventional.tracks.detector, conventional.tracks.detector.beam_position
    fitted_line, events, val_events, settings = make_tracks(args, detector)
    torch.manual_seed(args.seed)
    vertex_settings = {key: getattr(args, key) for key in ("embed_dim", "num_layers", "n_slots", "dropout")}
    vertex_settings["state_dim"] = 0 if args.no_states else events[0]["state"].shape[-1]
    vertex_head = TrackVertexHead(conventional.vertex_fit, **vertex_settings).to(args.device)
    loaders = [tracks_loader(stored_tracks(some, fitted_line, beam), beam, args.vertex_batch_size, seed)
               for some, seed in ((events, args.seed), (val_events, None))]
    folder = os.path.join(args.out_dir, "vertex_head")
    row = train(vertex_head, *loaders, vertex_batch_losses, vertex_validation,
                {**settings, "vertex_head": vertex_settings}, folder)
    with np.load(os.path.join(folder, "record.npz")) as record:
        print("\n".join(vertex_summary(dict(record), "particle head", "particle head")))
    return row


if __name__ == "__main__":
    main(make_parser().parse_args())
