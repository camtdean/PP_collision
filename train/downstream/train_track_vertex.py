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

from particle_trainer import load_particle_head, train
from score_vertices import load_head
from track_vertex_trainer import (
    line_batch_losses,
    line_loader,
    line_validation,
    load_fitted_line,
    store_events,
    stored_tracks,
    tracks_loader,
    vertex_batch_losses,
    vertex_validation,
)
from train_particle_head import add_data_arguments, make_loaders
from vertexing.fittedline import FittedLine
from vertexing.particlescores import vertex_summary
from vertexing.trackvertexhead import TrackVertexHead


def make_parser():
    parser = argparse.ArgumentParser(description="Train the vertex head on a frozen particle head's tracks")
    add_data_arguments(parser)
    add = parser.add_argument
    add("--particle_head", required=True, help="the trained particle head's checkpoint")
    add("--fitted_line", default=None, help="its trained FittedLine's checkpoint (default: trained here)")
    add("--out_dir", required=True, help="new folder for the logs, checkpoints and records")
    add("--batch_size", type=int, default=16, help="events per batch of the frozen particle head")
    add("--line_epochs", type=int, default=25, help="FittedLine's epochs")
    add("--line_batch_size", type=int, default=4096, help="tracks per step of FittedLine")
    add("--line_max_lr", type=float, default=1e-3, help="FittedLine's highest learning rate")
    add("--line_weight_decay", type=float, default=1e-2)
    add("--epochs", type=int, default=30, help="the vertex head's epochs")
    add("--vertex_batch_size", type=int, default=32, help="events per step of the vertex head")
    add("--max_lr", type=float, default=1e-3, help="the vertex head's highest learning rate")
    add("--warmup_epochs", type=int, default=1, help="the vertex head's epochs up to --max_lr")
    add("--weight_decay", type=float, default=1e-4)
    add("--clip_norm", type=float, default=1.0, help="largest gradient norm, of both")
    add("--embed_dim", type=int, default=128, help="the vertex head's width")
    add("--num_layers", type=int, default=3, help="its refinement layers")
    add("--n_slots", type=int, default=40, help="most vertices of an event")
    add("--dropout", type=float, default=0.0)
    add("--full_val_every", type=int, default=10, help="the vertex head's epochs between validations on all events")
    add("--quick_val_events", type=int, default=500, help="events of the other epochs' validation")
    return parser


def frozen_particle_head(path, cache, device):
    """The particle head of a checkpoint, frozen; ValueError if cache (cache_meta.json's) holds other features than it was trained on."""
    head, settings = load_particle_head(path, device)
    if settings.get("no_backbone"):
        raise ValueError(f"{path} was trained without the backbone's features")
    if different := [key for key in ("checkpoint", "layer_weights") if settings["cache"].get(key) != cache.get(key)]:
        raise ValueError(f"the feature cache is not of the kind {path} was trained on: another {', '.join(different)}")
    return head.requires_grad_(False)


def main(args):
    """Trains with make_parser's options; returns the vertex head's last row of the log."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    args.particle_head = os.path.abspath(args.particle_head)
    if os.path.exists(args.out_dir):
        raise FileExistsError(f"{args.out_dir} exists: choose another folder")
    # only the vertex fit and the detector's hit errors and beam line are used: no field map, no ACTS
    conventional = load_head(args.detector, field_map=None)
    detector, beam = conventional.tracks.detector, conventional.tracks.detector.beam_position
    training, validation, cache = make_loaders(args)
    head = frozen_particle_head(args.particle_head, cache, args.device)
    line_settings = {"state_dim": head.prototype_embed.weight.shape[1]}
    torch.manual_seed(args.seed)
    fitted_line = (FittedLine(detector, **line_settings).to(args.device) if args.fitted_line is None
                   else load_fitted_line(args.fitted_line, detector, args.particle_head, args.device))
    events, val_events = (store_events(head, fitted_line, loader, detector.Bz) for loader in (training, validation))
    print(f"{len(events)} training and {len(val_events)} validation events, {sum(len(e['own']) for e in events)} training tracks", flush=True)
    settings = {**vars(args), "cache": cache}
    if args.fitted_line is None:
        folder = os.path.join(args.out_dir, "fitted_line")
        train(fitted_line, line_loader(events, args.line_batch_size, args.device, args.seed),
              line_loader(val_events, args.line_batch_size, args.device), line_batch_losses, line_validation,
              {**settings, "line": line_settings, "epochs": args.line_epochs, "max_lr": args.line_max_lr, "warmup_epochs": 0,
               "weight_decay": args.line_weight_decay, "full_val_every": 1}, folder)
        args.fitted_line = os.path.join(folder, "checkpoint.pt")
    args.fitted_line = os.path.abspath(args.fitted_line)
    torch.manual_seed(args.seed)
    vertex_settings = {key: getattr(args, key) for key in ("embed_dim", "num_layers", "n_slots", "dropout")}
    vertex_head = TrackVertexHead(conventional.vertex_fit, **vertex_settings).to(args.device)
    loaders = [tracks_loader(stored_tracks(some, fitted_line, beam), beam, args.vertex_batch_size, seed)
               for some, seed in ((events, args.seed), (val_events, None))]
    folder = os.path.join(args.out_dir, "vertex_head")
    row = train(vertex_head, *loaders, vertex_batch_losses, vertex_validation,
                {**settings, "fitted_line": args.fitted_line, "vertex_head": vertex_settings, "source": "particle head"}, folder)
    with np.load(os.path.join(folder, "record.npz")) as record:
        print("\n".join(vertex_summary(dict(record), "particle head", "particle head")))
    return row


if __name__ == "__main__":
    main(make_parser().parse_args())
