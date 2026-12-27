#!/usr/bin/env python3
"""
Train ParticleHead (vertexing/particlehead.py) on a frozen backbone's stored features (scripts/cache_features.py): no backbone,
ACTS or vertex fit. Run from train/downstream:

    python train_particle_head.py --yaml_config <model file> --config <name> --feature_cache <folder> \\
        --feature_cache_val <folder> --codes_root <data with particle codes> --detector <detector file> --out_dir <folder>

Kind: a downstream test; with --no_backbone the same head from the hits' coordinates alone, to compare with. Takes the two
caches; writes to --out_dir what particle_trainer.train does.
"""
import argparse
import functools
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))        # fm4npp

from particle_cached_dataset import ParticleCachedDataset, collate
from particle_trainer import particle_batch_losses, particle_validation, train
from torch.utils.data import DataLoader, RandomSampler
from vertexing.particlehead import ParticleHead
from vertexing.particlescores import particle_summary


def add_data_arguments(parser, training=True):
    """The options make_loader needs; training False: those of the validation events only."""
    add = parser.add_argument
    if training:
        add("--feature_cache", required=True, help="training events' feature cache")
        add("--data_root", default=None, help="the data --feature_cache was made from (default: the folder it names)")
        add("--eventnumber", type=int, default=None, help="training events, the first ones (default: all of the cache)")
    add("--feature_cache_val", required=True, help="validation (test split) events' feature cache")
    add("--codes_root", required=True, help="the copy of the data with the particles' codes (pid, mid)")
    add("--detector", required=True, help="detector file: its field and beam line define the true lines")
    add("--yaml_config", default="../../scripts/configs/mamba_tracking.yaml", help="model file with the data's preprocessing")
    add("--config", default=None, help="its block (default: the cache's)")
    add("--data_root_val", default=None, help="the data --feature_cache_val was made from (default: the folder it names)")
    add("--val_events", type=int, default=None, help="validation events, the first ones (default: all of the cache)")
    add("--truth_radius", type=float, default=1.0, help="cm from the beam line within which particles start at a primary vertex")
    add("--seed", type=int, default=42)
    add("--num_workers", type=int, default=8, help="processes that read the events")
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def make_parser():
    parser = argparse.ArgumentParser(description="Train the particle head on stored backbone features")
    add_data_arguments(parser)
    add = parser.add_argument
    add("--out_dir", required=True, help="folder for the log, checkpoint and record: new, or with --resume")
    add("--resume", action="store_true", help="go on with the interrupted training in --out_dir, with the same options")
    add("--no_backbone", action="store_true", help="from the hits' coordinates alone; the features are not read")
    add("--use_points", action="store_true", help="the hits' coordinates besides the features")
    add("--track_finder", default=None, help="checkpoint of a trained track finder to start from (default: random weights)")
    add("--epochs", type=int, default=30)
    add("--batch_size", type=int, default=16, help="events per step")
    add("--max_lr", type=float, default=3e-4, help="highest learning rate")
    add("--warmup_epochs", type=int, default=3, help="epochs up to --max_lr")
    add("--weight_decay", type=float, default=1e-4)
    add("--clip_norm", type=float, default=1.0, help="largest gradient norm")
    add("--dropout", type=float, default=0.0)
    add("--full_val_every", type=int, default=10, help="epochs between validations on all events")
    add("--quick_val_events", type=int, default=500, help="events of the other epochs' validation")
    return parser


def live_events(args, data_root, split, n_events):
    """The first n_events of data_root as the cache tool read them (TPCBatchDataset), with their truth."""
    from fm4npp.datasets.dataset import TPCBatchDataset
    from fm4npp.utils import YParams
    if not os.path.isdir(os.path.join(data_root, f"features_{split}")):           # RaggedMmap would create it
        raise FileNotFoundError(f"{data_root} has no features_{split}")
    p = YParams(os.path.abspath(args.yaml_config), args.config)
    return TPCBatchDataset(
        data_root=data_root, version=p.data_version, split=split, group_size=p.group_size, normalize=True, limit_data=True,
        limit_size=n_events, nleave=p.nleave, order=p.order, num_pred_points=p.klen, len_chunk=p.len_chunk, chunk_training=False,
        bin_dir=p.stat_dir, return_dict=False, return_reg=True, voxelize=p.voxelize, space_filling_order=p.space_filling_order,
        space_filling_curve=p.space_filling_curve, train=split == "pretrain")


def read_meta(cache):
    """A feature cache's description."""
    with open(os.path.join(cache, "cache_meta.json")) as f:
        return json.load(f)


def make_loader(args, cache, data_root, split, wanted, features=True, first=0, mother_codes=True):
    """
    The loader of wanted events (None: all) of a cache from event first on, with their truth, training events ("pretrain") shuffled
    by --seed. mother_codes: ParticleCachedDataset's.
    """
    import yaml
    with open(args.detector) as f:
        detector = yaml.safe_load(f)
    meta = read_meta(cache)
    args.config = args.config or meta["config"]
    n_events = wanted or meta["n_events"] - first
    dataset = ParticleCachedDataset(
        cache, live_events(args, data_root or meta["data_root"], split, first + n_events), args.codes_root, split,
        {"bz": detector["field"]["bz_tesla"], "beam": tuple(detector["beam_position_cm"]), "truth_radius": args.truth_radius},
        features=features, first=first, mother_codes=mother_codes)
    if first < 0 or not 0 < n_events <= len(dataset):
        raise ValueError(f"{cache} and its data hold {len(dataset)} events from event {first} on, not the {n_events} asked for")
    dataset.load(args.num_workers)
    generator = lambda: torch.Generator().manual_seed(args.seed)  # noqa: E731
    # the sampler's own generator: train can resume the order (starting the workers draws from the loader's)
    return DataLoader(dataset, args.batch_size, sampler=RandomSampler(dataset, generator=generator()) if split == "pretrain" else None,
                      num_workers=args.num_workers, collate_fn=collate, generator=generator(),
                      persistent_workers=split == "pretrain" and args.num_workers > 0)


def make_loaders(args, features=True):
    """The training and validation loaders (features False: without the backbone's), and the training cache's description."""
    metas = [read_meta(cache) for cache in (args.feature_cache, args.feature_cache_val)]
    if different := [key for key in ("checkpoint", "embed_dim", "layer_weights") if metas[0].get(key) != metas[1].get(key)]:
        raise ValueError(f"the training and validation caches differ in {', '.join(different)}")
    args.config = args.config or metas[0]["config"]
    return (make_loader(args, args.feature_cache, args.data_root, "pretrain", args.eventnumber, features),
            make_loader(args, args.feature_cache_val, args.data_root_val, "test", args.val_events, features), metas[0])


def head_settings(args, dataset):
    """ParticleHead's arguments for a ParticleCachedDataset's features."""
    cache = dataset.events.cache
    return {"input_dim": cache.embed_dim, "num_feature_layers": 1 if args.no_backbone else cache.stored_layers,
            "use_points": args.use_points, "dropout": args.dropout}


def make_head(args, dataset):
    """A new ParticleHead for dataset, its weights from --seed, or from --track_finder."""
    torch.manual_seed(args.seed)
    head = ParticleHead(**head_settings(args, dataset))
    if args.track_finder:
        new = head.load_track_finder(args.track_finder, dataset.events.cache.layer_weights)
        print(f"started from {args.track_finder}; new: {', '.join(new)}")
    return head.to(args.device)


def main(args):
    """Trains with make_parser's options; returns the last epoch's row of the log."""
    if args.no_backbone and (args.track_finder or args.use_points):
        raise ValueError("no_backbone goes with neither track_finder (trained on the features) nor use_points")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    training, validation, cache = make_loaders(args, features=not args.no_backbone)
    head = make_head(args, training.dataset)
    print(f"{len(training.dataset)} training and {len(validation.dataset)} validation events, "
          f"{sum(p.numel() for p in head.parameters())} parameters")
    pretrain = not args.no_backbone
    row = train(head, training, validation, functools.partial(particle_batch_losses, pretrain=pretrain),
                functools.partial(particle_validation, pretrain=pretrain),
                {**{key: value for key, value in vars(args).items() if key != "resume"}, "head": head_settings(args, training.dataset), "cache": cache}, args.out_dir,
                resume=args.resume)
    with np.load(os.path.join(args.out_dir, "record.npz")) as record:
        print("\n".join(particle_summary(dict(record))))
    return row


if __name__ == "__main__":
    main(make_parser().parse_args())
