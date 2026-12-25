#!/usr/bin/env python3
"""
Train HybridVertexHead's track scorer (vertexing/trackscorer.py) on exported tracks (export_vertex_tracks.py): no backbone,
track finder or ACTS. Run from train/downstream:

    python train_track_scorer.py --train <folder> [<folder> ...] --val <folder> --detector <detector file> \\
        --kind attention [--features] --out <folder>

Each epoch: the losses of trackloss.py on the training events, varied (variation.py's vary_tracks), then the share S of the
first --val_events validation events whose PV is within 0.25 cm in z, through the full vertex finder. Writes to --out
<name>_best.pt (highest S), <name>_last.pt (every epoch, to --resume) and <name>.log, with name
scorer_<kind>[_features]_n<events>_seed<seed>. Judge the result with score_vertices.py, on events used for neither.
"""
import argparse
import math
import os
import time

import torch
from score_vertices import check_detector, load_head, score_export, vertex_settings
from vertexing.scores import paired, pull_spread, score, summary
from vertexing.trackexport import TrackExport, check_fingerprint, shared_events
from vertexing.trackloss import track_losses
from vertexing.variation import vary_tracks

LOSSES = ("pv_label", "track_z", "vertex_z")
LOG = ("epoch", "lr", "loss", *LOSSES, "pull_track_z", "skipped", "val_S", "val_S_error", "val_PV_z_pull", "val_SV_real",
       "val_SV_fake", "seconds")


class Schedule:
    """
    The learning rate per epoch: linear warmup over warmup_epochs, then a cosine from max_lr to min_lr at the last of
    epochs. After patience epochs without a better score (counted from epoch early_stop_warmup) it anneals to min_lr over
    anneal_epochs epochs instead, then training stops. state: a dict to save and restore.
    """
    def __init__(self, max_lr, min_lr, epochs, warmup_epochs, patience, early_stop_warmup, anneal_epochs):
        self.max_lr, self.min_lr, self.epochs, self.warmup_epochs = max_lr, min_lr, epochs, warmup_epochs
        self.patience, self.early_stop_warmup, self.anneal_epochs = patience, early_stop_warmup, anneal_epochs
        self.state = {"stagnation": 0, "anneal_after": None, "anneal_from": None, "stopped": False}

    def rate(self, epoch):
        """The learning rate of an epoch."""
        cosine = lambda start, done: self.min_lr + (start - self.min_lr) * (1 + math.cos(math.pi * done)) / 2  # noqa: E731
        if self.state["anneal_after"] is not None:
            return cosine(self.state["anneal_from"], (epoch - self.state["anneal_after"]) / self.anneal_epochs)
        if epoch < self.warmup_epochs:
            return self.min_lr + (self.max_lr - self.min_lr) * (epoch + 1) / self.warmup_epochs
        return cosine(self.max_lr, (epoch - self.warmup_epochs) / max(1, self.epochs - 1 - self.warmup_epochs))

    def end_of_epoch(self, epoch, better):
        """Counts an epoch, better or not than all before; returns whether training stops."""
        state = self.state
        if state["anneal_after"] is not None:
            state["stopped"] = epoch - state["anneal_after"] >= self.anneal_epochs
        else:
            state["stagnation"] = 0 if better else state["stagnation"] + (epoch >= self.early_stop_warmup)
            if state["stagnation"] >= self.patience:
                state.update(anneal_from=self.rate(epoch), stopped=self.anneal_epochs == 0)
                state["anneal_after"] = epoch
        return state["stopped"]


def make_parser():
    parser = argparse.ArgumentParser(description="Train HybridVertexHead's track scorer on exported tracks")
    add = parser.add_argument
    add("--train", required=True, nargs="+", help="training export folder(s), in order")
    add("--val", required=True, nargs="+", help="validation export folder(s): they choose the best epoch")
    add("--detector", required=True, help="the detector file the exports were made with")
    add("--out", required=True, help="folder for the checkpoints and the log")
    add("--kind", required=True, choices=["small", "attention"], help="small: the score alone, each track on its own; "
        "attention: the score and the z0 error factor, from all of an event's tracks")
    add("--features", action="store_true", help="use the backbone's features (attention)")
    for name in ("width", "layers", "heads"):
        add(f"--{name}", type=int, default=None, help=f"the attention stack's {name} (default: TrackScorer's)")
    add("--p_start", type=float, default=None, help="the score every track starts with (default: TrackScorer's)")
    add("--k_limit", type=float, default=None, help="largest z0 error factor, and 1 / smallest (default: TrackScorer's)")
    add("--beam_spot", action="store_true", help="constrain the primary vertices to the detector file's beam spot")
    add("--train_events", type=int, default=None, help="training events, the first ones (default: all)")
    add("--val_events", type=int, default=2000, help="validation events, the first ones")
    add("--epochs", type=int, default=60)
    add("--batch_size", type=int, default=256, help="events per step")
    add("--max_lr", type=float, default=1e-3, help="highest learning rate")
    add("--min_lr", type=float, default=1e-5, help="lowest learning rate")
    add("--warmup_epochs", type=int, default=3, help="epochs up to --max_lr")
    add("--patience", type=int, default=15, help="epochs without a better S before the learning rate is annealed")
    add("--early_stop_warmup", type=int, default=20, help="first epoch that counts for --patience")
    add("--anneal_epochs", type=int, default=20, help="epochs of the anneal, after which training stops")
    add("--weight_decay", type=float, default=1e-4)
    add("--clip_norm", type=float, default=1.0, help="largest gradient norm")
    add("--dof", type=float, default=4.0, help="degrees of freedom of the z losses: lower ones count far residuals less")
    for name in LOSSES:
        add(f"--{name}_weight", type=float, default=1.0, help=f"weight of the {name} loss (trackloss.track_losses)")
    add("--no_variation", action="store_true", help="train on the events as they are")
    add("--vary_true_error_ratio", type=float, default=0.71, help="variation: true / stated d0 and z0 errors of the exported "
        "tracks, for the smearing (0.71: measured on simulation at track_error_scale 2.5)")
    add("--vary_resolution", type=float, default=1.5, help="variation: errors up to this times larger, the tracks smeared to match")
    add("--vary_misstatement", type=float, default=0.1, help="variation: stated errors wrong by up to this share")
    add("--vary_beam", type=float, default=0.02, help="variation: beam moved by up to this in x and y, cm")
    add("--vary_drop", type=float, default=0.1, help="variation: share of the tracks lost")
    add("--seed", type=int, default=42)
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add("--resume", action="store_true", help="continue from <name>_last.pt, with the same options")
    return parser


def load_exports(args):
    """The training and validation events (TrackExport) on the device; ValueError when they do not suit."""
    training = TrackExport(args.train, last=args.train_events, features=args.features)
    validation = TrackExport(args.val, last=args.val_events, features=args.features)
    for export in (training, validation):
        check_detector(export, args.detector)
        if not export.has_truth:
            raise ValueError("training and validation need exports with truth")
        if args.features and not export.feature_dim:
            raise ValueError("--features needs exports with features")
    check_fingerprint(training.fingerprint, validation.fingerprint, ignore=("split", "data_root", "dataset_events", "events"))
    if shared := shared_events(training.ranges, validation.ranges):
        raise ValueError(f"{shared} events are in the training and the validation exports")
    return training.to(args.device), validation.to(args.device)


def train_epoch(head, optimizer, export, args, epoch):
    """One pass over the training events in random order; the mean of each loss term, and the skipped steps."""
    # each epoch has its own random numbers: a resumed run repeats an uninterrupted one
    order = torch.randperm(len(export), generator=torch.Generator().manual_seed(args.seed * 100003 + epoch))
    generator = torch.Generator(args.device).manual_seed(args.seed * 100003 + epoch)
    weights = {name: getattr(args, name + "_weight") for name in LOSSES}
    totals, skipped = [], 0
    for events in order.split(args.batch_size):
        _, inputs, features, truth = export.batch(events)
        if not args.no_variation:
            inputs, truth = vary_tracks(inputs, truth, generator, args.vary_true_error_ratio, args.vary_resolution,
                                        args.vary_misstatement, args.vary_beam, args.vary_drop)
        loss, terms = track_losses(head, head.apply_scorer(inputs, features), truth, weights, args.dof)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.scorer.parameters(), args.clip_norm)
        if torch.isfinite(norm):
            optimizer.step()
        else:
            skipped += 1
        totals.append([loss.item(), *(terms[name] for name in (*LOSSES, "pull_track_z"))])
    if skipped == len(totals):
        raise RuntimeError("no step of this epoch had a finite gradient")
    return dict(zip(("loss", *LOSSES, "pull_track_z"), torch.tensor(totals).nanmean(0).tolist(), strict=True)), skipped


def save(checkpoint, path):
    """torch.save that leaves the old file whole when interrupted."""
    torch.save(checkpoint, path + ".part")
    os.replace(path + ".part", path)


def train(args):
    """
    Trains with make_parser's options. Returns the paths best, last and log, best_score, and untrained_score, the
    validation S without a scorer.
    """
    torch.backends.cuda.matmul.allow_tf32 = False               # full fp32
    training, validation = load_exports(args)
    chosen = {key: value for key in ("width", "layers", "heads", "p_start", "k_limit") if (value := getattr(args, key)) is not None}
    torch.manual_seed(args.seed)
    head = load_head(args.detector, {"kind": args.kind, "feature_dim": training.feature_dim, **chosen},
                     beam_spot=args.beam_spot).to(args.device)
    optimizer = torch.optim.AdamW(head.scorer.parameters(), lr=args.max_lr, weight_decay=args.weight_decay)
    schedule = Schedule(args.max_lr, args.min_lr, args.epochs, args.warmup_epochs, args.patience, args.early_stop_warmup,
                        args.anneal_epochs)

    name = os.path.join(args.out, f"scorer_{args.kind}{'_features' * args.features}_n{len(training)}_seed{args.seed}")
    paths = {"best": name + "_best.pt", "last": name + "_last.pt", "log": name + ".log"}
    options = {key: value for key, value in vars(args).items() if key not in ("resume", "device", "out")}
    first, best = 0, -1.0
    if args.resume:
        saved = torch.load(paths["last"], map_location=args.device, weights_only=True)
        changed = sorted(key for key in options if options[key] != saved["options"].get(key))
        if changed:
            raise ValueError(f"--resume with other options than before: {', '.join(changed)}")
        check_fingerprint(saved["fingerprint"], training.fingerprint)
        head.scorer.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.state, first, best = saved["schedule"], saved["epoch"] + 1, saved["best_score"]
    elif os.path.exists(paths["last"]):
        raise FileExistsError(f"{paths['last']} exists: --resume it, or choose another --out")
    os.makedirs(args.out, exist_ok=True)

    unknown = training.unknown_share()
    print(f"{len(training)} training and {len(validation)} validation events; {100 * unknown:.1f}% of the training tracks "
          f"have no true particle (no label); {sum(p.numel() for p in head.scorer.parameters())} parameters")
    untrained = score_export(load_head(args.detector, beam_spot=args.beam_spot).to(args.device), validation)
    print("without a scorer: " + summary(untrained)[1])
    if not args.resume:
        with open(paths["log"], "w") as f:
            f.write("\t".join(LOG) + "\n")
    for epoch in range(first, args.epochs):
        if schedule.state["stopped"]:
            break
        start, rate = time.time(), schedule.rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = rate
        means, skipped = train_epoch(head, optimizer, training, args, epoch)
        record = score_export(head, validation)
        s, error = map(float, score(record))
        better = s > best
        best = max(best, s)
        stop = schedule.end_of_epoch(epoch, better)
        pv = record["has_pv"]
        row = {"epoch": epoch, "lr": rate, **means, "skipped": skipped, "val_S": s, "val_S_error": error,
               "val_PV_z_pull": pull_spread((record["reco_z"] - record["true_z"])[pv], record["sigma_z"][pv])[0],
               "val_SV_real": int(record["n_sv_real"].sum()), "val_SV_fake": int(record["n_sv_fake"].sum()),
               "seconds": time.time() - start}
        checkpoint = {"scorer": head.scorer.settings(), "state_dict": head.scorer.state_dict(),
                      "fingerprint": training.fingerprint, "head_settings": {"beam_spot": args.beam_spot},
                      "vertex_settings": vertex_settings(args.detector),
                      "ranges": training.ranges + validation.ranges, "epoch": epoch, "val_score": s,
                      "best_score": best, "options": options}
        if better:
            save(checkpoint, paths["best"])
        # the log first: an interruption in between leaves a row that the resumed epoch writes again
        with open(paths["log"], "a") as f:
            f.write("\t".join(f"{row[key]:.6g}" for key in LOG) + "\n")
        save({**checkpoint, "optimizer": optimizer.state_dict(), "schedule": schedule.state}, paths["last"])
        difference, paired_error = paired(untrained, record, lambda r: score(r)[0], samples=200)
        print(f"epoch {epoch}: loss {row['loss']:.4f}, S {100 * s:.2f} +- {100 * error:.2f}% "
              f"({100 * difference:+.2f} +- {100 * paired_error:.2f} to no scorer), PV z pull {row['val_PV_z_pull']:.2f}, "
              f"{row['seconds']:.1f} s{', best' * better}{', last' * stop}", flush=True)
    return {**paths, "best_score": best, "untrained_score": float(score(untrained)[0])}


if __name__ == "__main__":
    result = train(make_parser().parse_args())
    print(f"best validation S {100 * result['best_score']:.2f}% (without a scorer {100 * result['untrained_score']:.2f}%): "
          f"{result['best']}")
