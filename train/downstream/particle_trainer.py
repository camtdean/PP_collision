"""
particle_trainer.py: a training loop for any head on stored events (train), and what it needs for ParticleHead: the loss of a
batch, the validation, and loading a checkpoint.

Kind: the training of the particle head's downstream test. Takes loaders of particle_cached_dataset.collate's batches; gives a
folder with the log, the settings, one checkpoint and the validation record (particlescores.particle_record).
"""
import itertools
import json
import math
import os
import time

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from vertexing.particlehead import ParticleHead
from vertexing.particleloss import PARTICLE_WEIGHTS, particle_losses
from vertexing.particlescores import particle_record


def _save(value, path):
    """torch.save, an interruption leaves the old file whole."""
    torch.save(value, path + ".part")
    os.replace(path + ".part", path)


def train(head, train_loader, val_loader, batch_losses, make_record, settings, out_dir, resume=False):
    """
    Trains head with AdamW: the gradient norm clipped, a step with a non-finite gradient skipped, counted and printed; the learning rate
    rises linearly over the warmup, then falls as a cosine to 0 at the last step.

    Args:
        train_loader, val_loader: DataLoaders; val_loader in the stored order.
        batch_losses: (head, batch) -> the loss, and its terms {name: tensor} for the log.
        make_record: (head, batches) -> the validation record {name: array}, and numbers {name: float} for the log.
        settings: epochs, max_lr, warmup_epochs, weight_decay, clip_norm (largest gradient norm), full_val_every (epochs between
            validations on all events; the last epoch's is one), quick_val_events (the first ones, in whole batches: the other
            epochs' validation); anything else in it is only stored.
        out_dir: gets settings.json, log.tsv (a row per epoch), and at each full validation, overwritten, record.npz and
            checkpoint.pt (state_dict, settings, epoch); until the training ends also resume.pt, its state after the last
            epoch (-1: at the start).
        resume: go on after the last whole epoch of an interrupted training in out_dir, which must have the same settings; a new
            training if out_dir has none. The same result as without the interruption if train_loader's sampler has a generator
            of its own.

    Returns the last epoch's row of the log, a dict.
    """
    os.makedirs(out_dir, exist_ok=True)
    checkpoint, log, state = (os.path.join(out_dir, name) for name in ("checkpoint.pt", "log.tsv", "resume.pt"))
    saved = torch.load(state, map_location="cpu", weights_only=True) if resume and os.path.exists(state) else None
    if saved is None and os.path.exists(log):
        raise FileExistsError(f"{log} exists" + (" without a resume.pt: that training has ended" if resume else ": choose another folder"))
    if saved and saved["settings"] != settings:
        raise ValueError(f"the training in {out_dir} has other settings: " + ", ".join(sorted(
            key for key in saved["settings"].keys() | settings.keys() if saved["settings"].get(key) != settings.get(key))))
    with open(os.path.join(out_dir, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["max_lr"], weight_decay=settings["weight_decay"])
    warmup, steps = (settings[key] * len(train_loader) for key in ("warmup_epochs", "epochs"))
    schedule = LambdaLR(optimizer, lambda step: (step + 1) / warmup if step < warmup
                        else (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))) / 2)
    shuffle = getattr(getattr(train_loader, "sampler", None), "generator", None)

    def save_state(epoch):
        _save({"state_dict": head.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
               "random": torch.get_rng_state(), "random_cuda": torch.cuda.get_rng_state_all(),
               "shuffle": None if shuffle is None else shuffle.get_state(), "settings": settings, "epoch": epoch}, state)
    if saved:
        head.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        torch.set_rng_state(saved["random"])
        torch.cuda.set_rng_state_all(saved["random_cuda"])
        if shuffle is not None:
            shuffle.set_state(saved["shuffle"])
        if os.path.exists(log):                                 # an epoch logged but not saved is done again
            with open(log) as f, open(log + ".part", "w") as kept:
                kept.writelines(f.readlines()[:saved["epoch"] + 2 if saved["epoch"] >= 0 else 0])
            os.replace(log + ".part", log)                      # an interruption leaves the old one whole
        print(f"resumed after epoch {saved['epoch']}" if saved["epoch"] >= 0 else "resumed from the start", flush=True)
    else:
        save_state(-1)
    for epoch in range(saved["epoch"] + 1 if saved else 0, settings["epochs"]):
        start, sums, skipped = time.time(), [], 0
        head.train()
        for batch in train_loader:
            loss, terms = batch_losses(head, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(head.parameters(), settings["clip_norm"])):
                optimizer.step()
            else:
                skipped += 1
                print(f"epoch {epoch}, step {len(sums)} skipped: the gradient is not finite; loss terms not finite: "
                      f"{', '.join(key for key, value in terms.items() if not torch.isfinite(value).all()) or 'none'}", flush=True)
            rate = schedule.get_last_lr()[0]
            schedule.step()
            sums.append({"loss": loss.detach(), **terms})
        if skipped == len(sums):
            raise RuntimeError(f"no step of epoch {epoch} had a finite gradient")
        trained = time.time()
        full = (epoch + 1) % settings["full_val_every"] == 0 or epoch == settings["epochs"] - 1
        head.eval()
        with torch.no_grad():
            record, numbers = make_record(head, val_loader if full else itertools.islice(
                val_loader, math.ceil(settings["quick_val_events"] / val_loader.batch_size)))
        row = {"epoch": epoch, "lr": rate, **{key: torch.stack([s[key] for s in sums]).nanmean().item() for key in sums[0]},
               "skipped": skipped, **numbers, "train_seconds": trained - start, "val_seconds": time.time() - trained}
        with open(log, "a") as f:
            f.write(("\t".join(row) + "\n" if epoch == 0 else "") + "\t".join(f"{value:.6g}" for value in row.values()) + "\n")
        print(", ".join(f"{key} {value:.4g}" for key, value in row.items()), flush=True)
        if full:
            np.savez(os.path.join(out_dir, "record.npz"), **record)
            _save({"state_dict": head.state_dict(), "settings": settings, "epoch": epoch}, checkpoint)
        if epoch < settings["epochs"] - 1:
            save_state(epoch)
        else:
            os.remove(state)
    return row


def _outputs(head, batch, pretrain):
    """ParticleHead's output on a batch, with the batch's truths (tensors) and mask, on the head's device."""
    device = next(head.parameters()).device
    points, mask, features, truths = batch
    truths = [{key: torch.as_tensor(value, device=device) for key, value in t.items()} for t in truths]
    mask = mask.to(device)
    return head(points.to(device), features.to(device).float() if pretrain else None, mask, pretrain), truths, mask


def _loss(out, truths, mask):
    """PARTICLE_WEIGHTS over particle_losses' terms, summed over the output and its aux_list; the output's own terms."""
    terms = [particle_losses(o, truths, mask)[0] for o in (out, *out["aux_list"])]
    return sum(weight * t[key] for t in terms for key, weight in PARTICLE_WEIGHTS.items()), {
        key: value.detach() for key, value in terms[0].items()}


def particle_batch_losses(head, batch, pretrain=True):
    """train's batch_losses for ParticleHead; pretrain False: without the backbone's features."""
    return _loss(*_outputs(head, batch, pretrain))


@torch.no_grad()
def particle_validation(head, batches, pretrain=True):
    """train's make_record for ParticleHead: particle_record of all batches; for the log its shares and the loss."""
    records, losses, n_events = [], [], 0
    for batch in batches:
        out, truths, mask = _outputs(head, batch, pretrain)
        losses.append(_loss(out, truths, mask)[0].item())
        records.append(particle_record(out, truths, mask, first_event=n_events))
        n_events += len(truths)
    record = {key: np.concatenate([r[key] for r in records]) for key in records[0]}
    z0_error = np.abs(record["z0_residual"][record["from_pv"] & record["found"]])
    return record, {
        "val_events": n_events, "val_loss": float(np.mean(losses)),
        "val_found": float(record["found"].mean()) if len(record["found"]) else math.nan,
        "val_purity": float(1 - record["n_fake"].sum() / max(record["n_slots"].sum(), 1)),
        "val_pv_z0_median": float(np.median(z0_error)) if len(z0_error) else math.nan}


def load_particle_head(path, device="cpu"):
    """The ParticleHead of a checkpoint, for evaluation, and the settings it was trained with."""
    saved = torch.load(path, map_location=device, weights_only=True)
    head = ParticleHead(**saved["settings"]["head"]).to(device).eval()
    head.load_state_dict(saved["state_dict"])
    return head, saved["settings"]
