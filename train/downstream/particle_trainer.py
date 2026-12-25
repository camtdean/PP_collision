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


def train(head, train_loader, val_loader, batch_losses, make_record, settings, out_dir):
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
            checkpoint.pt (state_dict, settings, epoch).

    Returns the last epoch's row of the log, a dict.
    """
    os.makedirs(out_dir, exist_ok=True)
    checkpoint, log = (os.path.join(out_dir, name) for name in ("checkpoint.pt", "log.tsv"))
    if os.path.exists(log):
        raise FileExistsError(f"{log} exists: choose another folder")
    with open(os.path.join(out_dir, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["max_lr"], weight_decay=settings["weight_decay"])
    warmup, steps = (settings[key] * len(train_loader) for key in ("warmup_epochs", "epochs"))
    schedule = LambdaLR(optimizer, lambda step: (step + 1) / warmup if step < warmup
                        else (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))) / 2)
    for epoch in range(settings["epochs"]):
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
                      f"{', '.join(key for key, value in terms.items() if not torch.isfinite(value)) or 'none'}", flush=True)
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
            torch.save({"state_dict": head.state_dict(), "settings": settings, "epoch": epoch}, checkpoint + ".part")
            os.replace(checkpoint + ".part", checkpoint)            # an interruption leaves the old one whole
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
