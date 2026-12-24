"""
track_vertex_trainer.py: what particle_trainer.train needs for FittedLine and TrackVertexHead: a frozen particle head's events
stored in memory (store_events), their batches, losses and validations, and loading the checkpoints.

Kind: the training of the reconstruction. Truth is used for training and scores only.

Shapes: B events, T tracks, E the particle head's width.
"""
import math

import numpy as np
import torch
from particle_trainer import _outputs
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler
from vertexing.fittedline import CURVATURE_BZ, FittedLine, curvature_line
from vertexing.particleloss import VERTEX_WEIGHTS, line_residual, matrix_nll, particle_losses, vertex_losses
from vertexing.particlescores import decay_summary, track_particle, vertex_record
from vertexing.scores import concat_records, score
from vertexing.trackformat import Tracks, from_particle_head
from vertexing.trackvertexhead import TrackVertexHead

LINE_UNITS = (1.0, 10.0, 1.0, 1.0, 0.004)       # cm, cm, rad, rad, 1/cm: the units of FittedLine's likelihood
_FITS = ("line", "covariance", "decay_line", "decay_covariance")


@torch.no_grad()
def store_events(head, fitted_line, loader, bz):
    """
    A frozen particle head's tracks and the hits' fits of all of loader's events (particle_cached_dataset.collate's batches), on the
    CPU: a list of dicts, for the tracks with P(real) > 0 and a fit: p_real (T,), state (T, E), fitted_line.fit's line,
    covariance, decay_line, decay_covariance, own (T,) (track_particle), true_line (T, 5) of the particle the track is matched to
    (particle_losses; in curvature; NaN: none); and truth, event_truth's without the hits.

    Args: fitted_line: FittedLine (its fit only); bz: T, the field of the truth's lines.
    """
    events = []
    for batch in loader:
        out, truths, mask = _outputs(head, batch, True)
        fits = [value for fit in fitted_line.fit(batch[0].to(mask.device), out["mask_probs"], mask) for value in fit]
        own, matches = track_particle(out["mask_probs"], truths, mask), particle_losses(out, truths, mask)[1]
        p_real = out["class_probs"][..., 1]
        for b, truth in enumerate(truths):
            slot, particle = (index.to(mask.device) for index in matches[b])
            true_line = torch.full_like(fits[0][b], torch.nan)
            true_line[slot] = curvature_line(truth["line"][particle].double(), bz)
            keep = (p_real[b] > 0) & (torch.isfinite(fits[0][b]).all(-1) | torch.isfinite(fits[2][b]).all(-1))
            events.append({**{key: value[keep].cpu() for key, value in {
                "p_real": p_real[b], "state": out["state"][b], **{k: f[b] for k, f in zip(_FITS, fits, strict=True)}, "own": own[b],
                "true_line": true_line}.items()}, "truth": {key: value.cpu() for key, value in truth.items() if key != "hits"}})
    return events


class _Rows(Dataset):
    """Rows of tensors {name: (n, ...)}, read a whole batch of indices at a time."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(next(iter(self.rows.values())))

    def __getitem__(self, index):
        index = torch.as_tensor(index, device=next(iter(self.rows.values())).device)
        return {key: value[index] for key, value in self.rows.items()}


def line_loader(events, batch_size, device, seed=None):
    """FittedLine's batches of store_events' tracks that have both fits and a true line; shuffled by seed (None: in order)."""
    rows = {key: torch.cat([e[key] for e in events]).to(device) for key in ("state", *_FITS, "true_line")}
    usable = torch.stack([torch.isfinite(value).flatten(1).all(-1) for value in rows.values()]).all(0)
    rows = _Rows({key: value[usable] for key, value in rows.items()})
    order = SequentialSampler(rows) if seed is None else RandomSampler(rows, generator=torch.Generator().manual_seed(seed))
    return DataLoader(rows, batch_size=None, sampler=BatchSampler(order, batch_size, drop_last=False))


def _line_errors(net, batch):
    """FittedLine's PV lines and decay lines of a batch against the true ones: (residual (n, 5), whiten (n, 5, 5)) of each."""
    fits = [batch[key][None] for key in _FITS]
    out = net.lines(batch["state"][None], fits[:2], fits[2:])
    errors = []
    for line, whiten in (("line", "whiten"), ("decay_line", "decay_whiten")):
        good = torch.isfinite(out[line][0]).all(-1)
        errors.append((line_residual(out[line][0][good], batch["true_line"][good]), out[whiten][0][good]))
    return errors


def line_batch_losses(net, batch):
    """train's batch_losses for FittedLine: matrix_nll of the PV line and of the decay line, each the mean over the tracks."""
    terms = {}
    for name, (residual, whiten) in zip(("pv_line_nll", "decay_line_nll"), _line_errors(net, batch), strict=True):
        unit = residual.new_tensor(LINE_UNITS)
        terms[name] = matrix_nll(residual / unit, whiten * unit).sum() / max(len(residual), 1)
    return sum(terms.values()), {key: value.detach() for key, value in terms.items()}


@torch.no_grad()
def line_validation(net, batches):
    """train's make_record for FittedLine: the residuals and pulls (n, 5) of both lines."""
    record, losses = {}, []
    for batch in batches:
        losses.append(line_batch_losses(net, batch)[0].item())
        for name, (residual, whiten) in zip(("pv_line", "decay_line"), _line_errors(net, batch), strict=True):
            record.setdefault(name + "_residual", []).append(residual.cpu().numpy())
            record.setdefault(name + "_pull", []).append((whiten @ residual.unsqueeze(-1)).squeeze(-1).cpu().numpy())
    record = {key: np.concatenate(value) for key, value in record.items()}
    median = lambda values: float(np.median(np.abs(values))) if len(values) else math.nan  # noqa: E731
    return record, {"val_loss": float(np.mean(losses)), "val_pv_line_z0_median": median(record["pv_line_residual"][:, 1]),
                    "val_decay_line_z0_median": median(record["decay_line_residual"][:, 1])}


@torch.no_grad()
def stored_tracks(events, fitted_line, beam, chunk=50_000):
    """
    What tracks_loader takes, from store_events' events and a FittedLine: per event the fields of its Tracks that differ between
    tracks (dict of (T, ...)), own (T,) and truth. beam: the beam line's x, y (cm); chunk: tracks computed at once.
    """
    device = fitted_line.error_start.device
    joined, parts = {key: torch.cat([e[key] for e in events]) for key in ("p_real", "state", *_FITS)}, []
    for first in range(0, len(joined["p_real"]), chunk):
        p_real, state, *fits = (value[first:first + chunk].to(device)[None] for value in joined.values())
        tracks = from_particle_head({"class_probs": torch.stack([1 - p_real, p_real], -1), "mask_probs": None,
                                     **fitted_line.lines(state, fits[:2], fits[2:])}, beam, CURVATURE_BZ)
        parts.append({key: value[0].cpu() for key, value in tracks._asdict().items() if torch.is_tensor(value)})
    n_tracks = [len(e["own"]) for e in events]
    split = {key: torch.cat([part[key] for part in parts]).split(n_tracks) for key in parts[0]} if parts else {}
    return [({key: value[b] for key, value in split.items()}, e["own"], e["truth"]) for b, e in enumerate(events)]


def tracks_loader(stored, beam, batch_size, seed=None):
    """Batches (Tracks, own (B, T) (-1: none), truths) of stored_tracks' events, padded with tracks of P(real) 0; shuffled by seed
    (None: in order)."""
    def collate(items):
        fields, own, truths = zip(*items, strict=True)
        padded = {key: pad_sequence([f[key] for f in fields], batch_first=True) for key in fields[0]}
        return (Tracks(beam=tuple(map(float, beam)), bz=CURVATURE_BZ, source="particle head", **padded),
                pad_sequence(own, batch_first=True, padding_value=-1), list(truths))
    return DataLoader(stored, batch_size, shuffle=seed is not None, collate_fn=collate,
                      generator=None if seed is None else torch.Generator().manual_seed(seed))


def _to(batch, device):
    """tracks_loader's batch on device."""
    tracks, own, truths = batch
    move = lambda value: value.to(device) if torch.is_tensor(value) else value  # noqa: E731
    return Tracks(*map(move, tracks)), own.to(device), [{key: move(value) for key, value in t.items()} for t in truths]


def _vertex_loss(out, tracks, own, truths):
    """VERTEX_WEIGHTS over vertex_losses' terms, summed over the output and its aux_list; the output's own terms."""
    terms = [vertex_losses(o, own, truths, tracks)[0] for o in (out, *out["aux_list"])]
    return sum(weight * t[key] for t in terms for key, weight in VERTEX_WEIGHTS.items()), {
        key: value.detach() for key, value in terms[0].items()}


def vertex_batch_losses(head, batch):
    """train's batch_losses for TrackVertexHead, on tracks_loader's batches."""
    tracks, own, truths = _to(batch, head.position_scale.device)
    return _vertex_loss(head(tracks), tracks, own, truths)


@torch.no_grad()
def vertex_validation(head, batches):
    """train's make_record for TrackVertexHead: vertex_record of all batches; for the log the loss, S (the share of the PVs within
    0.25 cm in z), the shares of the decays from 0.25 GeV on that are found, and found within 1 cm, and the fakes per real SV."""
    records, losses = [], []
    for batch in batches:
        tracks, own, truths = _to(batch, head.position_scale.device)
        out = head(tracks)
        losses.append(_vertex_loss(out, tracks, own, truths)[0].item())
        records.append(vertex_record(head.vertex_outputs(out, head.fitted_vertices(out, tracks), tracks), own, truths))
    record = concat_records(records)
    goal, share = decay_summary(record)["goal"], lambda a, b: float(a / b) if b else math.nan
    return record, {"val_events": len(record["true_z"]), "val_loss": float(np.mean(losses)), "val_S": float(score(record)[0]),
                    "val_decays_found": share(goal["found"], goal["decays"]), "val_decays_within": share(goal["within"], goal["decays"]),
                    "val_fakes_per_real": share(record["n_fake"].sum(), record["n_real"].sum())}


def load_fitted_line(path, detector, particle_head, device="cpu"):
    """The FittedLine of a checkpoint, for evaluation; ValueError unless it was trained on the particle head's checkpoint particle_head."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["settings"]["particle_head"] != particle_head:
        raise ValueError(f"{path} was trained on {saved['settings']['particle_head']}, not on {particle_head}")
    net = FittedLine(detector, **saved["settings"]["line"]).to(device).eval()
    net.load_state_dict(saved["state_dict"])
    return net.requires_grad_(False)


def load_vertex_head(path, vertex_fit, device="cpu"):
    """The TrackVertexHead of a checkpoint, for evaluation, with the vertex fit vertex_fit, and the settings it was trained with."""
    saved = torch.load(path, map_location=device, weights_only=True)
    head = TrackVertexHead(vertex_fit, **saved["settings"]["vertex_head"]).to(device).eval()
    head.load_state_dict(saved["state_dict"])
    return head, saved["settings"]
