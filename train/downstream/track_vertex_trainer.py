"""
track_vertex_trainer.py: what particle_trainer.train needs for FittedLine, TrackVertexHead and PairVertexHead: a frozen particle
head's events stored in memory (store_events, make_tracks), their batches, losses and validations, and loading the checkpoints.

Kind: the training of the reconstruction. Truth is used for training and scores only.

Shapes: B events, T tracks, P pairs of tracks, E the particle head's width.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from particle_trainer import _outputs, load_particle_head, train
from score_vertices import load_head
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler
from train_particle_head import make_loaders
from vertexing.fittedline import CURVATURE_BZ, FittedLine, curvature_line
from vertexing.hybridheadv2 import HybridHeadV2
from vertexing.pairvertex import PairVertexHead
from vertexing.particleloss import VERTEX_WEIGHTS, line_residual, matrix_nll, particle_losses, vertex_losses
from vertexing.particlescores import cut_for_fakes, decay_summary, sv_matches, track_particle, true_svs, vertex_record
from vertexing.particletruth import KINDS
from vertexing.scores import concat_records, score
from vertexing.trackformat import Tracks, from_particle_head
from vertexing.trackvertexhead import TrackVertexHead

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
        terms[name] = matrix_nll(residual, whiten).sum() / max(len(residual), 1)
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
        tracks = from_particle_head({"class_probs": torch.stack([1 - p_real, p_real], -1), "mask_probs": None, "state": state,
                                     **fitted_line.lines(state, fits[:2], fits[2:])}, beam, CURVATURE_BZ)
        parts.append({key: value[0].cpu() for key, value in tracks._asdict().items() if torch.is_tensor(value)})
    n_tracks = [len(e["own"]) for e in events]
    split = {key: torch.cat([part[key] for part in parts]).split(n_tracks) for key in parts[0]} if parts else {}
    return [({key: value[b] for key, value in split.items()}, e["own"], e["truth"]) for b, e in enumerate(events)]


def _padded(values, fill=0):
    """Tensors (T, ...) of a batch's events as one (B, T, ...), the shorter ones and an empty T = 1 filled with fill."""
    padded = pad_sequence(values, batch_first=True, padding_value=fill)
    return padded if padded.shape[1] else padded.new_full((len(values), 1, *padded.shape[2:]), fill)


def tracks_loader(stored, beam, batch_size, seed=None):
    """Batches (Tracks, own (B, T) (-1: none), truths) of stored_tracks' events, padded with tracks of P(real) 0; shuffled by seed
    (None: in order)."""
    def collate(items):
        fields, own, truths = zip(*items, strict=True)
        padded = {key: _padded([f[key] for f in fields]) for key in fields[0]}
        return (Tracks(beam=tuple(map(float, beam)), bz=CURVATURE_BZ, source="particle head", **padded),
                _padded(own, -1), list(truths))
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


def vertex_finder(detector_file, min_pt=None, max_d0=None, error_scale=None, find_secondary=False, plain_fit=True,
                  device="cpu"):
    """
    The vertex finder (HybridVertexHead, nothing trained) of a detector file as a function of Tracks -> its outputs, in
    the field the tracks were made with. min_pt: GeV at the file's field, applied as the same cut in radius; max_d0: cm;
    error_scale: factor on the tracks' errors (track_error_scale); None: the file's. plain_fit: the PV is one fit from
    the density seed (PrimaryVertices); False: B's finder.
    """
    cuts = {key: value for key, value in (
        ("noise_pt_threshold", min_pt), ("valid_radius", max_d0), ("track_error_scale", error_scale)) if value is not None}
    head = load_head(detector_file, field_map=None, find_secondary=find_secondary, plain_fit=plain_fit, **cuts)
    head = head.to(device)
    pt_per_tesla = head.tracks.noise_pt_threshold / abs(head.tracks.detector.Bz)

    def find(tracks):
        head.tracks.detector.Bz, head.tracks.noise_pt_threshold = tracks.bz, pt_per_tesla * abs(tracks.bz)
        return head(**tracks.head_inputs())
    return find


@torch.no_grad()
def event_pairs(find_pv, pair_head, loader):
    """Of each of tracks_loader's batches (Tracks, own, truths, find_pv's outputs (vertex_finder), PairVertexHead.pairs from their PV)."""
    for batch in loader:
        tracks, own, truths = _to(batch, pair_head.value_mean.device)
        result = find_pv(tracks)
        yield tracks, own, truths, result, pair_head.pairs(tracks, result["vertex_estimate"], result["vertex_covariance"])


def pair_kinds(pairs, own, truths):
    """Each pair's true kind (P,), index into PAIR_KINDS: of the true SV both tracks (own (B, T)) come from."""
    kinds = torch.zeros(len(pairs["event"]), dtype=torch.long, device=own.device)
    for b, truth in enumerate(truths):
        true, track_sv = (torch.from_numpy(value).to(own.device) for value in true_svs(truth, own[b].cpu().numpy()))
        here = pairs["event"] == b
        one, two = track_sv[pairs["tracks"][here]].unbind(-1)
        kind = torch.cat([truth["vertex_kind"][true] - KINDS.index("pv"), true.new_zeros(1)])             # (-1: none, the last)
        kinds[here] = kind[torch.where(one == two, one, -1)]
    return kinds


class _PairRows(_Rows):
    """_Rows of pairs, with their tracks' states (P, 2, E) for the indices at (P, 2) into states."""

    def __init__(self, rows, states):
        super().__init__(rows)
        self.states = states

    def __getitem__(self, index):
        rows = super().__getitem__(index)
        return {**rows, "states": self.states[rows.pop("at")]}


def pair_loader(pair_head, stored, batch_size, seed):
    """Shuffled batches {values, kind, states} of all pairs of stored (event_pairs' batches); sets pair_head's scales from them."""
    rows, states, n_tracks = {"values": [], "kind": [], "at": []}, [], 0
    for tracks, own, truths, _, pairs in stored:
        real = tracks.p_real > 0
        number = (real.flatten().cumsum(0) - 1 + n_tracks).view(real.shape)
        rows["values"].append(pairs["values"])
        rows["kind"].append(pair_kinds(pairs, own, truths))
        rows["at"].append(number[pairs["event"].unsqueeze(-1), pairs["tracks"]])
        states.append(tracks.state[real].to(pairs["values"].dtype))
        n_tracks += len(states[-1])
    rows, states = {key: torch.cat(value) for key, value in rows.items()}, torch.cat(states)
    if not len(rows["kind"]):
        raise ValueError("no pairs to train on: the vertex finder found no PV with tracks of both charges")
    pair_head.set_scales(rows["values"], states)
    rows = _PairRows(rows, states)
    order = RandomSampler(rows, generator=torch.Generator().manual_seed(seed))
    return DataLoader(rows, batch_size=None, sampler=BatchSampler(order, batch_size, drop_last=False))


def pair_batch_losses(pair_head, batch):
    """train's batch_losses for PairVertexHead: the cross-entropy of its networks, each trained on its own, summed."""
    logits = pair_head.logits(batch["values"], batch["states"])
    loss = F.cross_entropy(logits.flatten(0, 1), batch["kind"].repeat(len(logits))) * len(logits)
    return loss, {}


class StoredPairs(list):
    """event_pairs' batches in memory, of batch_size events each, for train."""

    def __init__(self, batches, batch_size):
        super().__init__(batches)
        self.batch_size = batch_size


PAIR_LISTS = {"decays": True, "svs": False}         # by P(decay), by P(any kind but none): PairVertexHead.vertex_outputs' decays


def pair_outputs(pair_head, batch, decays, cut=None):
    """The vertex finder's outputs of one of event_pairs' batches with the pairs' SVs instead of its own (cut None: the head's own)."""
    tracks, _, _, result, pairs = batch
    return {**result, **pair_head.vertex_outputs(pair_head(pairs, tracks), pairs, tracks, result["vertex_estimate"],
                                                 result["vertex_covariance"], decays=decays, cut=cut)}


@torch.no_grad()
def pair_records(pair_head, batches):
    """vertex_record of event_pairs' batches (a list) with the pairs' SVs at the head's own cuts, by list (PAIR_LISTS)."""
    return {name: concat_records([vertex_record(pair_outputs(pair_head, batch, decays), *batch[1:3]) for batch in batches])
            for name, decays in PAIR_LISTS.items()}


@torch.no_grad()
def pair_validation(pair_head, batches, fakes_per_real=1.0, lowest=0.01):
    """
    train's make_record for PairVertexHead, on events held out from its training: sets the head's cuts (at most fakes_per_real fakes
    per real SV in each list; pairs with a score below lowest are not looked at). The record is that of the list of decays; for the
    log the loss, the cuts and each list's shares of the goal decays found, and found within 1 cm.
    """
    batches, loss, n = list(batches), 0.0, 0
    for tracks, own, truths, _, pairs in batches:
        loss += F.nll_loss(pair_head(pairs, tracks).log(), pair_kinds(pairs, own, truths), reduction="sum").item()
        n += len(pairs["event"])
    for at, decays in enumerate(PAIR_LISTS.values()):
        svs = [sv_matches(pair_outputs(pair_head, batch, decays, lowest), *batch[1:3]) for batch in batches]
        pair_head.cuts[at] = cut_for_fakes(*(np.concatenate(part) for part in zip(*svs, strict=True)), fakes_per_real)
    records, numbers = pair_records(pair_head, batches), {"val_events": sum(len(batch[2]) for batch in batches), "val_loss": loss / max(n, 1)}
    for name, cut in zip(PAIR_LISTS, pair_head.cuts.tolist(), strict=True):
        goal = decay_summary(records[name])["goal"]
        numbers |= {f"val_{name}_cut": cut, **{f"val_{name}_{key}": goal[key] / goal["decays"] if goal["decays"] else math.nan
                                             for key in ("found", "within")}}
    return records["decays"], numbers


def frozen_particle_head(path, cache, device):
    """The particle head of a checkpoint, frozen; ValueError if cache (cache_meta.json's) holds other features than it was trained on."""
    head, settings = load_particle_head(path, device)
    if settings.get("no_backbone"):
        raise ValueError(f"{path} was trained without the backbone's features")
    if different := [key for key in ("checkpoint", "layer_weights") if settings["cache"].get(key) != cache.get(key)]:
        raise ValueError(f"the feature cache is not of the kind {path} was trained on: another {', '.join(different)}")
    return head.requires_grad_(False)


def load_fitted_line(path, detector, particle_head, device="cpu"):
    """The FittedLine of a checkpoint, for evaluation; ValueError unless it was trained on the particle head's checkpoint particle_head."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["settings"]["particle_head"] != particle_head:
        raise ValueError(f"{path} was trained on {saved['settings']['particle_head']}, not on {particle_head}")
    net = FittedLine(detector, **saved["settings"]["line"]).to(device).eval()
    net.load_state_dict(saved["state_dict"])
    return net.requires_grad_(False)


def add_track_arguments(parser):
    """The options of make_tracks but train_particle_head's (add_data_arguments)."""
    add = parser.add_argument
    add("--particle_head", required=True, help="the trained particle head's checkpoint")
    add("--fitted_line", default=None, help="its trained FittedLine's checkpoint (default: trained here)")
    add("--out_dir", required=True, help="new folder for the logs, checkpoints and records")
    add("--batch_size", type=int, default=16, help="events per batch of the frozen particle head")
    add("--scale_fit_errors", action="store_true", help="FittedLine may shrink the PV lines' errors below the fits'")
    add("--line_epochs", type=int, default=25, help="FittedLine's epochs")
    add("--line_batch_size", type=int, default=4096, help="tracks per step of FittedLine")
    add("--line_max_lr", type=float, default=1e-3, help="FittedLine's highest learning rate")
    add("--line_weight_decay", type=float, default=1e-2)
    add("--clip_norm", type=float, default=1.0, help="largest gradient norm of every training")


def make_tracks(args, detector):
    """
    A frozen particle head's tracks for add_track_arguments' options: its FittedLine, trained into args.out_dir/fitted_line where
    none is given, store_events of the training and of the validation events, and the settings to save with what is trained on
    them (the options, both checkpoints' paths and the cache).
    """
    args.particle_head = os.path.abspath(args.particle_head)
    if os.path.exists(args.out_dir):
        raise FileExistsError(f"{args.out_dir} exists: choose another folder")
    training, validation, cache = make_loaders(args)
    head = frozen_particle_head(args.particle_head, cache, args.device)
    line_settings = {"state_dim": head.prototype_embed.weight.shape[1], "scale_fit_errors": args.scale_fit_errors}
    torch.manual_seed(args.seed)
    fitted_line = (FittedLine(detector, **line_settings).to(args.device) if args.fitted_line is None
                   else load_fitted_line(args.fitted_line, detector, args.particle_head, args.device))
    events, val_events = (store_events(head, fitted_line, loader, detector.Bz) for loader in (training, validation))
    print(f"{len(events)} training and {len(val_events)} validation events, {sum(len(e['own']) for e in events)} training tracks", flush=True)
    if args.fitted_line is None:
        folder = os.path.join(args.out_dir, "fitted_line")
        train(fitted_line, line_loader(events, args.line_batch_size, args.device, args.seed),
              line_loader(val_events, args.line_batch_size, args.device), line_batch_losses, line_validation,
              {**vars(args), "cache": cache, "line": line_settings, "epochs": args.line_epochs, "max_lr": args.line_max_lr,
               "warmup_epochs": 0, "weight_decay": args.line_weight_decay, "full_val_every": 1}, folder)
        args.fitted_line = os.path.join(folder, "checkpoint.pt")
    args.fitted_line = os.path.abspath(args.fitted_line)
    return fitted_line, events, val_events, {**vars(args), "cache": cache, "source": "particle head"}


def load_vertex_head(path, vertex_fit, device="cpu"):
    """The TrackVertexHead of a checkpoint, for evaluation, with the vertex fit vertex_fit, and the settings it was trained with."""
    saved = torch.load(path, map_location=device, weights_only=True)
    head = TrackVertexHead(vertex_fit, **saved["settings"]["vertex_head"]).to(device).eval()
    head.load_state_dict(saved["state_dict"])
    return head, saved["settings"]


def load_pair_head(path, vertex_fit, device="cpu"):
    """The PairVertexHead of a checkpoint, for evaluation, with the vertex fit vertex_fit, and the settings it was trained with."""
    saved = torch.load(path, map_location=device, weights_only=True)
    head = PairVertexHead(vertex_fit, **saved["settings"]["pair_head"]).to(device).eval()
    head.load_state_dict(saved["state_dict"])
    return head.requires_grad_(False), saved["settings"]


def load_hybridheadv2(pair_head, detector_file, cache, device="cpu"):
    """
    HybridHeadV2 for use on device, from the checkpoint pair_head, which names its particle head's and FittedLine's.
    cache: what the features to be given were made with (cache_meta.json's); ValueError if the head was trained on
    another kind.
    """
    conventional = load_head(detector_file, field_map=None)        # its vertex fit, hit errors, beam line, field
    pairs, settings = load_pair_head(pair_head, conventional.vertex_fit, device)
    detector = conventional.tracks.detector
    return HybridHeadV2(frozen_particle_head(settings["particle_head"], cache, device),
                        load_fitted_line(settings["fitted_line"], detector, settings["particle_head"], device),
                        vertex_finder(detector_file, **settings["finder"], device=device), pairs, detector.Bz).eval()
