"""
trackexport.py: the vertex fit's tracks stored once per event, so that a TrackScorer trains and is judged without the
backbone, the track finder and ACTS: TrackExportWriter, TrackExport (reads them back), track_truth (each track's truth)
and the fingerprint of what the tracks were made with. Only the tracks the vertex fit uses are stored; cm.
"""
import hashlib
import json
import math
import os
import shutil

import torch

from .tracks import STAND_IN_PERIGEE

FORMAT = 2                  # raised when the stored values change their meaning
# a fingerprint's settings that say which events, not how their tracks are made
DATA_SETTINGS = ("split", "data_root", "dataset_events", "events", "truth_radius", "alter", "alter_hits", "alter_seed")
_NAN3 = (math.nan,) * 3
# what is stored, with the stand-in of a batch's unused slots: per track TrackBuilder's (inputs) and its truth,
# per event the true vertices
_INPUTS = {"perigee": STAND_IN_PERIGEE, "covariance": torch.eye(5, dtype=torch.float64).tolist(), "bz": 1.0, "n_hits": 0.0,
           "n_silicon_hits": 0.0, "weight": 0.0, "p_real": 0.0, "refit_failed": 0.0}
_TRACK_TRUTH = {"track_pv": -2, "track_origin": _NAN3, "track_sv": -1}
_EVENT_TRUTH = ("vertices", "sv_position")


# ------------------------------------------------------------------------------------------------
# Truth
# ------------------------------------------------------------------------------------------------

def track_truth(track, assigned, particle_id, origin, hit_vertex, vertices, n_tracks, sv_min_distance=0.1,
                sv_tolerance=1e-4, majority=0.5, is_track=None):
    """
    The truth of one event's tracks, each the particle that owns more than majority of its hits.

    Args:
        track, assigned: (N,) each hit's track slot and whether it is on it (assign_hits); n_tracks: T.
        particle_id: (N,) each hit's particle (0: no truth match); origin: (N, 3) cm where it was produced;
            hit_vertex: (N,) the rank of its primary vertex (-1: none).
        vertices: (V, 3) cm the true primary vertices, the PV first.
        sv_min_distance: cm from the PV beyond which an origin shared by the tracks of >= 2 particles of no primary vertex is
            a true SV; sv_tolerance: cm within which origins are the same; is_track: (T,) the slots that can be an SV's
            tracks (default: all).

    Returns:
        dict: track_pv (T,) the rank of the track's primary vertex (-1: from none, -2: no such particle), track_origin
        (T, 3) (NaN with -2), track_sv (T,) its true SV (-1: none), sv_position (S, 3), vertices.
    """
    track, hit = track[assigned], assigned.nonzero().squeeze(1)
    ids, inverse = particle_id[assigned].unique(return_inverse=True)
    ids = ids if len(ids) else particle_id.new_zeros(1)
    n_shared = torch.zeros(n_tracks, len(ids), device=track.device).index_put_(
        (track, inverse), torch.ones((), device=track.device), accumulate=True)
    most, particle = n_shared.max(dim=1)
    # any hit of the particle: they carry the same origin and rank
    first = torch.zeros(len(ids), dtype=torch.long, device=track.device).scatter_(0, inverse, hit)[particle]
    known = (most > majority * n_shared.sum(dim=1)) & (ids[particle] != 0)
    track_pv = torch.full((n_tracks,), -2, device=track.device)
    track_origin = torch.full((n_tracks, 3), torch.nan, dtype=origin.dtype, device=track.device)
    track_pv[known], track_origin[known] = hit_vertex[first[known]], origin[first[known]]
    track_sv, sv_position = torch.full_like(track_pv, -1), track_origin[:0]
    if len(vertices):
        away = (track_pv == -1) & ((track_origin - vertices[0]).norm(dim=-1) > sv_min_distance)
        away = (away if is_track is None else away & is_track).nonzero().squeeze(1)
        if len(away):
            same = torch.cdist(track_origin[away].double(), track_origin[away].double()) < sv_tolerance
            # (a particle found as two tracks is no SV)
            shared = (same & (particle[away].unsqueeze(1) != particle[away])).any(dim=1)
            at, track_sv[away[shared]] = same.int().argmax(dim=1)[shared].unique(return_inverse=True)
            sv_position = track_origin[away[at]]
    return {"track_pv": track_pv, "track_origin": track_origin, "track_sv": track_sv, "sv_position": sv_position,
            "vertices": vertices}


def pad_truth(events):
    """track_truth's dicts of B events as one batch, (B, ...) padded with -2, -1 or NaN."""
    def pad(key, value):
        size = max(1, *(len(e[key]) for e in events))
        return torch.stack([torch.cat([e[key], e[key].new_full((size - len(e[key]), *e[key].shape[1:]), value)])
                            for e in events])
    return {**{key: pad(key, value) for key, value in (("track_pv", -2), ("track_sv", -1))},
            **{key: pad(key, math.nan) for key in ("track_origin", *_EVENT_TRUTH)}}


# ------------------------------------------------------------------------------------------------
# Fingerprint
# ------------------------------------------------------------------------------------------------

def make_fingerprint(files, settings, detector=None):
    """What an export was made with: the SHA-256 of each of files ({name: path or None}) and of what the detector file says
    outside its vertex_head block (whose track settings belong in settings), settings (plain values; "events": the range
    exported) and the format."""
    def sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while block := f.read(1 << 24):
                digest.update(block)
        return digest.hexdigest()
    if detector is not None:
        import yaml
        with open(detector) as f:
            values = {key: value for key, value in yaml.safe_load(f).items() if key != "vertex_head"}
        detector = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    return json.loads(json.dumps({"format": FORMAT, "settings": settings, "files": {
        **{name: None if path is None else sha256(path) for name, path in files.items()}, "detector": detector}}))


def check_fingerprint(a, b, ignore=()):
    """ValueError naming every file and setting (but those in ignore) in which two fingerprints differ."""
    flat = lambda f: {"format": f["format"], **f["files"], **f["settings"]}  # noqa: E731
    a, b, missing = flat(a), flat(b), object()
    different = [f"{key} ({a.get(key, 'not set')} / {b.get(key, 'not set')})" for key in sorted({*a, *b} - {*ignore})
                 if a.get(key, missing) != b.get(key, missing)]
    if different:
        raise ValueError("made differently: " + ", ".join(different))


def shared_events(a, b):
    """The number of events that two lists of ranges (TrackExport.ranges) both hold."""
    return sum(max(0, min(last, end) - max(first, start)) for *data, first, last in a for *other, start, end in b
               if data == other)


# ------------------------------------------------------------------------------------------------
# Files: part_<n>.pt, each some events' tracks one after another with their numbers per event, and meta.json, written last
# ------------------------------------------------------------------------------------------------

class TrackExportWriter:
    """
    Writes an export: add() each batch in event order, then close(); one that was not closed is refused by TrackExport.

    Args:
        path: a new or empty folder; fingerprint: make_fingerprint's; n_events: the events that will come.
        feature_dim: the features' width (0: none).
        events_per_shard: events per file.
        tracks_per_event, space_factor: the free space asked for: that many tracks, times the factor.
    """
    def __init__(self, path, fingerprint, n_events, feature_dim, events_per_shard=5000, tracks_per_event=30, space_factor=1.2):
        os.makedirs(path, exist_ok=True)
        if os.listdir(path):
            raise FileExistsError(f"{path} already holds files")
        n_values = sum(torch.tensor(fill).numel() for fill in (*_INPUTS.values(), *_TRACK_TRUTH.values()))
        size, free = n_events * tracks_per_event * (8 * n_values + 4 * feature_dim), shutil.disk_usage(path).free
        print(f"track export: {n_events} events, up to {size / 1e9:.2f} GB in {path} ({free / 1e9:.1f} GB free)", flush=True)
        if free < space_factor * size:
            raise OSError(f"{path}: {space_factor * size / 1e9:.2f} GB needed, {free / 1e9:.2f} GB free")
        self.path, self.fingerprint, self.n_events, self.feature_dim = path, fingerprint, n_events, feature_dim
        self.events_per_shard, self.shards, self.waiting = events_per_shard, [], []
        self.beam = self.has_truth = None
        self.n_unknown = 0

    def add(self, inputs, features=None, truth=None):
        """
        B events: inputs, TrackBuilder's second dict; features (B, T, feature_dim); truth, pad_truth's
        (None for all batches: real data, stored as unknown).
        """
        if (features is None) != (self.feature_dim == 0) or (features is not None and features.shape[-1] != self.feature_dim):
            raise ValueError(f"features {None if features is None else tuple(features.shape)}, not of width {self.feature_dim}")
        beam, has_truth = inputs["beam"].tolist(), truth is not None
        if self.beam is None:
            self.beam, self.has_truth = beam, has_truth
        if (beam, has_truth) != (self.beam, self.has_truth):
            raise ValueError("the batches have different beam lines, or only some have truth")
        used = inputs["input"]
        part = {"n_tracks": used.sum(dim=1), **{key: inputs[key][used] for key in _INPUTS}}
        if features is not None:
            part["features"] = features[used].float()
        if truth is None:
            nan = torch.full((*used.shape, 3), torch.nan, device=used.device)
            truth = {"track_pv": torch.full_like(used, -2, dtype=torch.long), "track_origin": nan,
                     "track_sv": torch.full_like(used, -1, dtype=torch.long), "vertices": nan, "sv_position": nan}
        part.update({key: truth[key][used] for key in _TRACK_TRUTH})
        self.n_unknown += (part["track_pv"] == -2).sum().item()
        for key in _EVENT_TRUTH:
            there = torch.isfinite(truth[key]).all(dim=-1)
            part.update({key: truth[key][there], "n_" + key: there.sum(dim=1)})
        self.waiting.append({key: value.detach().cpu() for key, value in part.items()})
        if sum(len(p["n_tracks"]) for p in self.waiting) >= self.events_per_shard:
            self._write()

    def _write(self):
        shard = {key: torch.cat([p[key] for p in self.waiting]) for key in self.waiting[0]}
        torch.save(shard, os.path.join(self.path, f"part_{len(self.shards):05d}.pt"))
        self.shards.append([len(shard["n_tracks"]), len(shard["weight"])])
        self.waiting = []

    def close(self):
        """Writes what is left and meta.json; ValueError unless n_events came."""
        if self.waiting:
            self._write()
        n_events, n_tracks = (sum(s[k] for s in self.shards) for k in (0, 1))
        if n_events != self.n_events:
            raise ValueError(f"{self.path}: {n_events} events written, {self.n_events} expected")
        meta = {"fingerprint": self.fingerprint, "n_events": n_events, "feature_dim": self.feature_dim, "beam": self.beam,
                "has_truth": self.has_truth, "shards": self.shards, "n_unknown_tracks": self.n_unknown}
        with open(os.path.join(self.path, "meta.json.part"), "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(f.name, os.path.join(self.path, "meta.json"))
        print(f"track export: {n_tracks} tracks ({n_tracks / max(1, n_events):.1f} per event), {self.n_unknown} "
              "of them without a true particle", flush=True)


class TrackExport:
    """
    The events first to last (excluded; None: the end) of one or more exports (paths, in this order), in memory. ValueError
    for an export that is unfinished or incomplete, or made differently from the first (but for the event range).

    Args:
        features: read the features too, where there are any.

    Attributes: fingerprint (the first export's), feature_dim (0: none), has_truth (False:
    an export has none, all its truth unknown), ranges (per export with events in use: split, data_root, first, last: the
    dataset's events they are).
    """
    def __init__(self, paths, first=0, last=None, features=True):
        metas = [self._meta(path) for path in paths]
        for path, meta in zip(paths, metas, strict=True):
            try:
                check_fingerprint(metas[0]["fingerprint"], meta["fingerprint"], ignore=("events",))
            except ValueError as error:
                raise ValueError(f"{paths[0]} and {path}: {error}") from None
            if (meta["beam"], meta["feature_dim"]) != (metas[0]["beam"], metas[0]["feature_dim"]):
                raise ValueError(f"{paths[0]} and {path}: different beam lines or features")
        self.fingerprint = metas[0]["fingerprint"]
        self.feature_dim = metas[0]["feature_dim"] if features else 0
        self.has_truth = all(meta["has_truth"] for meta in metas)
        # the rows of each count: per event, rows of these values one after another
        self._fills = {"n_tracks": {**_INPUTS, **_TRACK_TRUTH, **(
            {"features": [0.0] * self.feature_dim} if self.feature_dim else {})},
            **{"n_" + key: {key: _NAN3} for key in _EVENT_TRUTH}}
        first, last, _ = slice(first, last).indices(sum(meta["n_events"] for meta in metas))
        parts, at, self.ranges = [], 0, []
        for path, meta in zip(paths, metas, strict=True):
            settings, used = meta["fingerprint"]["settings"], (max(first, at), min(last, at + meta["n_events"]))
            if "events" in settings and used[0] < used[1]:
                self.ranges.append([settings.get("split"), settings.get("data_root"),
                                    *(settings["events"][0] + event - at for event in used)])
            for k, (n_events, n_tracks) in enumerate(meta["shards"]):
                shard = self._shard(os.path.join(path, f"part_{k:05d}.pt"), n_events, n_tracks)
                parts.append(self._cut(shard, max(0, first - at), max(0, min(n_events, last - at))))
                at += n_events
        self._data = {"beam": torch.tensor(metas[0]["beam"], dtype=torch.float64)}
        for count, values in self._fills.items():
            n = self._data[count] = torch.cat([p[count] for p in parts])
            self._data["first_" + count] = n.cumsum(0) - n
            for key, fill in values.items():        # the last row: the stand-in of unused slots
                rows = [p[key] for p in parts]
                self._data[key] = torch.cat([*rows, torch.tensor(fill, dtype=rows[0].dtype).unsqueeze(0)])

    @staticmethod
    def _meta(path):
        try:
            with open(os.path.join(path, "meta.json")) as f:
                return json.load(f)
        except FileNotFoundError:
            raise ValueError(f"{path} is not a finished track export (no meta.json)") from None

    @staticmethod
    def _shard(path, n_events, n_tracks):
        try:
            shard = torch.load(path, weights_only=True, mmap=True)          # (unused values are never read)
        except FileNotFoundError:
            raise ValueError(f"{path} is missing") from None
        if [len(shard["n_tracks"]), len(shard["weight"])] != [n_events, n_tracks]:
            raise ValueError(f"{path} holds {len(shard['n_tracks'])} events and {len(shard['weight'])} tracks, "
                             f"not {n_events} and {n_tracks}")
        return shard

    def _cut(self, shard, first, last):
        """The shard's events first to last."""
        cut = {}
        for count, values in self._fills.items():
            n = cut[count] = shard[count][first:last]
            start = shard[count][:first].sum()
            cut.update({key: shard[key][start:start + n.sum()] for key in values})
        return cut

    def __len__(self):
        return len(self._data["n_tracks"])

    def unknown_share(self):
        """The share of tracks without a true particle (track_pv -2)."""
        return (self._data["track_pv"][:-1] == -2).double().mean().item()

    def to(self, device):
        """Moves the data to device; batch() then gives its tensors there."""
        self._data = {key: value.to(device) for key, value in self._data.items()}
        return self

    def batch(self, events):
        """
        The events (B,) (indices) as HybridVertexHead.from_tracks takes them: tracks, inputs, features (None: none) and
        truth (pad_truth's).
        """
        data, values = self._data, {}
        events = events.to(data["beam"].device)
        for count, fills in self._fills.items():
            n = data[count][events]
            slot = torch.arange(max(1, int(n.max())), device=n.device)
            used = slot < n.unsqueeze(1)
            rows = torch.where(used, data["first_" + count][events].unsqueeze(1) + slot, -1)
            values.update({key: data[key][rows] for key in fills})
            if count == "n_tracks":
                values["input"] = used
        inputs = {**{key: values[key] for key in (*_INPUTS, "input")}, "beam": data["beam"]}
        perigee = inputs["perigee"].masked_fill(~inputs["input"].unsqueeze(-1), torch.nan)
        tracks = {"track_parameters": torch.cat([perigee, torch.zeros_like(perigee[..., :1])], -1),
                  "track_sigma": inputs["covariance"].diagonal(dim1=-2, dim2=-1)[..., :2].sqrt(),
                  "track_weight": inputs["weight"], "track_quality_mask": inputs["input"], "track_input_mask": inputs["input"]}
        return tracks, inputs, values.get("features"), {key: values[key] for key in (*_TRACK_TRUTH, *_EVENT_TRUTH)}
