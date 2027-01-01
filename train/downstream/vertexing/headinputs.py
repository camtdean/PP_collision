"""
headinputs.py: the track finder's output as HybridVertexHead's input (head_inputs), with the backbone's features of each
track (pool_features) and its truth (batch_truth). The live evaluation and the track export both use these.
"""
import torch

from .hitfit import assign_hits
from .trackexport import pad_truth, track_truth


def pool_features(features, mask_probs, padding_mask):
    """
    Each track slot's features (B, T, D), fp32: the mean over the backbone's layers (features: L tensors (B, N, D)), then
    over the hits assign_hits gives the slot; 0 without hits.
    """
    mean = sum(layer.float() for layer in features) / len(features)
    track, assigned = assign_hits(mask_probs, padding_mask)
    pooled = mean.new_zeros(*mask_probs.shape[::2], mean.shape[-1]).scatter_add_(
        1, track.unsqueeze(-1).expand_as(mean), mean * assigned.unsqueeze(-1))
    n_hits = mean.new_zeros(mask_probs.shape[::2]).scatter_add_(1, track, assigned.float())
    return pooled / n_hits.clamp(min=1).unsqueeze(-1)


def head_inputs(records, min_hits):
    """
    HybridVertexHead's inputs for several loader batches, padded to a common size: only the track slots with at least
    min_hits real hits (assign_hits), the hits of the others unassigned: the same result, without the track finder's
    mostly empty slots.

    records: per batch a dict: class_probs (B, T, 2), mask_probs (B, N, T), grouped (B, N, 4) the normalized hits, mask
    (B, N) the real ones, and optionally track_features (B, T, D).
    """
    keys = ["class_probs", "mask_probs", "points", "padding_mask"] + ["track_features"] * ("track_features" in records[0])
    events = {key: [] for key in keys}
    for r in records:
        for e in range(r["mask"].shape[0]):
            probs, real = r["mask_probs"][e].float(), r["mask"][e]
            best, assigned = assign_hits(probs, real)
            keep = torch.bincount(best[assigned], minlength=probs.shape[-1]) >= min_hits
            slots = keep.nonzero(as_tuple=True)[0]
            values = (r["class_probs"][e, slots].float(), (probs * keep[best].unsqueeze(-1))[:, slots], r["grouped"][e], real,
                      *([r["track_features"][e, slots]] if "track_features" in events else []))
            for key, value in zip(keys, values, strict=True):
                events[key].append(value)
    n_hits, n_tracks = max(map(len, events["points"])), max(1, *map(len, events["class_probs"]))
    size = {"class_probs": (n_tracks,), "mask_probs": (n_hits, n_tracks), "points": (n_hits,), "padding_mask": (n_hits,),
            "track_features": (n_tracks,)}

    def pad(value, shape):
        padded = value.new_zeros(*shape, *value.shape[len(shape):])
        padded[tuple(slice(n) for n in value.shape[:len(shape)])] = value
        return padded
    return {key: torch.stack([pad(value, size[key]) for value in values]) for key, values in events.items()}


def batch_truth(inputs, records):
    """
    The truth (trackexport.pad_truth's) of the tracks of inputs, head_inputs's of records, which also hold label (B, N)
    each hit's particle, reg (B, N, 8) with its origin in columns 3-5 (cm) and truth, get_vertex_label's.
    An SV's tracks: those with P(real) > 0.5.
    """
    events, row = [], 0
    for r in records:
        for e in range(r["mask"].shape[0]):
            n, vertices = r["mask"].shape[1], r["truth"]["primary_vertices"][e]
            track, assigned = assign_hits(inputs["mask_probs"][row, :n], inputs["padding_mask"][row, :n])
            events.append(track_truth(track, assigned, r["label"][e], r["reg"][e, :, 3:6], r["truth"]["hit_vertex"][e],
                                      vertices[torch.isfinite(vertices).all(dim=-1)], inputs["mask_probs"].shape[-1],
                                      is_track=inputs["class_probs"][row, :, 1] > 0.5))
            row += 1
    return pad_truth(events)
