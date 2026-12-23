"""
The cached events (CachedVertexDataset) with their true particles and vertices (particletruth.event_truth) for particle
training; the particles' own and mother codes come from a second copy of the data that has them.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from cached_dataset import CachedCollator
from mmap_ninja import RaggedMmap
from torch.utils.data import Dataset
from vertex_cached_dataset import CachedVertexDataset
from vertexing.particletruth import event_truth


class ParticleCachedDataset(Dataset):
    """
    (points, seg_target, features, truth) per event, truth from event_truth. Raises where the two copies disagree on
    an event's particles or their hit counts.

    Args:
        cache_dir, live: as CachedVertexDataset's; live without chunking.
        codes_root: the copy with particle codes, the same stored events in the same order (their hits in any order):
            <codes_root>/{seg,pid,mid}_target_<split>, only read.
        split: "pretrain" or "test", live's.
        truth_settings: event_truth's bz, beam, truth_radius and, optionally, its further arguments.
    """

    def __init__(self, cache_dir, live, codes_root, split, truth_settings):
        self.events, self.truth_settings = CachedVertexDataset(cache_dir, live), truth_settings
        self.codes = []
        for name in ("seg", "pid", "mid"):
            path = os.path.join(codes_root, f"{name}_target_{split}")
            if not os.path.isdir(path):                                     # RaggedMmap would create it
                raise FileNotFoundError(path)
            self.codes.append(RaggedMmap(path))
            if len(self.codes[-1]) <= max(live.idxlist[:len(self.events)], default=-1):
                raise ValueError(f"{path} holds {len(self.codes[-1])} events, fewer than the cached events need")

    def __len__(self):
        return len(self.events)

    def __getitem__(self, i):
        points, target, features, reg = self.events[i]
        stored = self.events.live.idxlist[i]
        label, pid, mid = (np.asarray(c[stored]) for c in self.codes)
        ids, inverse, n_hits = target.unique(return_inverse=True, return_counts=True)
        other_ids, first, other_n_hits = np.unique(label, return_index=True, return_counts=True)
        if not (np.array_equal(ids, other_ids) and np.array_equal(n_hits, other_n_hits)):
            raise ValueError(f"event {i} (stored event {stored}): its particles or their hit counts are not those of "
                             "the copy with particle codes")
        pid, mid = (torch.from_numpy(c[first].astype(np.int64))[inverse] for c in (pid, mid))
        return points, target, features, event_truth(target, reg, pid, mid, torch.ones_like(target, dtype=torch.bool),
                                                     **self.truth_settings)


def collate(batch):
    """
    Pad a list of B items to the longest event's N hits.

    Returns: points (B, N, 4), padded with -100; mask (B, N) bool, the real hits; features (L, B, N, D), padded with 0;
    truths, the B event_truth dicts with hits (P, N).
    """
    points, _, features = CachedCollator()([b[:3] for b in batch])
    n_hits = torch.tensor([len(b[0]) for b in batch])
    return points, torch.arange(points.size(1)) < n_hits[:, None], features, [
        {**b[3], "hits": F.pad(b[3]["hits"], (0, points.size(1) - len(b[0])))} for b in batch]
