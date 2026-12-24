"""
particlescores.py: how well tracks find the true particles, and how good their z0 is.

Kind: the score of the particle head's downstream test; works for any track finder. Takes a track finder's output (with lines and
errors where it has them) and the true particles (particletruth.event_truth); gives a record of plain arrays and its summary.

Shapes: B events, N hits, P track slots, T true particles.
"""
import numpy as np
import torch

from .hitfit import assign_hits
from .particletruth import KINDS
from .scores import pull_spread

HIT_RANGES = ((3, 9), (10, 19), (20, None))         # particle_summary's ranges of the particles' hits, ends included


def own_particle(out, truth, mask, threshold=0.5):
    """
    Each slot's true particle (P,), by the double-majority rule: it has more than half of the slot's hits, and the slot more than
    half of its hits. -1: none, or not a real slot (P(real) <= threshold). Each hit goes to the real slot with the largest
    mask_probs x P(real), as in the track finder's evaluation (loss.assign_points_to_masks, option 2).

    Args: out: one event's class_probs (P, 2) and mask_probs (N, P); truth: event_truth's; mask: (N,) bool, the real hits.
    """
    real = out["class_probs"][:, 1] > threshold
    slot, assigned = assign_hits(out["mask_probs"] * out["class_probs"][:, 1] * real, mask)
    slot_hits = (slot == torch.arange(len(real), device=slot.device)[:, None]) & assigned
    if not len(truth["hits"]):
        return torch.full_like(slot_hits[:, 0], -1, dtype=torch.long)
    shared = slot_hits.double() @ truth["hits"].double().mT
    own = (2 * shared > slot_hits.sum(-1, keepdim=True)) & (2 * shared > truth["n_hits"])
    return torch.where(own.any(-1), own.int().argmax(-1), -1)


@torch.no_grad()
def particle_record(out, truths, mask, threshold=0.5, first_event=0):
    """
    The record of a batch of B events (dict of arrays); batches: concatenate each key's.

    Args:
        out: a track finder's class_probs (B, P, 2), mask_probs (B, N, P), and ParticleHead's line and whiten or neither.
        truths: event_truth's of each event; mask: (B, N) bool, the real hits.
        threshold: P(real) above which a slot is a track; first_event: the number of the batch's first event.

    Returns, per true particle: event, n_hits, from_pv (from a primary vertex), found (some slot's own_particle), z0_residual and
    z0_sigma, that slot's error and stated error (cm; NaN: not found, or no line); per event: n_slots (tracks), n_fake (tracks
    that are no true particle's, a particle with too few hits to be in truths included).
    """
    record = {key: [] for key in ("event", "n_hits", "from_pv", "found", "z0_residual", "z0_sigma", "n_slots", "n_fake")}
    for b, truth in enumerate(truths):
        own = own_particle({key: out[key][b] for key in ("class_probs", "mask_probs")}, truth, mask[b], threshold)
        slot = (own >= 0).nonzero().squeeze(1)
        found = torch.zeros_like(truth["n_hits"], dtype=torch.bool)
        found[own[slot]] = True
        residual, sigma = torch.full((2, len(found)), torch.nan, dtype=torch.float64, device=found.device)
        if "line" in out:
            residual[own[slot]] = out["line"][b, slot, 1].double() - truth["line"][own[slot], 1].double()
            sigma[own[slot]] = torch.linalg.inv(out["whiten"][b, slot].double())[:, 1].norm(dim=-1)
        n_slots = (out["class_probs"][b, :, 1] > threshold).sum()
        for key, value in {
                "event": torch.full_like(truth["n_hits"], first_event + b), "n_hits": truth["n_hits"],
                "from_pv": truth["vertex_kind"][truth["particle_vertex"]] == KINDS.index("pv"), "found": found,
                "z0_residual": residual, "z0_sigma": sigma, "n_slots": n_slots[None], "n_fake": n_slots[None] - len(slot)}.items():
            record[key].append(value.detach().cpu().numpy())
    return {key: np.concatenate(values) for key, values in record.items()}


def particle_summary(record):
    """The record's scores as text lines."""
    n_hits, found, n_slots = record["n_hits"], record["found"], record["n_slots"].sum()
    share = lambda values: f"{100 * values.mean():.1f}%" if len(values) else "-"  # noqa: E731
    ranges = [f"{low}-{high} hits" if high else f"{low}+ hits" for low, high in HIT_RANGES]
    in_range = [(n_hits >= low) & (n_hits <= (high or np.inf)) for low, high in HIT_RANGES]
    has_line = record["from_pv"] & np.isfinite(record["z0_residual"])
    purity = 1 - record["n_fake"].sum() / n_slots if n_slots else np.nan
    residual, sigma = record["z0_residual"][has_line], record["z0_sigma"][has_line]
    at = [f"{v:.3f} cm" for v in np.percentile(np.abs(residual), [50, 90])] if len(residual) else ["-"] * 2
    spread, error = pull_spread(residual, sigma)
    return [
        f"events {len(record['n_slots'])}, particles {len(found)}",
        "particles found: " + ", ".join(f"{name} {share(found[at])}" for name, at in zip(ranges, in_range, strict=True))
        + f", all {share(found)}",
        f"tracks: purity {100 * purity:.1f}%, fakes per event {record['n_fake'].mean():.2f}",
        f"PV particles' |z0 error| of those found: median {at[0]}, 90% {at[1]}",
        f"PV particles' z0 pull spread: {spread:.3g} +- {error:.2g}"]
