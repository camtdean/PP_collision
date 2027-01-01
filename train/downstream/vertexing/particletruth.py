"""
particletruth.py: one event's true particles (hits, line) and true vertices (kind, members, position), from its hits' truth.
"""
import torch
from downstream_util import get_vertex_label
from torch.func import vmap

from .helix_tools import _perigee_at

KINDS = ("empty", "pv", "decay", "pair", "other")       # a vertex's kind: primary, particle decay, e+e- pair, rest (material)
_K0, _K0_PRODUCTS = {130, 310, 311}, {211, -211}
_LAMBDA, _LAMBDA_PRODUCTS = 3122, {2212, -211}


def true_line(origin, momentum, charge, bz, beam):
    """
    Particles' lines (P, 5) at their closest point to the beam line: d0 (cm), z0 (cm), phi, theta, charge / pT (1/GeV);
    a helix in the uniform field bz (T).

    Args: origin (P, 3) cm; momentum (P, 3) GeV there; charge (P,); beam (2,) the beam line's x, y (cm).
    """
    if not len(origin):
        return origin.new_zeros(0, 5)
    o, m, q = origin.double(), momentum.double(), charge.double()
    beam = torch.as_tensor(beam, dtype=o.dtype, device=o.device)
    # at its origin the particle's d0 is 0: moved from there to the beam line
    at_origin = torch.stack([torch.zeros_like(q), o[:, 2], torch.atan2(m[:, 1], m[:, 0]),
                             torch.atan2(m[:, :2].norm(dim=-1), m[:, 2]), q / m.norm(dim=-1)], -1)
    line, _ = vmap(_perigee_at)(at_origin, torch.full_like(q, bz), o[:, :2],
                                torch.cat([beam, beam.new_zeros(1)]).expand(len(o), 3))
    return torch.cat([line[:, :4], (q / m[:, :2].norm(dim=-1)).unsqueeze(-1)], -1).to(origin.dtype)


def _charge(stored, pid):
    """The stored charge; of nuclei (code +-10LZZZAAAI, stored without one) Z from the code."""
    return torch.where(pid.abs() >= 10**9, pid.sign() * (pid.abs() // 10**4 % 1000), stored)


def _kind(pid, mid):
    """The kind of a vertex away from the beam line, from its visible particles' codes and their mothers'."""
    sign = 1 if mid[0] > 0 else -1
    if all(abs(m) < 10**9 and {abs(m) // 100 % 10, abs(m) // 1000 % 10} & {4, 5} for m in mid):
        return "decay"
    if len(set(pid)) == len(pid) and (
            all(abs(m) in _K0 for m in mid) and set(pid) <= _K0_PRODUCTS
            or all(m == sign * _LAMBDA for m in mid) and {sign * p for p in pid} <= _LAMBDA_PRODUCTS):
        return "decay"
    return "pair" if set(pid) <= {11, -11} else "other"


def event_truth(label, reg, pid, mid, mask, bz, beam, truth_radius, min_hits=3, tolerance=1e-3, pv_radius=0.1):
    """
    One event's truth from its N hits.

    Args:
        label: (N,) each hit's particle (< 0: produced in the detector; 0: none); mask: (N,) bool, the real hits.
        reg: (N, 8) the particle's momentum (GeV), origin (cm), charge and energy.
        pid, mid: (N,) the particle's and its mother's PDG codes.
        bz: T; beam: the beam line's x, y (cm).
        truth_radius: cm from the beam line within which a primary particle's origin is a primary vertex.
        min_hits: fewest hits of a target particle.
        tolerance: cm, origins linked by steps shorter than this are one vertex.
        pv_radius: cm from the PV within which an origin belongs to it.

    Returns:
        particles, by id: particle_id (P,), n_hits (P,), hits (P, N) bool, line (P, 5) (true_line), particle_vertex (P,);
        vertices, the PV first: vertex_position (V, 3) cm, vertex_kind (V,) index into KINDS, vertex_size (V,) its
        particles; has_pv: an origin shared by >= 2 primary particles exists (get_vertex_label).
    """
    real = mask & (label != 0)
    ids, inverse, n_hits = label[real].unique(return_inverse=True, return_counts=True)
    first = real.nonzero().squeeze(1)[torch.zeros_like(ids).scatter_(0, inverse, torch.arange(len(inverse), device=ids.device))]
    first, ids, n_hits = first[n_hits >= min_hits], ids[n_hits >= min_hits], n_hits[n_hits >= min_hits]
    of, origin = reg[first], reg[first, 3:6]
    radius = torch.hypot(reg[:, 3] - beam[0], reg[:, 4] - beam[1])
    pv = get_vertex_label(reg[None], particle_id=label[None], valid_tracks=(real & (radius < truth_radius))[None])
    has_pv = pv["n_primary_vertices"][0].item() > 0

    near = torch.cdist(origin, origin, compute_mode="donot_use_mm_for_euclid_dist") < tolerance
    at_pv = ((origin - pv["primary_vertices"][0, 0]).norm(dim=-1) < pv_radius if has_pv
             else torch.zeros_like(ids, dtype=torch.bool))
    near |= at_pv[:, None] & at_pv
    group = torch.arange(len(ids), device=ids.device)
    while len(ids) and not torch.equal(group, new := torch.where(near, group, len(ids)).amin(dim=-1)):
        group = new
    # the PV's group first, the others in the particles' order
    _, vertex = torch.where(at_pv, -1, group).unique(return_inverse=True)
    size = torch.bincount(vertex)
    position, kind = origin.new_zeros(len(size), 3), torch.zeros_like(size)
    for v in range(len(size)):
        members = vertex == v
        position[v] = pv["primary_vertices"][0, 0] if at_pv[members].any() else origin[members].mean(dim=0)
        kind[v] = KINDS.index("pv" if at_pv[members].any() else
                              name if (name := _kind(pid[first[members]].tolist(), mid[first[members]].tolist())) != "other"
                              else "pv" if (ids[members] > 0).any() and (radius[first[members]] < truth_radius).all() else "other")
    return {"particle_id": ids, "n_hits": n_hits, "hits": real & (label == ids.unsqueeze(-1)),
            "line": true_line(origin, of[:, :3], _charge(of[:, 6], pid[first]), bz, beam), "particle_vertex": vertex,
            "vertex_position": position, "vertex_kind": kind, "vertex_size": size, "has_pv": has_pv}
