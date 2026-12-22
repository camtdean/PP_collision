"""
detector.py: Detector, what the track building needs to know about the detector: field, beam line, hit normalization and
hit errors; the field map it reads.
"""
import functools
import math

import torch

from .helix_tools import MM_PER_CM

# TPCBatchDataset's hit normalization (fm4npp/datasets/dataset.py): eta, phi, r (cm) min-max, E z-scored
TPC_NORMALIZATION = {
    "eta_lim": (-2.0, 2.0),
    "phi_lim": (-torch.pi, torch.pi),
    "r_lim": (31.371997833251953, 75.38493347167969),
    "E_mean": 253.0982,
    "E_std": 268.7093,
}


class Detector:
    """
    The detector values shared by the hit fit, ACTS and the track cuts (defaults: sPHENIX).

    Args:
        Bz: uniform field, T; field_map (+ _kind): ACTS text field map (mm, T) instead, for ACTS and the tracks' pT
            (Bz at their hits, and at the perigee for perigee tracks: ACTS's or given); Bz must not be 0.
        beam_position: (x, y), cm; normalization: the dataset's hit normalization (TPC_NORMALIZATION).
        hit_sigma_rphi, hit_sigma_z: TPC hit errors for the track covariance and the Kalman refit, cm.
        silicon_max_radius (cm): hits at smaller r are silicon hits (MVTX, INTT), with errors silicon_hit_sigma_rphi,
            silicon_hit_sigma_z (cm) and no gas around them; TPC-only tracks have none.
    """
    def __init__(
        self,
        Bz: float = 1.4,
        field_map: str = None,
        field_map_kind: str = "xyz",
        beam_position: tuple = (0.0, 0.0),
        normalization: dict = None,
        hit_sigma_rphi: float = 0.034,
        hit_sigma_z: float = 0.1,
        silicon_max_radius: float = 25.0,
        silicon_hit_sigma_rphi: float = 0.001,
        silicon_hit_sigma_z: float = 0.001,
    ):
        if Bz == 0 or field_map_kind not in ("xyz", "rz"):
            raise ValueError("Bz must not be 0, field_map_kind xyz or rz")
        self.Bz = Bz
        self.field_map = field_map
        self.field_map_kind = field_map_kind
        self.beam_position = tuple(beam_position)
        self.normalization = dict(TPC_NORMALIZATION if normalization is None else normalization)
        self.hit_sigma_rphi = hit_sigma_rphi
        self.hit_sigma_z = hit_sigma_z
        self.silicon_max_radius = silicon_max_radius
        self.silicon_hit_sigma_rphi = silicon_hit_sigma_rphi
        self.silicon_hit_sigma_z = silicon_hit_sigma_z

    def bz_at(self, x, y, z):
        """Bz (T) at points x, y, z (cm): the field map's, or Bz without one."""
        if self.field_map is None:
            return self.Bz
        return _field_map(self.field_map, self.field_map_kind).bz(x, y, z, MM_PER_CM)

    def hit_errors(self, hit_r):
        """Which hits at radius hit_r (cm) are silicon hits, and each hit's r phi and z errors (cm)."""
        silicon = hit_r < self.silicon_max_radius
        return (silicon, torch.where(silicon, self.silicon_hit_sigma_rphi, self.hit_sigma_rphi).double(),
                torch.where(silicon, self.silicon_hit_sigma_z, self.hit_sigma_z).double())


def _unnormalize_hits(points, normalization):
    """
    Invert the dataset's hit normalization (z-scored E; eta, phi, r min-max scaled to [0, 1]).

    Args:
        normalization: dict eta_lim, phi_lim, r_lim (cm), E_mean, E_std (e.g. TPC_NORMALIZATION).

    Returns:
        points (..., 4) as (E, x, y, z) in cm, and the transverse radius r (...).
    """
    eta_lim, phi_lim, r_lim = normalization["eta_lim"], normalization["phi_lim"], normalization["r_lim"]
    E_mean, E_std = normalization["E_mean"], normalization["E_std"]

    E = points[..., 0] * E_std + E_mean
    eta = points[..., 1] * (eta_lim[1] - eta_lim[0]) + eta_lim[0]
    phi = points[..., 2] * (phi_lim[1] - phi_lim[0]) + phi_lim[0]
    r = points[..., 3] * (r_lim[1] - r_lim[0]) + r_lim[0]
    return torch.stack([E, r * torch.cos(phi), r * torch.sin(phi), r * torch.sinh(eta)], dim=-1), r


class _FieldMap:
    """
    Bz of an ACTS text field map (columns x y z Bx By Bz, or r z Br Bz; mm and T; a full regular grid, as
    convert_field_map.py writes it), interpolated (trilinear, or bilinear for rz) and clamped to the grid.
    """
    def __init__(self, path, kind):
        import numpy as np
        if kind not in ("xyz", "rz"):
            raise ValueError(f"field map kind {kind!r}: xyz or rz")
        table = np.loadtxt(path, comments="#", ndmin=2)
        if table.shape[1] != (6 if kind == "xyz" else 4):
            raise ValueError(f"{path}: {table.shape[1]} columns, a {kind} map has {6 if kind == 'xyz' else 4}")
        # the stored order, slowest axis first: xyz (x, y, z); rz (z, r)
        columns, bz = ((0, 1, 2), 5) if kind == "xyz" else ((1, 0), 3)
        axes = [np.unique(table[:, c]) for c in columns]
        if any(len(a) < 2 or not np.allclose(np.diff(a), a[1] - a[0]) for a in axes) or table.shape[0] != math.prod(
                len(a) for a in axes):
            raise ValueError(f"{path}: not a full regular grid")
        self.kind = kind
        self.axes = [(float(a[0]), float(a[1] - a[0]), len(a)) for a in axes]
        values = torch.from_numpy(table[:, bz].reshape(*(len(a) for a in axes)).copy())
        self.values = {values.device: values}       # the grid per device, copied there once

    def bz(self, x, y, z, mm_per_unit):
        """Bz (T) at points x, y, z (any shape, in units with mm_per_unit mm each); NaN coordinates count as 0."""
        x, y, z = (c.double().nan_to_num() * mm_per_unit for c in (x, y, z))
        coordinates = (x, y, z) if self.kind == "xyz" else (z, torch.hypot(x, y))
        if x.device not in self.values:
            self.values[x.device] = next(iter(self.values.values())).to(x.device)
        values = self.values[x.device]
        lower, fraction = [], []
        for c, (start, step, n) in zip(coordinates, self.axes, strict=True):
            t = ((c - start) / step).clamp(0, n - 1 - 1e-9)
            lower.append(t.floor().long())
            fraction.append(t - t.floor())
        result = torch.zeros_like(x)
        for corner in range(2 ** len(lower)):
            bits = [(corner >> d) & 1 for d in range(len(lower))]
            weight = math.prod(f if b else 1 - f for f, b in zip(fraction, bits, strict=True))
            result = result + weight * values[tuple(i + b for i, b in zip(lower, bits, strict=True))]
        return result

@functools.lru_cache(maxsize=None)
def _field_map(path, kind):
    """The field map at path, loaded once per process."""
    return _FieldMap(path, kind)
