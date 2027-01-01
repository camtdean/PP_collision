"""
hitfit.py: fit_hits, a helix fitted to each track's hits (Taubin circle, z against arc length) with its covariance from
the hit errors; HitFit, its result. In cm; perigee parameters (d0, z0, phi, theta, q/p, t) as ACTS's.
"""
import dataclasses

import torch

from .detector import _unnormalize_hits
from .helix_tools import K_CM, _arc_length


@dataclasses.dataclass
class HitFit:
    """Each track's helix fitted to its hits: B events, N hits, T track slots; cm, float64."""
    hits: torch.Tensor              # (B, N, 4) E, x, y, z
    track: torch.Tensor             # (B, N) each hit's track slot (0 where not assigned)
    assigned: torch.Tensor          # (B, N) the hit is on that track
    silicon: torch.Tensor           # (B, N) a silicon hit
    sigma_rphi: torch.Tensor        # (B, N) the hit's errors
    sigma_z: torch.Tensor
    n_hits: torch.Tensor            # (B, T)
    bz: object                      # T: one value, or (B, T) with a field map (the mean over the track's hits)
    helix: dict                     # _helix_from_hits's
    min_hits: int
    beam_position: tuple

    @property
    def n_silicon_hits(self):
        """(B, T) each track's silicon hits."""
        return _per_track_sum((self.assigned & self.silicon).to(torch.float64), self.track, self.n_hits.shape[1])

    def covariance(self, s_reference, curvilinear):
        """_track_covariance of the helices at arc length s_reference (B, T)."""
        return _track_covariance(self.helix["hit_s"], self.track, self.assigned, self.n_hits.shape[1],
                                 self.helix["theta"], self.helix["qop"], s_reference, self.sigma_rphi, self.sigma_z,
                                 self.bz, curvilinear, self.min_hits)

    def perigee(self):
        """The helices' perigee parameters (B, T, 6)."""
        return _perigee_from_circle(*(self.helix[k] for k in ("circle_centre", "R_s", "theta", "z0", "qop")),
                                    self.beam_position)


def fit_hits(points, mask_probs, padding_mask, detector, min_hits):
    """The HitFit of normalized points (B, N, 4) with track probabilities mask_probs (B, N, T), on the hits
    padding_mask (B, N) marks as real; tracks with fewer than min_hits hits are not fitted."""
    # hits in cm (padding zeroed); each real hit goes to its most probable track slot (none if all probabilities are 0)
    hits, hit_r = _unnormalize_hits(points.double().masked_fill(~padding_mask.unsqueeze(-1), 0.0), detector.normalization)
    n_tracks = mask_probs.shape[-1]
    track, assigned = assign_hits(mask_probs, padding_mask)
    n_hits = _per_track_sum(assigned.to(torch.float64), track, n_tracks)
    # with a field map: each track's Bz, the mean over its hits (signed; tracks without hits: Bz)
    bz = detector.Bz
    if detector.field_map is not None:
        hit_bz = detector.bz_at(hits[..., 1], hits[..., 2], hits[..., 3])
        bz = torch.where(n_hits > 0, _per_track_sum(hit_bz * assigned, track, n_tracks) / n_hits.clamp(min=1),
                         float(detector.Bz))
    return HitFit(hits, track, assigned, *detector.hit_errors(hit_r), n_hits, bz, _helix_from_hits(
        hits, hit_r, track, assigned, n_tracks, Bz=bz, min_hits=min_hits, beam_position=detector.beam_position),
        min_hits, detector.beam_position)


# ------------------------------------------------------------------------------------------------
# Hard hit-to-track assignment, and each track's circle and z line
# ------------------------------------------------------------------------------------------------

def assign_hits(mask_probs, padding_mask):
    """Each hit's track slot (..., N): its most probable one, and which hits have one (real, some probability > 0;
    the others: slot 0)."""
    assigned = padding_mask & (mask_probs.max(dim=-1).values > 0)
    return mask_probs.argmax(dim=-1).masked_fill(~assigned, 0), assigned


def _per_track_sum(values, track, n_tracks):
    """Sum per-hit values (B, N) into their track slots (B, T); hits on no track must carry 0."""
    return values.new_zeros(values.shape[0], n_tracks).scatter_add_(1, track, values)

def _centre_on_tracks(values, track, assigned, n_tracks, min_hits, eps):
    """
    Each hit's values (a list of (B, N), unassigned hits ignored) centred on its own track's means: the centred values
    (0 off the tracks), the means (B, T), each track's hit count (B, T, at least eps) and count >= min_hits.
    """
    mask = assigned.to(values[0].dtype)
    n = _per_track_sum(mask, track, n_tracks).clamp(min=eps)
    values = [v.masked_fill(~assigned, 0.0) for v in values]          # unassigned hits can't add NaN
    means = [_per_track_sum(v, track, n_tracks) / n for v in values]
    return [(v - m.gather(1, track)) * mask for v, m in zip(values, means, strict=True)], means, n, n >= min_hits

def _line_fit(u, v, track, assigned, n_tracks, min_hits, eps=1e-12):
    """
    Deming (orthogonal-distance) line fit v = slope * u + intercept, per track.

    Args:
        u, v: (B, N) per hit; track: (B, N) each hit's track slot; assigned: (B, N) bool, the hit is on
            that track; n_tracks: T.

    Returns:
        slope, intercept: (B, T); NaN with fewer than min_hits hits.
    """
    (du, dv), (mean_u, mean_v), _, valid = _centre_on_tracks([u, v], track, assigned, n_tracks, min_hits, eps)

    ssd_u  = _per_track_sum(du * du, track, n_tracks)
    ssd_v  = _per_track_sum(dv * dv, track, n_tracks)
    ssd_uv = _per_track_sum(du * dv, track, n_tracks)

    slope = ((ssd_v - ssd_u + torch.sqrt((ssd_v - ssd_u) ** 2 + 4 * ssd_uv ** 2)) / 2.0 /
              torch.where(ssd_uv.abs() < eps, eps, ssd_uv))
    intercept = mean_v - slope * mean_u

    slope = slope.masked_fill(~valid, float("nan"))
    intercept = intercept.masked_fill(~valid, float("nan"))
    return slope, intercept

def _circle_fit(x, y, track, assigned, n_tracks, min_hits, newton_iters=20, eps=1e-12):
    """
    Taubin circle fit per track, in float64.

    Args:
        x, y: (B, N) per hit; track: (B, N) each hit's track slot; assigned: (B, N) bool, the hit is on
            that track; n_tracks: T.

    Returns:
        radius, x_centre, y_centre: (B, T) float64; NaN with fewer than min_hits hits.
    """
    (Xi, Yi), (mean_x, mean_y), n_valid, valid = _centre_on_tracks([x.double(), y.double()], track, assigned, n_tracks,
                                                                  min_hits, eps)
    Zi = Xi * Xi + Yi * Yi
    Mxy, Mxx, Myy = (_per_track_sum(v, track, n_tracks) / n_valid for v in (Xi * Yi, Xi * Xi, Yi * Yi))
    Mxz, Myz, Mzz = (_per_track_sum(v, track, n_tracks) / n_valid for v in (Xi * Zi, Yi * Zi, Zi * Zi))

    Mz = Mxx + Myy
    Cov_xy = Mxx * Myy - Mxy * Mxy
    Var_z = Mzz - Mz * Mz
    A3, A2 = 4 * Mz, -3 * Mz * Mz - Mzz
    A1 = Var_z * Mz + 4 * Cov_xy * Mz - Mxz * Mxz - Myz * Myz
    A0 = Mxz * (Mxz * Myy - Myz * Mxy) + Myz * (Myz * Mxx - Mxz * Mxy) - Var_z * Cov_xy

    xk, yk = torch.zeros_like(Mz), A0.clone()
    improving_any = torch.ones_like(Mz, dtype=torch.bool)
    for iteration in range(newton_iters):
        Dy = A1 + xk * (2 * A2 + 3 * A3 * xk)
        xnew = xk - yk / torch.where(Dy.abs() < eps, eps, Dy)
        ynew = A0 + xnew * (A1 + xnew * (A2 + xnew * A3))
        better = (ynew.abs() < yk.abs()) & torch.isfinite(xnew) & improving_any
        xk, yk = torch.where(better, xnew, xk), torch.where(better, ynew, yk)
        improving_any = improving_any & better
        # stop once no track improves (tested every 4 iterations: each test waits for a GPU)
        if iteration % 4 == 3 and not improving_any.any():
            break

    DET = xk * xk - xk * Mz + Cov_xy
    DET = torch.where(DET.abs() < eps, eps, DET)
    Xc = (Mxz * (Myy - xk) - Myz * Mxy) / DET / 2
    Yc = (Myz * (Mxx - xk) - Mxz * Mxy) / DET / 2
    radius = torch.sqrt((Xc * Xc + Yc * Yc + Mz).clamp(min=0.0))

    return (radius.masked_fill(~valid, float("nan")),
            Xc.masked_fill(~valid, float("nan")) + mean_x,
            Yc.masked_fill(~valid, float("nan")) + mean_y)

def _extreme_hit(r, track, assigned, n_tracks, outermost=False):
    """
    Hit index (B, T) of each track's innermost (or outermost) assigned hit by r: the first such hit on
    ties, and 0 for a track with none.
    """
    n_events, n_hits = r.shape
    key = torch.where(assigned, r if outermost else -r, -torch.inf)
    best = key.new_full((n_events, n_tracks), -torch.inf).scatter_reduce_(1, track, key, "amax")
    hit = torch.arange(n_hits, device=r.device).expand_as(track)
    first = torch.full((n_events, n_tracks), n_hits, dtype=torch.long, device=r.device).scatter_reduce_(
        1, track, torch.where(assigned & (key == best.gather(1, track)), hit, n_hits), "amin")
    return first.masked_fill(first == n_hits, 0)

def _helix_from_hits(points, hit_r, track, assigned, n_tracks, Bz, min_hits, beam_position):
    """
    Each track's helix (circle and z line) from its assigned hits.

    Travel from the innermost to the outermost hit gives the charge and phi at the innermost hit:
    centre = innermost hit + R_s (sin phi, -cos phi), sign(R_s) = sign(q Bz).

    Args:
        points: (B, N, 4) (E, x, y, z) cm; hit_r: (B, N); track: (B, N) each hit's track slot (0 if unassigned);
            assigned: (B, N) the hit is on that track; n_tracks: T.
        Bz: T, or (B, T) each track's field (a field map); its size gives pT, its sign the charge.
        min_hits: fewer assigned hits -> not fitted.
        beam_position: (x, y) of the beam line, cm; arc length and beam_dca are measured from it.

    Returns:
        dict, float64, NaN for tracks without a fit:
            pT, theta, qop, beam_dca (closest approach of the circle to the beam line) (B, T).
            circle_centre (B, T, 2), R_s, zslope, z0 (B, T): the circle and z line z = zslope * s + z0
                (s from _arc_length); hit_s (B, N) each hit's s on its track.
            innermost (B, T): index of each track's innermost hit (0 for a track with none).
    """
    x, y, z = (points[..., k] for k in (1, 2, 3))
    r = hit_r
    Bz = torch.as_tensor(Bz, dtype=torch.float64, device=x.device)

    radius, xc, yc = _circle_fit(x, y, track, assigned, n_tracks, min_hits=min_hits)

    # innermost and outermost assigned hit of each track
    i_in, i_out = (_extreme_hit(r, track, assigned, n_tracks, outermost=o) for o in (False, True))
    xin, yin = x.gather(1, i_in), y.gather(1, i_in)
    xout, yout = x.gather(1, i_out), y.gather(1, i_out)

    # travel inner -> outer: anticlockwise about the centre <=> R_s < 0
    anticlockwise = ((xin - xc) * (yout - yc) - (yin - yc) * (xout - xc)) > 0
    sign_Rs = torch.where(anticlockwise, -1.0, 1.0).to(radius.dtype)

    # a helix is linear in arc length: fit z against the signed arc length from the beam-line closest approach
    s = _arc_length(x, y, xc.gather(1, track), yc.gather(1, track),
                                         (sign_Rs * radius).gather(1, track), beam_position)
    zslope, z0 = _line_fit(s, z, track, assigned, n_tracks, min_hits=min_hits)
    q = sign_Rs * torch.sign(Bz)
    pT = K_CM * Bz.abs() * radius
    # cot(theta) = dz/ds, the arc-length slope
    theta = torch.atan2(torch.ones_like(zslope), zslope)
    dx, dy = xc - beam_position[0], yc - beam_position[1]
    beam_dca = (torch.sqrt(dx * dx + dy * dy) - radius).abs()

    fit_ok = torch.isfinite(torch.stack([pT, theta, xc, yc], dim=-1)).all(dim=-1) & (radius > 0)
    nan = torch.full_like(pT, float("nan"))
    pT, theta, beam_dca, R_s, zslope, z0 = (torch.where(fit_ok, v, nan)
                                            for v in (pT, theta, beam_dca, sign_Rs * radius, zslope, z0))

    return {
        "pT": pT, "theta": theta, "qop": q * torch.sin(theta) / pT, "beam_dca": beam_dca,
        "circle_centre": torch.where(fit_ok.unsqueeze(-1), torch.stack([xc, yc], dim=-1), nan.unsqueeze(-1)),
        "R_s": R_s, "zslope": zslope, "z0": z0, "hit_s": s, "innermost": i_in,
    }

def _track_covariance(s, track, assigned, n_tracks, theta, qop, s_reference, sigma_rphi, sigma_z, Bz, curvilinear,
                      min_hits):
    """
    Covariance (B, T, 5, 5) of each helix at arc length s_reference, from the hit errors alone (no material):
    linearised least squares on (l0, l1, phi, theta, q/p), exact for a circle. Same axes as ACTS's bound
    covariance (l0 = d0 axis; l1 = z0, or curvilinear loc1).

    Args:
        s: (B, N) hit arc lengths (_arc_length); track, assigned: as in _line_fit.
        theta, qop: (B, T) the helix; s_reference: (B, T) where the covariance is wanted.
        sigma_rphi, sigma_z: hit errors (units of s), or (B, N) per hit; Bz: T, or (B, T) per track (a field map).
        curvilinear: l1 is curvilinear loc1 instead of z0.

    Returns:
        (B, T, 5, 5); NaN with too few hits or a singular system.
    """
    c = K_CM * torch.as_tensor(Bz, dtype=s.dtype, device=s.device).expand(s.shape[0], n_tracks).gather(1, track)
    sigma_rphi, sigma_z = (torch.as_tensor(v, dtype=s.dtype, device=s.device).expand(s.shape).unsqueeze(-1)
                           for v in (sigma_rphi, sigma_z))
    sin_t, cos_t = (f(theta).gather(1, track) for f in (torch.sin, torch.cos))
    ds = (s - s_reference.gather(1, track)).masked_fill(~assigned, 0.0)
    k_qop = c / sin_t                                               # dk / d(q/p)
    k_theta = -c * qop.gather(1, track) * cos_t / sin_t ** 2        # dk / dtheta
    kappa = -c * qop.gather(1, track) / sin_t                       # left curvature
    turn = kappa * ds                                               # turning angle a (left positive)
    sinc = lambda x: torch.sinc(x / torch.pi)                       # noqa: E731 - sin(x) / x
    bend = -0.5 * ds ** 2 * sinc(turn / 2) ** 2                     # d(normal offset) / dk
    # the helix point also slides along the track (tau), moving the hit's z by -cot(theta) tau
    small = turn.abs() < 1e-4
    g = torch.where(small, turn / 6, (1 - sinc(turn)) / torch.where(small, 1.0, turn))
    cot_t = cos_t / sin_t
    zero, one = torch.zeros_like(ds), torch.ones_like(ds)
    sideways = torch.stack([torch.cos(turn), zero, ds * sinc(turn), bend * k_theta, bend * k_qop], dim=-1) / sigma_rphi
    along_z = torch.stack([-cot_t * torch.sin(turn), one / sin_t if curvilinear else one,
                           -cot_t * 0.5 * ds ** 2 * kappa * sinc(turn / 2) ** 2,
                           -ds / sin_t ** 2 + cot_t * ds ** 2 * g * k_theta, cot_t * ds ** 2 * g * k_qop], dim=-1) / sigma_z
    information = (sideways.unsqueeze(-1) * sideways.unsqueeze(-2) + along_z.unsqueeze(-1) * along_z.unsqueeze(-2))
    information = information.masked_fill(~assigned[..., None, None], 0.0).nan_to_num(0.0).flatten(-2)
    information = information.new_zeros(s.shape[0], n_tracks, 25).scatter_add_(
        1, track.unsqueeze(-1).expand(-1, -1, 25), information).unflatten(-1, (5, 5))
    n_hits = _per_track_sum(assigned.to(s.dtype), track, n_tracks)
    eye = torch.eye(5, dtype=s.dtype, device=s.device)
    covariance, info = torch.linalg.inv_ex(torch.where((n_hits >= min_hits)[..., None, None], information, eye))
    bad = (n_hits < min_hits) | (info != 0) | ~torch.isfinite(covariance).all(dim=(-2, -1)) \
        | ~torch.isfinite(theta) | ~torch.isfinite(qop)
    return covariance.masked_fill(bad[..., None, None], float("nan"))


# ------------------------------------------------------------------------------------------------
# ACTS perigee parameters (d0, z0, phi, theta, q/p, t) w.r.t. the beam line: point = beam + d0 (-sin phi, cos phi)
# ------------------------------------------------------------------------------------------------

def _perigee_from_circle(circle_centre, R_s, theta, z0, qop, beam_position):
    """
    Perigee parameters (B, T, 6) of the fitted helix (cm, q/p in e/GeV, t = 0).

    Args:
        circle_centre (B, T, 2), R_s (B, T): circle, sign(R_s) = sign(q Bz).
        theta, z0: (B, T) polar angle and perigee z.
        qop: (B, T); beam_position: (x, y), cm.
    """
    bx, by = beam_position
    ux, uy = bx - circle_centre[..., 0], by - circle_centre[..., 1]
    norm = torch.sqrt(ux * ux + uy * uy).clamp(min=1e-12)
    ux, uy = ux / norm, uy / norm
    h = torch.sign(R_s)
    phi = torch.atan2(-h * ux, h * uy)                         # heading at the perigee, along the direction of travel
    d0 = h * (R_s.abs() - norm)                                # the closest point: centre + |R_s| u, u towards the beam
    return torch.stack([d0, z0, phi, theta, qop, torch.zeros_like(d0)], dim=-1)
