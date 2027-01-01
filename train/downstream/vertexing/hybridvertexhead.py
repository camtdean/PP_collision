"""
hybridvertexhead.py: HybridVertexHead, vertex reconstruction from track-finder output and the training interface: TrackBuilder
(tracks.py) then the primary and secondary vertices (primaryvertex.py's PrimaryVertices, secondaryvertex.py's
SecondaryVertices, both on vertexfit.py's VertexFit, the shared fit). The PV is the first vertex the AMVF keeps,
refitted with the SVs sharing its tracks. ACTS's hard cuts are soft (sigmoids of width cut_softness_*);
hard_cuts=True restores them (the check against ACTS).

Inputs: class_probs (B, T, 2), mask_probs (B, N, T), normalized points (B, N, 4), padding_mask (B, N);
B events, N hits, T track slots, K = max_sv_per_event. Positions in cm.
"""
import functools
import inspect
import os

import torch
import torch.nn as nn

from .acts import ActsPropagator
from .calibration import Calibration
from .detector import Detector
from .helix_tools import _expand, _impact_at_points
from .primaryvertex import PrimaryVertices
from .secondaryvertex import SecondaryVertices
from .tracks import TrackBuilder
from .trackscorer import TrackScorer
from .vertexfit import VertexFit

_PARTS = (Detector, ActsPropagator, TrackBuilder, VertexFit, PrimaryVertices, SecondaryVertices)

# the settings that are input files of the tracks
_TRACK_FILES = ("field_map", "acts_image", "acts_geometry", "acts_geometry_config", "acts_material_map")


@functools.cache
def _setting_names(part):
    """The keyword settings part.__init__ takes (each named: HybridVertexHead routes settings by these names)."""
    parameters = inspect.signature(part.__init__).parameters
    if any(p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL) for p in parameters.values()):
        raise TypeError(f"{part.__name__}.__init__ takes *args/**kwargs; HybridVertexHead needs every setting named")
    return frozenset(parameters) - {"self", "detector", "acts", "vertex_fit"}


if sum(len(_setting_names(part)) for part in _PARTS) != len(frozenset().union(*map(_setting_names, _PARTS))):
    raise TypeError(f"{', '.join(part.__name__ for part in _PARTS)} must not share a setting's name")


class HybridVertexHead(nn.Module):
    """
    TrackBuilder (self.tracks) then the primary and secondary vertices (self.primary, self.secondary, on the fit
    self.vertex_fit). Takes their settings, and those of the Detector (self.tracks.detector) and the ActsPropagator
    (self.tracks.acts), as keywords.

    Args:
        find_secondary, refit_pv: SVs, and the PV refitted together with them (tracks shared; not with a scorer).
        scorer: TrackScorer's settings: a network (self.scorer) scores each track for coming from a primary vertex and
            scales its z0 error, the latter for the primary vertices only; None: none.
        calibration: Calibration's settings (self.calibration): the tracks' beam line and errors corrected before the scorer
            and the vertices; None: none.
    """
    def __init__(self, find_secondary: bool = True, refit_pv: bool = True, scorer: dict = None, calibration: dict = None,
                 **settings):
        super().__init__()
        unknown = sorted(set(settings) - self.setting_names())
        if unknown:
            raise TypeError(f"HybridVertexHead has no settings {unknown}")
        part = lambda cls, *args: cls(*args, **{k: v for k, v in settings.items() if k in _setting_names(cls)})  # noqa: E731
        self.find_secondary, self.refit_pv = find_secondary, refit_pv
        detector = part(Detector)
        self.tracks, self.vertex_fit = part(TrackBuilder, detector, part(ActsPropagator, detector)), part(VertexFit)
        self.primary, self.secondary = part(PrimaryVertices, self.vertex_fit), part(SecondaryVertices, self.vertex_fit)
        self.scorer = None if scorer is None else TrackScorer(**scorer)
        self.calibration = None if calibration is None else Calibration(**calibration)

    @staticmethod
    def setting_names():
        """The settings HybridVertexHead takes: its own and those of its parts (_PARTS)."""
        return frozenset({"find_secondary", "refit_pv", "scorer", "calibration"}).union(*map(_setting_names, _PARTS))

    def track_settings(self):
        """What the fit's tracks depend on besides the track finder: their settings {name: value} (the Detector's, the
        ActsPropagator's and the TrackBuilder's) and the files read for them {name: path or None}."""
        settings = {name: getattr(part, name) for part in (self.tracks.detector, self.tracks.acts, self.tracks)
                    for name in sorted(_setting_names(type(part))) if hasattr(part, name)}
        return settings, {name: settings.pop(name) for name in _TRACK_FILES}

    @classmethod
    def from_detector(cls, path, **overrides):
        """
        A HybridVertexHead from a detector file (scripts/acts/detectors/<name>/<name>.yaml): use_acts when acts.image or
        acts.command is set, its vertex_head block as further settings; keyword arguments override it.
        """
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f)
        base = os.path.dirname(os.path.abspath(path))
        resolve = lambda p: p if p is None else os.path.join(base, os.path.expanduser(p))  # noqa: E731 - absolute stays
        field, acts, hit_errors = d.get("field", {}), d.get("acts", {}) or {}, d.get("hit_errors_cm", {})
        silicon, beam_spot = d.get("silicon_hit_errors_cm") or {}, d.get("beam_spot_cm") or {}
        # unset keys (None) take the parts' defaults
        kwargs = {
            "Bz": field.get("bz_tesla"),
            "beam_position": d.get("beam_position_cm"),
            "beam_spot_sigma_xy": beam_spot.get("sigma_xy"),
            "beam_spot_z": beam_spot.get("z"),
            "beam_spot_sigma_z": beam_spot.get("sigma_z"),
            "normalization": d.get("normalization"),
            "hit_sigma_rphi": hit_errors.get("rphi"),
            "hit_sigma_z": hit_errors.get("z"),
            "silicon_max_radius": silicon.get("max_radius"),
            "silicon_hit_sigma_rphi": silicon.get("rphi"),
            "silicon_hit_sigma_z": silicon.get("z"),
            "use_acts": bool(acts.get("image") or acts.get("command")),
            "acts_image": resolve(acts.get("image")),
            "acts_command": acts.get("command"),
            "field_map": resolve(field.get("map")),
            "field_map_kind": field.get("map_kind"),
            "acts_geometry": resolve(acts.get("geometry")),
            "acts_geometry_config": resolve(acts.get("geometry_config")),
            "acts_material_map": resolve(acts.get("material_map")),
            "acts_energy_loss": acts.get("energy_loss"),
            "acts_max_steps": acts.get("max_steps"),
            "acts_threads": acts.get("threads"),
            "acts_particle_pdg": acts.get("particle_pdg"),
            "acts_particle_mass": acts.get("particle_mass"),
            "acts_kalman_refit": acts.get("kalman_refit"),
            "acts_kalman_start_covariance_scale": acts.get("kalman_start_covariance_scale"),
            "acts_kalman_fallback_covariance_scale": acts.get("kalman_fallback_covariance_scale"),
            "acts_kalman_material": acts.get("kalman_material"),
            **(d.get("vertex_head") or {}),
        }
        unknown = sorted(set(d.get("vertex_head") or {}) - cls.setting_names())
        if unknown:
            raise ValueError(f"{path}: vertex_head sets {unknown}, which HybridVertexHead does not take")
        return cls(**{**{k: v for k, v in kwargs.items() if v is not None}, **overrides})

    def forward(self, class_probs=None, mask_probs=None, points=None, padding_mask=None, track_parameters=None,
                track_covariance=None, track_features=None):
        """
        Args:
            class_probs: (B, T, 2) P(empty), P(real); always required (P(real) is the base track weight).
            mask_probs: (B, N, T); points: (B, N, 4) normalized hits; padding_mask: (B, N), True = real: the hits
                (unused with track_parameters).
            track_parameters, track_covariance: (B, T, 6), (B, T, 6, 6) given perigee tracks instead of hits
                (ACTS units: mm).
            track_features: (B, T, feature_dim) the backbone's features of each track, for a scorer with feature_dim.

        Returns:
            dict (the PV: AMVF's first vertex, or with plain_fit one fit from the density seed;
            with find_secondary and refit_pv, refitted together with the SVs where
            the event has one, the SV outputs then from that refit and measured from the refitted PV; with a scorer
            there is no refit, and the SVs' fits use the track errors without its k):
                vertex_estimate (B, 3), chi_square, fit_is_valid (B,), vertex_covariance (B, 3, 3) (without a scorer: x the calibration's
                vertex_error_scale^2),
                vertex_from_fallback (B,) found by a further search (the first kept none),
                vertex_fallback_step (B,) which (0: the first, -1: none; PrimaryVertices.forward),
                vertex_from_average (B,) the average of its tracks, with average_fallback; its quality:
                vertex_n_tracks (B,) tracks with weight >= 0.5, vertex_ndf (B,) 2 sum(weights) - 3.
                primary_vertices (B, V, 3) all vertices the finder kept, in the order found (V = max_vertices;
                the PV first), primary_vertex_valid, primary_vertex_n_tracks (B, V),
                track_primary_vertex (B, T) each track's vertex (-1: none).
                track_parameters (B, T, 6) cm, track_position, track_direction (B, T, 3), track_weight,
                track_quality_mask, track_input_mask (the vertex fit's tracks: a weight, a fit and a finite
                covariance), track_sigma (B, T, 2) d0, z0 errors (cm) x track_error_scale (z0: x the scorer's k, as in the PV fit),
                track_vertex_weight (B, T) each track's weight in the PV fit (x its pv_score, without P(real)), track_chi2 (its 3D
                compatibility, also of tracks not in the fit; NaN without a covariance), track_dca (B, T) and
                track_closest_approach_point (B, T, 3) (the helix's 3D closest approach to the PV);
                acts_failed (B, T) with use_acts: usable by the hit fit, lost by ACTS;
                acts_refit_failed (B, T) with the Kalman refit: usable by the hit fit, propagated from its state (refit failed);
                track_covariance (B, T, 6, 6): the ACTS perigee covariance (mm), with use_acts (x
                acts_kalman_fallback_covariance_scale where the refit failed) or as given, without the calibration.
                With find_secondary: sv_estimate (B, K, 3), sv_covariance (B, K, 3, 3), sv_is_valid, sv_chi2,
                sv_chi2_per_dof, sv_displacement (decay length, cm), sv_decay_length_significance, sv_dira (cosine
                of the angle between the flight path and the momentum), sv_pair_dca (the seed pair's), sv_n_tracks
                (B, K), sv_momentum (B, K, 3) GeV, sv_track_mask, sv_track_weight (B, K, T), displaced_mask,
                displaced_weight (B, T) the candidates.
        """
        return self.from_tracks(*self.tracks(class_probs, mask_probs, points, padding_mask, track_parameters,
                                             track_covariance), track_features)

    def apply_scorer(self, inputs, features=None):
        """inputs (TrackBuilder's second dict) with the scorer's logit, log_k and pv_score (B, T) (0 where not input), and
        its covariances with the z0 error x k = exp(log_k); covariance_without_k: the one it had."""
        z = self.primary.seed_z(inputs, inputs["weight"])
        mean = (inputs["weight"] * inputs["perigee"][..., 1]).sum(-1) / inputs["weight"].sum(-1).clamp(min=1e-300)
        scored = self.scorer(inputs, torch.where(torch.isfinite(z), z, mean), features)
        factor = torch.ones_like(inputs["perigee"])
        factor[..., 1] = scored["log_k"].exp()
        scale = factor.unsqueeze(-1) * factor.unsqueeze(-2)
        return {**inputs, **scored, "pv_score": torch.sigmoid(scored["logit"]) * inputs["input"],
                "covariance_without_k": inputs["covariance"],
                **{key: inputs[key] * scale for key in ("covariance", "track_covariance") if key in inputs}}

    def from_tracks(self, tracks, inputs, track_features=None):
        """forward's outputs from TrackBuilder's two dicts: tracks (outputs, passed on) and inputs (the vertex fit's; its
        track_covariance is optional: without it, tracks not in the fit have no track_chi2)."""
        if self.calibration is not None:
            tracks, inputs = self.calibration.move_tracks(tracks, inputs)
        if self.scorer is not None:
            inputs = self.apply_scorer(inputs, track_features)
            k = inputs["log_k"].exp()
            tracks = {**tracks, "track_sigma": tracks["track_sigma"] * torch.stack([torch.ones_like(k), k], -1)}
        elif track_features is not None:
            raise ValueError("track_features need a scorer")
        # the vertices kept: the first slots, in the order found (the PV: slot 0)
        state, kept, step = self.primary(inputs)
        if self.primary.plain_fit:
            state, kept, step = self.primary.plain_first(inputs, state, kept, step)
        secondary = {}
        if self.find_secondary:
            secondary, state = self._find_secondary(inputs, state, kept, step >= 0)
        averaged = torch.zeros_like(step, dtype=torch.bool)
        if self.primary.average_fallback:               # after the SVs: too poor a PV to measure them from
            state, kept, step, averaged = self.primary.average_vertices(inputs, state, kept, step)
        return {**tracks, **secondary, **self._primary_outputs(tracks, inputs, state, kept, step),
                "vertex_from_average": averaged}

    @staticmethod
    def _pv(state, valid):
        """The PV's state (B, 1) and position (B, 3) cm (NaN where not valid) of the primary vertices' states."""
        pv_state = {k: v[:, :1] for k, v in state.items()}
        return pv_state, pv_state["position"][:, 0].masked_fill(~valid.unsqueeze(-1), torch.nan)

    def _find_secondary(self, inputs, state, kept, valid):
        """The SV outputs, measured from the PV, and the primary vertices' states: with refit_pv, the PV's refitted
        together with its SVs. With a scorer the SVs use the track errors without k, and the PV stays."""
        pv_state, pv = self._pv(state, valid)
        scored, search_state = "covariance_without_k" in inputs, pv_state
        if scored:
            inputs = {**inputs, "covariance": inputs["covariance_without_k"]}
            search_state = {**pv_state, "ip_weight": self.vertex_fit.new_vertices(
                pv_state["seed"], pv_state["links"], inputs)["ip_weight"]}
        # the other primary vertices' tracks are theirs (weight x (1 - their fit weight))
        others = (state["weight"] * (state["links"] > 0.5) * (kept & (torch.arange(
            kept.shape[1], device=kept.device) > 0)).unsqueeze(-1)).amax(dim=1)
        found, sv_state, sv_ok = self.secondary({**inputs, "weight": inputs["weight"] * (others < 0.5)}, pv, search_state)
        if self.refit_pv and not scored and sv_ok.any():
            # the PV and its SVs fitted together (tracks shared) where the event has an SV; the pileup list too
            joint = {k: torch.cat([v, sv_state[k]], dim=1) for k, v in pv_state.items()}
            self.vertex_fit.fit(joint, torch.cat([(valid & sv_ok.any(dim=1)).unsqueeze(1), sv_ok], dim=1), inputs)
            sv_state = {k: v[:, 1:] for k, v in joint.items()}
            state = {k: torch.cat([joint[k][:, :1], v[:, 1:]], dim=1) for k, v in state.items()}
            pv_state, pv = self._pv(state, valid)
        return {**self.secondary.outputs(sv_state, sv_ok, pv, pv_state["covariance"][:, 0]), **found}, state

    def _track_chi2(self, tracks, inputs, pv_state, pv):
        """Each track's chi2 (B, T) to the PV pv (B, 1, 3), also of tracks not in the fit (NaN without a covariance)."""
        chi2 = self.vertex_fit.compatibility(pv_state, pv).squeeze(1).masked_fill(~inputs["input"], torch.nan)
        covariance = inputs.get("track_covariance")
        if covariance is None:
            return chi2
        unused = ~inputs["input"] & torch.isfinite(covariance).all(dim=(-2, -1))
        if not unused.any():
            return chi2
        # the fit has stand-ins for them: their own perigee and covariance, linearised as the fit's tracks
        own = {**inputs, "perigee": torch.where(unused.unsqueeze(-1), tracks["track_parameters"][..., :5], inputs["perigee"]),
               "covariance": torch.where(unused[..., None, None], covariance, inputs["covariance"])}
        state = self.vertex_fit.new_vertices(pv_state["seed"], torch.zeros_like(pv_state["links"]), own)
        return torch.where(unused, self.vertex_fit.compatibility(state, pv).squeeze(1), chi2)

    def _primary_outputs(self, tracks, inputs, state, kept, step):
        """The outputs of the PV and of all primary vertices; per-track ones NaN for tracks without a fit."""
        bad, valid = tracks["track_parameters"][..., 0].isnan(), step >= 0
        pv_state, pv = self._pv(state, valid)
        weight = self.vertex_fit.track_weights(pv_state)[:, 0]
        loc, axes = _impact_at_points(torch.where(bad.unsqueeze(-1), inputs["perigee"], tracks["track_parameters"][..., :5]),
                                      inputs["bz"], inputs["beam"], pv.nan_to_num().unsqueeze(1))
        per_track = lambda v: v.masked_fill(_expand(bad | ~valid.unsqueeze(-1), v), torch.nan)  # noqa: E731
        # all primary vertices (pileup), in the order found; each track's (weight >= 0.5, else -1)
        fit_weight = self.vertex_fit.track_weights(state) * kept.unsqueeze(-1)
        best, index = fit_weight.max(dim=1)
        return {
            "vertex_estimate": pv, "fit_is_valid": valid, "vertex_from_fallback": step > 0,
            "vertex_fallback_step": step,
            "vertex_covariance": (pv_state["covariance"][:, 0] * (
                1.0 if self.calibration is None or self.scorer is not None else self.calibration.vertex_error_scale ** 2)).masked_fill(~valid.view(-1, 1, 1), torch.nan),
            "chi_square": pv_state["chi2"][:, 0].masked_fill(~valid, torch.nan),
            "vertex_ndf": pv_state["ndf"][:, 0].masked_fill(~valid, torch.nan),
            "track_vertex_weight": weight.masked_fill(bad, 0.0), "vertex_n_tracks": (weight >= 0.5).sum(-1),
            "track_chi2": per_track(self._track_chi2(tracks, inputs, pv_state, pv.nan_to_num().unsqueeze(1))),
            "track_dca": per_track(loc.norm(dim=-1)),
            "track_closest_approach_point": per_track(pv.nan_to_num().unsqueeze(1) + (loc.unsqueeze(-1) * axes).sum(-2)),
            "primary_vertices": state["position"].masked_fill(~kept.unsqueeze(-1), torch.nan),
            "primary_vertex_valid": kept,
            "primary_vertex_n_tracks": (fit_weight >= 0.5).sum(-1),
            "track_primary_vertex": torch.where(best >= 0.5, index, -1),
        }
