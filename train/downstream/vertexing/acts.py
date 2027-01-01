"""
acts.py: ActsPropagator, ACTS's perigee tracks for TrackBuilder(use_acts=True), from the ACTS worker
(scripts/acts/acts_worker.py): one persistent process per configuration, in the ACTS container, that propagates track
states (and refits their hits).
"""
import atexit
import json
import os
import struct
import subprocess
import sys
import tempfile
import time

import torch

from .helix_tools import MM_PER_CM, _arc_length, _circle_point

ACTS_WORKER_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                                  "scripts", "acts", "acts_worker.py")
_ACTS_WORKERS = {}
# seconds spent starting and running ACTS workers (the eval resets and reports it)
ACTS_TIMING = {"start_s": 0.0, "propagate_s": 0.0, "states": 0, "restarts": 0}


class ActsPropagator:
    """
    ACTS's perigee parameters and covariance of each track, from its hit fit (tracks it fails on are lost; no gradient
    flows through ACTS: its tracks are constants for training), in detector (Detector).

    Args:
        acts_image or acts_command, acts_geometry + acts_geometry_config, acts_material_map, acts_energy_loss,
            acts_max_steps, acts_threads (propagation threads; None: the CPUs it may use), acts_particle_pdg and
            acts_particle_mass (GeV; None: ACTS's mass for the PDG id; the tracks' particle, which sets energy loss and
            multiple scattering in material) configure it.
        acts_kalman_refit: ACTS's Kalman fitter first refits each track's hits (hit_sigma_rphi, hit_sigma_z), from the
            hit fit's state at the innermost hit with its covariance x acts_kalman_start_covariance_scale; where it
            fails, that state is used as without the refit and its perigee covariance x
            acts_kalman_fallback_covariance_scale (a soft cut).
        acts_kalman_material: the gas the refit's hits sit in (x0_cm, l0_cm, a, z, density_g_cm3), for multiple
            scattering and (with acts_energy_loss) energy loss between them; None: field only.
    """
    def __init__(
        self,
        detector,
        acts_image: str = None,
        acts_command: list = None,
        acts_max_steps: int = None,
        acts_threads: int = None,
        acts_geometry: str = None,
        acts_geometry_config: str = None,
        acts_material_map: str = None,
        acts_energy_loss: bool = False,
        acts_particle_pdg: int = 211,
        acts_particle_mass: float = None,
        acts_kalman_refit: bool = True,
        acts_kalman_start_covariance_scale: float = 100.0,
        acts_kalman_fallback_covariance_scale: float = 100.0,
        acts_kalman_material: dict = None,
    ):
        if (acts_geometry is None) != (acts_geometry_config is None) or ((acts_material_map or acts_energy_loss) and not acts_geometry):
            raise ValueError("acts_geometry and acts_geometry_config go together; acts_material_map and "
                             "acts_energy_loss need both")
        if acts_kalman_fallback_covariance_scale <= 0:
            raise ValueError("acts_kalman_fallback_covariance_scale must be > 0")
        self.detector = detector
        self.acts_image = acts_image
        self.acts_command = acts_command
        self.acts_max_steps = acts_max_steps
        self.acts_threads = acts_threads
        self.acts_geometry = acts_geometry
        self.acts_geometry_config = acts_geometry_config
        self.acts_material_map = acts_material_map
        self.acts_energy_loss = acts_energy_loss
        self.acts_particle_pdg = acts_particle_pdg
        self.acts_particle_mass = acts_particle_mass
        self.acts_kalman_refit = acts_kalman_refit
        self.acts_kalman_start_covariance_scale = acts_kalman_start_covariance_scale
        self.acts_kalman_fallback_covariance_scale = acts_kalman_fallback_covariance_scale
        self.acts_kalman_material = None if acts_kalman_material is None else dict(acts_kalman_material)

    def worker(self):
        """The running ACTS worker (started in the background on first use)."""
        return _acts_worker(self.worker_command(), self.worker_config())

    def worker_command(self):
        """
        The command that runs the ACTS worker: acts_command if set, else singularity exec acts_image with
        scripts/acts and the ACTS input directories bound.
        """
        if self.acts_command:
            return list(self.acts_command)
        if not self.acts_image:
            raise ValueError("use_acts needs acts_image (the ACTS container, scripts/acts) or acts_command")
        inputs = [ACTS_WORKER_SCRIPT, self.detector.field_map, self.acts_geometry, self.acts_geometry_config,
                  self.acts_material_map]
        binds = sorted({os.path.dirname(os.path.abspath(p)) for p in inputs if p})
        return ["singularity", "exec", *(["--bind", ",".join(binds)] if binds else []), self.acts_image, "acts-python"]

    def worker_config(self):
        """
        The ACTS worker's settings (mm, T).
        """
        detector, gas = self.detector, self.acts_kalman_material
        return {"reference": [detector.beam_position[0] * MM_PER_CM, detector.beam_position[1] * MM_PER_CM, 0.0],
                "bz_tesla": detector.Bz, "field_map": detector.field_map, "field_map_kind": detector.field_map_kind,
                "max_steps": self.acts_max_steps, "threads": self.acts_threads, "geometry": self.acts_geometry,
                "geometry_config": self.acts_geometry_config, "material_map": self.acts_material_map,
                "energy_loss": self.acts_energy_loss, "particle_pdg": self.acts_particle_pdg,
                "particle_mass": self.acts_particle_mass, "kalman_refit": self.acts_kalman_refit,
                "kalman_start_covariance_scale": self.acts_kalman_start_covariance_scale,
                "kalman_material": None if gas is None else [
                    gas[k] * f for k, f in (("x0_cm", MM_PER_CM), ("l0_cm", MM_PER_CM), ("a", 1.0), ("z", 1.0),
                                            ("density_g_cm3", 1.0))]}

    def perigee_tracks(self, fit):
        """
        The perigee tracks of a HitFit (hitfit.py): each helix's state at its innermost hit propagated back to the beam
        line; with the Kalman refit, ACTS first fits the hits from it. Returns parameters (B, T, 6), covariance
        (B, T, 6, 6) (mm; NaN where ACTS failed), ok (B, T), refitted (B, T).
        """
        helix, qop = fit.helix, fit.helix["qop"]
        centre, R_s, theta = helix["circle_centre"], helix["R_s"], helix["theta"]
        start_xy, t_xy = _circle_point(centre, R_s, fit.hits[..., 1:3].gather(
            1, helix["innermost"].unsqueeze(-1).expand(-1, -1, 2)))
        start_s = _arc_length(start_xy[..., 0], start_xy[..., 1], centre[..., 0], centre[..., 1], R_s,
                              self.detector.beam_position)
        start_z = start_s * helix["zslope"] + helix["z0"]
        direction = torch.cat([torch.sin(theta).unsqueeze(-1) * t_xy, torch.cos(theta).unsqueeze(-1)], dim=-1)
        # start covariance (curvilinear, mm; t uncorrelated) for ACTS to transport
        to_mm = qop.new_tensor([MM_PER_CM, MM_PER_CM, 1.0, 1.0, 1.0])
        covariance = qop.new_zeros(*qop.shape, 6, 6)
        covariance[..., 5, 5] = 1.0
        covariance[..., :5, :5] = fit.covariance(start_s, True) * to_mm[:, None] * to_mm[None, :]
        hit_track, hits = self._refit_hits(fit) if self.acts_kalman_refit else (torch.empty(0), torch.empty(0, 9))
        parameters, ok, covariance, refitted = self.worker().propagate(*(v.cpu().numpy() for v in (
            (torch.cat([start_xy, start_z.unsqueeze(-1)], dim=-1) * MM_PER_CM).reshape(-1, 3), direction.reshape(-1, 3),
            qop.reshape(-1), covariance.reshape(-1, 6, 6), hit_track, hits)))
        shaped = lambda a: torch.from_numpy(a).reshape(*qop.shape, *a.shape[1:]).to(qop.device)  # noqa: E731
        return shaped(parameters), shaped(covariance), shaped(ok), shaped(refitted)

    def _refit_hits(self, fit):
        """The Kalman refit's hits, in order along each track: their state's index (m,) (event x T + slot), and (m, 9)
        position (mm), the helix direction there, the hit's errors (mm) and 1 in the gas (0 silicon)."""
        track, assigned, centre, R_s = fit.track, fit.assigned, fit.helix["circle_centre"], fit.helix["R_s"]
        hit_track = (torch.arange(track.shape[0], device=track.device).unsqueeze(1) * R_s.shape[1] + track)[assigned]
        order = torch.sort(fit.helix["hit_s"][assigned], stable=True).indices
        order = order[torch.sort(hit_track[order], stable=True).indices]
        _, hit_t = _circle_point(centre.gather(1, track.unsqueeze(-1).expand(-1, -1, 2)), R_s.gather(1, track),
                                 fit.hits[..., 1:3])
        hit_theta = fit.helix["theta"].gather(1, track).unsqueeze(-1)
        hits = torch.cat([fit.hits[..., 1:4] * MM_PER_CM, torch.sin(hit_theta) * hit_t, torch.cos(hit_theta),
                          torch.stack([fit.sigma_rphi * MM_PER_CM, fit.sigma_z * MM_PER_CM, (~fit.silicon).double()],
                                      -1)], dim=-1)
        return hit_track[order], hits[assigned][order]


class _ActsWorker:
    """
    One persistent ACTS worker process (scripts/acts/acts_worker.py), started in the background; the first
    propagate waits until it is ready. Its output (ROOT's and ACTS's start-up messages) goes to a log file, not
    the terminal: its failure summary is printed at close, the log's end with an error.
    """
    def __init__(self, command, config):
        self.command = command
        self.ready = self.keep_log = False
        fd, self.log_path = tempfile.mkstemp(prefix="acts_worker_", suffix=".log")
        os.close(fd)
        with open(self.log_path, "ab") as log:      # appending: the worker's writes never overwrite each other
            self.process = subprocess.Popen(list(command) + [ACTS_WORKER_SCRIPT, json.dumps(config)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)

    def log(self, lines=None):
        """The worker's output so far (its last lines with lines)."""
        with open(self.log_path, errors="replace") as f:
            text = f.read().splitlines()
        return "\n".join(text[-lines:] if lines else text)

    def failure(self, what):
        """RuntimeError for a worker that stopped, with the end of its output (the log is kept)."""
        self.keep_log = True
        return RuntimeError(f"ACTS worker {what} (code {self.process.wait()}): {' '.join(self.command)}; the end of "
                            f"its output ({self.log_path}):\n{self.log(40)}")

    def wait_ready(self):
        """Waits for the worker's ready line; the wait counts as start time."""
        t0 = time.perf_counter()
        while not self.ready:           # start-up output on stdout (e.g. ACTS's setup) until the ready line
            line = self.process.stdout.readline()
            if not line:
                raise self.failure("exited during start-up")
            self.ready = line.strip() == b"ACTS_WORKER_READY"
            if not self.ready:
                with open(self.log_path, "ab") as log:
                    log.write(line)
        ACTS_TIMING["start_s"] += time.perf_counter() - t0

    def propagate(self, position, direction, qop, covariance, hit_track, hits):
        """
        States in mm (position, direction (n, 3), qop (n,), covariance (n, 6, 6)) propagated backward to the
        perigee; with the Kalman refit, their hits first (hits (m, 9): position mm, the hit fit's direction there,
        the hit's r phi and z errors (mm) and 1 for a hit in the gas (0: silicon); hit_track (m,): their state's index,
        sorted; m = 0 without the refit). Returns parameters (n, 6), ok (n,),
        covariance (n, 6, 6), refitted (n,).
        """
        import numpy as np
        self.wait_ready()
        t0 = time.perf_counter()
        n = len(qop)
        self.process.stdin.write(struct.pack("<QQ", n, len(hit_track)) + b"".join(
            np.ascontiguousarray(a, "<f8").tobytes() for a in (position, direction, qop, covariance, hit_track, hits)))
        self.process.stdin.flush()
        reply = self.process.stdout.read(n * 338)
        if len(reply) != n * 338:
            raise self.failure("stopped")
        ACTS_TIMING["propagate_s"] += time.perf_counter() - t0
        ACTS_TIMING["states"] += n
        return (np.frombuffer(reply[: n * 48], "<f8").reshape(n, 6).copy(),
                np.frombuffer(reply[n * 336: n * 337], np.uint8).astype(bool),
                np.frombuffer(reply[n * 48: n * 336], "<f8").reshape(n, 6, 6).copy(),
                np.frombuffer(reply[n * 337:], np.uint8).astype(bool))

    def close(self):
        """Ends the worker and prints its failure summary (the lines from "ACTS worker:" on)."""
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if not os.path.exists(self.log_path):       # closed before
            return
        text = self.log().splitlines()
        start = next((i for i, line in enumerate(text) if line.startswith("ACTS worker:")), len(text))
        if start < len(text):
            sys.stderr.write("\n".join(text[start:]) + "\n")
        if not self.keep_log:
            os.remove(self.log_path)

def _acts_worker(command, config):
    """
    The running worker for this command and config (started on first use, restarted if it died).
    """
    key = (tuple(command), json.dumps(config, sort_keys=True))
    if key not in _ACTS_WORKERS or _ACTS_WORKERS[key].process.poll() is not None:
        if key in _ACTS_WORKERS:
            # a worker that died between batches: its log kept, a new one started
            dead = _ACTS_WORKERS[key]
            dead.keep_log = True
            sys.stderr.write(f"ACTS worker exited (code {dead.process.poll()}) between batches; restarting; its log: "
                             f"{dead.log_path}\n")
            ACTS_TIMING["restarts"] += 1
            dead.close()
        _ACTS_WORKERS[key] = _ActsWorker(command, config)
    return _ACTS_WORKERS[key]

atexit.register(lambda: [worker.close() for worker in _ACTS_WORKERS.values()])
