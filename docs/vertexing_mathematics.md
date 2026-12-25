# HybridVertexHead: the mathematics

How [`train/downstream/vertexing`](../train/downstream/vertexing) turns the track finder's output into primary and
secondary vertices. Each section says what a step does, gives its equations, notes where it differs from ACTS, and
lists its sources: our code, the matching ACTS v48.2.0 (or sPHENIX) source, and the papers the maths comes from
(numbered, see [References](#references)).

## Overview

```
hits + mask_probs
   │  §2  hard assignment of hits to tracks
   ▼
TrackBuilder (tracks.py, with hitfit.py, acts.py, detector.py)
   │  §3  helix hit fit: Taubin circle, z against arc length, covariance from the hit errors
   │  §4  perigee parameters (d0, z0, φ, θ, q/p) at the beam line
   │  §5  optional: ACTS Kalman refit of the hits + propagation to the perigee (through material)
   │  §6  usable tracks and their weights
   ▼
tracks corrected and scored, both optional (calibration.py, trackscorer.py)
   │  §6.1  self-calibration: the beam line and the errors' scales
   │  §6.2  track scorer: each track's score p and z0 error factor k
   ▼
vertices (primaryvertex.py, secondaryvertex.py on vertexfit.py; helix geometry in helix_tools.py)
   │  §7–9   helix geometry, Kalman vertex update, adaptive multi-vertex fit
   │  §10    primary vertices: ACTS's adaptive multi-vertex finder (AMVF); PV = first vertex kept
   │         (none kept: looser searches, then the average of the tracks)
   │  §11    soft cuts
   │  §12    secondary vertices: sPHENIX-style pair seeds, same vertex fit
   │  §13    joint PV + SV refit
   ▼
vertex outputs (hybridvertexhead.py: HybridVertexHead.forward)
```

Training: §15. How a head is judged: §16.

`HybridVertexHead` ([hybridvertexhead.py:HybridVertexHead](../train/downstream/vertexing/hybridvertexhead.py#L47)) is `TrackBuilder` followed by
the vertex finding (`PrimaryVertices`, `SecondaryVertices` on `VertexFit`); [`from_detector`](../train/downstream/vertexing/hybridvertexhead.py#L87) reads the settings from a detector file
(e.g. [`scripts/acts/detectors/sphenix/sphenix.yaml`](../scripts/acts/detectors/sphenix/sphenix.yaml)).

## 1. Conventions and units

| quantity | our code | ACTS |
|---|---|---|
| lengths | cm (the hits' unit) | mm; `MM_PER_CM = 10` at the boundary |
| momentum | GeV | GeV |
| field | T | T |
| track parameters | perigee $(d_0, z_0, \phi, \theta, q/p, t)$ at the beam line $(b_x, b_y)$ | the same bound parameters on a `PerigeeSurface` |

Symbols used throughout:

* $k = 0.299792458\times10^{-2}$ GeV/(T·cm) (`K_CM`), so $p_T = k\,|B_z|\,R$ with $R$ in cm.
* $\mathbf{b} = (b_x, b_y)$: the beam line (`beam_position`, default $(0, 0)$).
* $\rho$: the **signed** helix radius, $\rho = \dfrac{\sin\theta}{(q/p)\,k\,B_z}$, so $\operatorname{sign}\rho = \operatorname{sign}(qB_z)$.
  $\rho > 0$: the track turns clockwise seen from $+z$; $\rho < 0$: anticlockwise. (`R_s` in hitfit.py is the same
  quantity.)
* Perigee point: $\mathbf{p}_\perp = \mathbf{b} + d_0(-\sin\phi, \cos\phi)$ (ACTS's sign of $d_0$); circle centre
  $\mathbf{c} = \mathbf{p}_\perp + \rho(\sin\phi, -\cos\phi)$.
* $\operatorname{wrap}(\alpha)$: the angle mapped into $[-\pi, \pi)$.

A check of the signs: a positive track in $+B_z$ moving along $+x$ bends towards $-y$; its centre is
$\mathbf{p}_\perp + \rho(0, -1)$ with $\rho > 0$.

**Sources** — Code: [helix_tools.py](../train/downstream/vertexing/helix_tools.py#L11) (units, `_wrap`),
[helix_tools.py:_helix_radius](../train/downstream/vertexing/helix_tools.py#L56).
ACTS: [Units.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Definitions/Units.hpp),
[PerigeeSurface.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Surfaces/PerigeeSurface.hpp).
Maths: [12].

## 2. Hits and track assignment

The dataset's normalisation is undone in float64, then each real hit is given to its most probable track.

$$
E = E_n\sigma_E + \mu_E,\qquad
\eta, \phi, r \text{ from their min–max ranges},\qquad
x = r\cos\phi,\ y = r\sin\phi,\ z = r\sinh\eta .
$$

A hit goes to track $\arg\max_t$ `mask_probs` if that maximum is $> 0$ (hard assignment). Hits at
$r <$ `silicon_max_radius` (25 cm) are silicon hits, with their own errors.

With a field map, a track's $B_z$ is the mean over its hits of the map's $B_z$ (trilinear interpolation, clamped to the
grid); otherwise the uniform `Bz` (1.4 T).

**Sources** — Code: [detector.py:_unnormalize_hits](../train/downstream/vertexing/detector.py#L73),
[hitfit.py:fit_hits](../train/downstream/vertexing/hitfit.py#L45) (assignment, field), [detector.py:Detector.hit_errors](../train/downstream/vertexing/detector.py#L66) (silicon),
[detector.py:_FieldMap.bz](../train/downstream/vertexing/detector.py#L116).
ACTS: none (input preparation). Maths: —.

## 3. Helix hit fit

Each track's hits are fitted with a helix: a circle in $x$-$y$, then a straight line $z(s)$ in the arc length $s$.
All hits have equal weight; tracks with fewer than `min_hits` (3) hits get NaN.

### 3.1 Circle (Taubin fit, Newton form)

With the hits centred on the track's centroid, $(X_i, Y_i)$, $Z_i = X_i^2 + Y_i^2$, and moments
$M_{ab} = \langle ab\rangle$ over the track's hits:

$$
M_z = M_{XX} + M_{YY},\qquad
\mathrm{Cov}_{XY} = M_{XX}M_{YY} - M_{XY}^2,\qquad
\mathrm{Var}_Z = M_{ZZ} - M_z^2
$$

$$
P(\lambda) = A_3\lambda^3 + A_2\lambda^2 + A_1\lambda + A_0,\qquad
\begin{aligned}
A_3 &= 4M_z, \qquad A_2 = -3M_z^2 - M_{ZZ},\\
A_1 &= \mathrm{Var}_Z M_z + 4\,\mathrm{Cov}_{XY}M_z - M_{XZ}^2 - M_{YZ}^2,\\
A_0 &= M_{XZ}(M_{XZ}M_{YY} - M_{YZ}M_{XY}) + M_{YZ}(M_{YZ}M_{XX} - M_{XZ}M_{XY}) - \mathrm{Var}_Z\,\mathrm{Cov}_{XY}.
\end{aligned}
$$

The smallest root $\lambda^*$ is found by Newton's method from $\lambda = 0$ (at most 20 steps, a step kept only while
$\lvert P\rvert$ decreases). With $D = \lambda^{*2} - \lambda^* M_z + \mathrm{Cov}_{XY}$:

$$
X_c = \frac{M_{XZ}(M_{YY} - \lambda^*) - M_{YZ}M_{XY}}{2D},\qquad
Y_c = \frac{M_{YZ}(M_{XX} - \lambda^*) - M_{XZ}M_{XY}}{2D},\qquad
R = \sqrt{X_c^2 + Y_c^2 + M_z},
$$

and the centre is $\mathbf{c} = (X_c, Y_c) + $ centroid.

### 3.2 Direction of travel and charge

From the innermost hit $\mathbf{h}_\text{in}$ to the outermost $\mathbf{h}_\text{out}$ (by $r$): the track turns
anticlockwise iff $[(\mathbf{h}_\text{in} - \mathbf{c})\times(\mathbf{h}_\text{out} - \mathbf{c})]_z > 0$. This sets
$\operatorname{sign}\rho$ ($-1$ if anticlockwise), $\rho = \pm R$, and $q = \operatorname{sign}(\rho)\operatorname{sign}(B_z)$.

### 3.3 Arc length

Signed arc length from the circle's closest approach to the beam line, positive along the direction of travel:

$$
s = -\rho\,\operatorname{wrap}(\alpha - \alpha_b),\qquad
\alpha = \operatorname{atan2}(y - c_y,\ x - c_x),\qquad
\alpha_b = \operatorname{atan2}(b_y - c_y,\ b_x - c_x).
$$

The wrap limits $\lvert s\rvert \le \pi\lvert\rho\rvert$: a track that turns more than half a circle from its perigee
(a looper, $p_T \lesssim 0.16$ GeV at 1.4 T for the TPC's outer radius of 75 cm) cannot be described.

### 3.4 z line

A helix is linear in arc length, $z = s\cot\theta + z_0$. The line is fitted per track by Deming regression with equal
variances (orthogonal distance). With $S_{ss}, S_{zz}, S_{sz}$ the centred sums of squares and products of $s$ and $z$:

$$
\cot\theta = \frac{S_{zz} - S_{ss} + \sqrt{(S_{zz} - S_{ss})^2 + 4S_{sz}^2}}{2S_{sz}},\qquad
z_0 = \bar z - \bar s\cot\theta .
$$

Then $\theta = \operatorname{atan2}(1, \cot\theta)$, $p_T = k\lvert B_z\rvert R$, $q/p = q\sin\theta/p_T$, and the
circle's distance to the beam line $d_\text{beam} = \big\lvert\,\lvert\mathbf{c} - \mathbf{b}\rvert - R\,\big\rvert$.

### 3.5 Hit-fit covariance

The covariance of $\mathbf{a} = (l_0, l_1, \phi, \theta, q/p)$ at a reference arc length $s_r$, by linearised least
squares on the hit residuals (hit errors only, no material). $l_0$ is along the $d_0$ axis; $l_1$ is $z_0$ (perigee)
or curvilinear loc1 (the ACTS start state, §5.1). Per hit, with

$$
\Delta s = s - s_r,\quad
\kappa = -\frac{kB_z\,(q/p)}{\sin\theta},\quad
a = \kappa\,\Delta s,\quad
k_{q/p} = \frac{kB_z}{\sin\theta},\quad
k_\theta = -\frac{kB_z\,(q/p)\cos\theta}{\sin^2\theta},
$$

$$
\beta = -\tfrac12\Delta s^2\operatorname{sinc}^2\tfrac a2,\qquad
g = \frac{1 - \operatorname{sinc}a}{a}\quad(\operatorname{sinc}x = \sin x / x),
$$

the two residual rows are ($\kappa$: curvature, positive to the left; $a$: turning angle):

| residual | $\partial/\partial l_0$ | $\partial/\partial l_1$ | $\partial/\partial\phi$ | $\partial/\partial\theta$ | $\partial/\partial(q/p)$ |
|---|---|---|---|---|---|
| transverse offset $/\sigma_{r\phi}$ | $\cos a$ | $0$ | $\Delta s\operatorname{sinc}a$ | $\beta k_\theta$ | $\beta k_{q/p}$ |
| $z$ $/\sigma_z$ | $-\cot\theta\sin a$ | $1$ (curvilinear: $1/\sin\theta$) | $-\tfrac12\cot\theta\,\Delta s^2\kappa\operatorname{sinc}^2\tfrac a2$ | $-\dfrac{\Delta s}{\sin^2\theta} + \cot\theta\,\Delta s^2 g\,k_\theta$ | $\cot\theta\,\Delta s^2 g\,k_{q/p}$ |

Information $I = \sum_\text{hits}(\mathbf{r}_\perp\mathbf{r}_\perp^T + \mathbf{r}_z\mathbf{r}_z^T)$, covariance
$C = I^{-1}$. Hit errors: TPC $\sigma_{r\phi} = 0.034$ cm, $\sigma_z = 0.1$ cm; silicon 0.001 cm each.

**Differs from ACTS:** ACTS has no counterpart for this step (it starts tracks from seeds and fits them with its
Kalman filter, §5). z is fitted against the arc length $s$ (exact for a helix), not against $r$.

**Sources** — Code: [hitfit.py:_circle_fit](../train/downstream/vertexing/hitfit.py#L115),
[hitfit.py:_helix_from_hits](../train/downstream/vertexing/hitfit.py#L175),
[helix_tools.py:_arc_length](../train/downstream/vertexing/helix_tools.py#L19),
[hitfit.py:_line_fit](../train/downstream/vertexing/hitfit.py#L90),
[hitfit.py:_track_covariance](../train/downstream/vertexing/hitfit.py#L233).
ACTS: none. Maths: Taubin fit [7], its Newton form [8]; Deming regression [9]; least-squares covariance [4].

## 4. Perigee parameters

The fitted circle and line become ACTS perigee parameters at the beam line, and back.

Circle → perigee, with $h = \operatorname{sign}\rho$ and $\mathbf{u} = (\mathbf{b} - \mathbf{c})/\lvert\mathbf{b} - \mathbf{c}\rvert$:

$$
d_0 = h\,(\lvert\rho\rvert - \lvert\mathbf{b} - \mathbf{c}\rvert),\qquad
\phi = \operatorname{atan2}(-h u_x,\ h u_y),\qquad
z_0 \text{ from §3.4},\qquad t = 0 .
$$

Perigee → circle (used on every route; with a field map $B_z$ is taken at the perigee):

$$
p_T = \frac{\sin\theta}{\lvert q/p\rvert},\qquad
\rho = \operatorname{sign}(q/p)\operatorname{sign}(B_z)\frac{p_T}{k\lvert B_z\rvert},\qquad
\mathbf{c} = \mathbf{p}_\perp + \rho(\sin\phi, -\cos\phi),\qquad
d_\text{beam} = \lvert d_0\rvert .
$$

Without ACTS, the track's covariance is the hit-fit covariance (§3.5) at $s_r = 0$ with $l_1 = z_0$.

**Sources** — Code: [hitfit.py:_perigee_from_circle](../train/downstream/vertexing/hitfit.py#L285),
[helix_tools.py:_helix_centre](../train/downstream/vertexing/helix_tools.py#L61).
ACTS: [PerigeeSurface.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Surfaces/PerigeeSurface.hpp).
Maths: [12].

## 5. ACTS track refit and propagation (`use_acts`)

With `use_acts`, ACTS refits each track's hits with its Kalman filter and propagates the result back to the beam line
through the detector material. This runs in a persistent worker process inside the ACTS container (mm throughout).

### 5.1 Start state

At the circle point nearest the innermost hit: position (with $z = s\cot\theta + z_0$), direction
$\hat{\mathbf{d}} = (\sin\theta\,\hat{\mathbf{t}}_\perp,\ \cos\theta)$ ($\hat{\mathbf{t}}_\perp$ the circle's
tangent along travel), the hit fit's $q/p$, and the hit-fit covariance (§3.5) at that $s$ in curvilinear form,
converted to mm ($t$ uncorrelated, variance 1).

### 5.2 Kalman refit (`acts_kalman_refit`, on by default)

* **Prior:** the start state moved 10 mm back along a straight line, covariance $\times 100$
  (`acts_kalman_start_covariance_scale`).
* **One plane per hit**, through the hit, normal $\hat{\mathbf{n}}$ = the hit fit's direction there; axes
  $\hat{\mathbf{u}} = \hat{\mathbf{z}}\times\hat{\mathbf{n}}/\lvert\cdot\rvert$, $\hat{\mathbf{v}} = \hat{\mathbf{n}}\times\hat{\mathbf{u}}$.
* **Measurement** $\mathbf{m} = (0, 0)$ on its plane, with covariance
  $V = P^T\big(\sigma_{r\phi}^2\,\hat{\mathbf{e}}_\phi\hat{\mathbf{e}}_\phi^T + \sigma_z^2\,\hat{\mathbf{z}}\hat{\mathbf{z}}^T\big)P$,
  $P = [\hat{\mathbf{u}}\ \hat{\mathbf{v}}]$, $\hat{\mathbf{e}}_\phi$ the azimuthal unit vector at the hit; each hit
  has its own (TPC or silicon) errors.
* **Material** (`acts_kalman_material`, the TPC gas): each TPC hit's plane carries a slab of gas from halfway to the
  previous TPC hit to halfway to the next (none on silicon hits), giving multiple scattering, and energy loss with
  `acts_energy_loss`.
* **Fit:** `KalmanFitter<EigenStepper, DirectNavigator>` with gain-matrix update and smoother; the smoothed state at the
  innermost measurement is kept.

### 5.3 Propagation to the perigee

Backward from the refitted state (or from §5.1 if the refit failed) to the `PerigeeSurface` at $(b_x, b_y, 0)$. With
a geometry: `Navigator` + `MaterialInteractor` (multiple scattering; energy loss with `acts_energy_loss`); without one,
the field only. The covariance is transported. If the propagation fails, the track is dropped.

### 5.4 Refit fallback

Where the refit failed but the propagation succeeded, the perigee covariance is inflated:
$C \leftarrow s_f\,C$, $s_f = 100$ (`acts_kalman_fallback_covariance_scale`).

**Differs from ACTS:** the start state comes from our hit fit (§3), not from ACTS's seeding; the measurement planes are
built per hit (sPHENIX fits on its detector surfaces); the fallback is a soft down-weighting instead of dropping the
track. No gradient flows through ACTS.

**Sources** — Code: [acts.py:ActsPropagator.perigee_tracks](../train/downstream/vertexing/acts.py#L117) (start state, hits),
[tracks.py:TrackBuilder._acts_tracks](../train/downstream/vertexing/tracks.py#L108) (fallback), [acts.py:_ActsWorker.propagate](../train/downstream/vertexing/acts.py#L199),
[acts_worker.py:build_propagator](../scripts/acts/acts_worker.py#L55),
[perigee_propagator.cpp:propagate](../scripts/acts/perigee_propagator/perigee_propagator.cpp#L150),
[perigee_propagator.cpp:refit](../scripts/acts/perigee_propagator/perigee_propagator.cpp#L279),
[perigee_propagator.cpp:run](../scripts/acts/perigee_propagator/perigee_propagator.cpp#L369).
ACTS: [KalmanFitter.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/TrackFitting/KalmanFitter.hpp),
[GainMatrixUpdater.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/TrackFitting/GainMatrixUpdater.hpp),
[GainMatrixSmoother.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/TrackFitting/GainMatrixSmoother.hpp),
[MaterialInteractor.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Propagator/MaterialInteractor.hpp),
[PerigeeSurface.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Surfaces/PerigeeSurface.hpp).
Maths: Kalman track fit [4], [12].

## 6. Track products

What `TrackBuilder` hands to the vertex finding:

* each track's perigee $\mathbf{q} = (d_0, z_0, \phi, \theta, q/p)$ (cm) at the beam line;
* its full $5\times5$ covariance $C$ (cm) $\times$ `track_error_scale`$^2$ (2.5$^2$);
* $B_z$ at the perigee, and its TPC and silicon hit counts.

A track is **usable** if its perigee and covariance are finite, $p_T \ge 0.25$ GeV (`noise_pt_threshold`) and
$\lvert d_0\rvert < 1$ cm (`valid_radius`). Its **weight** is

$$
w = P(\text{real})\cdot\mathbb{1}[\text{usable}].
$$

Tracks with $w > 0$ enter the vertex finder; $w$ multiplies each track's weight in every vertex fit (§9).

**Differs from ACTS:** ACTS's vertexing has no per-track weight ($w = 1$); here it is the track finder's
$P(\text{real})$.

**Sources** — Code: [tracks.py:TrackBuilder._usable](../train/downstream/vertexing/tracks.py#L53),
[tracks.py:TrackBuilder._weighted](../train/downstream/vertexing/tracks.py#L133).
ACTS: none. Maths: —.

### 6.1 Self-calibration (`calibration`, off by default)

Three numbers correct what is wrong for all tracks alike, and a fourth ($v$, below) the primary vertex's stated error: the beam line's shift
$\boldsymbol{\delta} = (\delta_x, \delta_y)$ and one factor $s$ on all errors, relative to the simulation's. Every track is re-expressed at the shifted
beam line (§7, the perigee at a point) and its covariance scaled:

$$
\mathbf{q} \leftarrow \mathbf{q}'(\mathbf{b} + \boldsymbol{\delta}),\qquad
C \leftarrow s^2\,J C J^T,\qquad \mathbf{b} \leftarrow \mathbf{b} + \boldsymbol{\delta} .
$$

This is not the beam spot of §10: it moves the line the tracks are measured from and pulls no vertex. The numbers
are measured on the tracks themselves, without truth and without retraining (`calibrate_vertices.py`).

**Beam line.** Tracks from a beam at $\boldsymbol{\delta}$ have $d_0 = -\delta_x\sin\phi + \delta_y\cos\phi$ on average.
With $\mathbf{g}_i = (-\sin\phi_i, \cos\phi_i)$ and $r_i = d_{0,i} - \mathbf{g}_i\cdot\boldsymbol{\delta}$, the
Student-t fit ($\nu = 4$; 20 reweighted least-squares steps) solves

$$
\sum_i u_i\,r_i\,\mathbf{g}_i = 0,\qquad u_i = \frac{w_i(\nu + 1)}{\nu\sigma_{d_0,i}^2 + r_i^2},
$$

so a displaced track counts little. Its covariance is the sandwich $H^{-1}KH^{-1}$, with $H = \sum_i w_i(\nu + 1)
\frac{\nu\sigma_i^2 - r_i^2}{(\nu\sigma_i^2 + r_i^2)^2}\mathbf{g}_i\mathbf{g}_i^T$ and $K = \sum_e\mathbf{k}_e\mathbf{k}_e^T$,
$\mathbf{k}_e = \sum_{i\in e}u_ir_i\mathbf{g}_i$ over the tracks of event $e$: right also when the stated errors are wrong,
and when an event's tracks are off together. Fewer than 200 tracks or 50 events, or an error above 0.02 cm in $x$ or $y$ (all tracks in
one direction), is refused.

The tracks passed the cut $\lvert d_0\rvert < d_\text{max}$ (`valid_radius`) around the old beam line, which removes more of them on
one side and pulls $\boldsymbol{\delta}$ towards 0. So the fit is repeated on the tracks with
$\lvert r_i\rvert < d_\text{max} - \lvert\boldsymbol{\delta}\rvert$, a window around the last result that the cut leaves whole, until
$\boldsymbol{\delta}$ changes by less than a tenth of its error (refused after 20 rounds).

**Error scale.** Each event with at least 4 tracks is split at random into two halves, each fitted on its own (§15.2's
single fit, all tracks of the half linked, a prior 10 cm wide in $z$). The pull

$$
\frac{z_1 - z_2}{\sqrt{\sigma_{z,1}^2 + \sigma_{z,2}^2}}
$$

has spread (§16) 1 if the errors are right. A factor $\hat s$ is multiplied by the spread and the split repeated until it
changes by less than 1% (at most 5 times). The simulation's own errors are misstated too, and the cuts (§9–§12) and a scorer's
$k$ (§6.2) are made for them as they are. So only the difference is corrected:

$$
s = \frac{\hat s_\text{data}}{\hat s_\text{simulation}},\qquad
\frac{\sigma_s^2}{s^2} = \frac{\sigma_{\hat s,\text{data}}^2}{\hat s_\text{data}^2} + \frac{\sigma_{\hat s,\text{simulation}}^2}{\hat s_\text{simulation}^2},
$$

both measured the same way (`--reference`; without it $s = \hat s_\text{data}$). The scorer is not applied in this measurement: it
sees all tracks of the event, so the two halves would not be independent. One calibration serves every head. Fewer than 200
usable splits are refused.

**The vertex's stated error.** The cuts work best with track errors that are too large ($\times$ 2.5), which makes the stated error of
the vertex too large as well. $v$ is the halves' spread with the tracks as calibrated, and only the reported covariance
changes: $V_\text{PV} \leftarrow v^2 V_\text{PV}$. The vertices and the SVs stay as they are. A scorer's $k$ (§6.2) corrects the errors itself: with one, $v$ is not
applied. With `--keep_track_errors` $s = 1$ and only
$\boldsymbol{\delta}$ and $v$ are measured, so no simulation is needed.

**By gradient.** `calibration_losses` gives $\boldsymbol{\delta}$ and $s$ a loss each: $\ell$ (§15.2) of the $d_0$ at the shifted
beam line, in the same window, for $\boldsymbol{\delta}$ only, and $\ell$ of $z_1 - z_2$ with its $\sigma \times \hat s_\text{simulation}$, for $s$ only. The two values of $s$ agree for Gaussian pulls;
far pulls raise the loss's more than the median's (10% of them 5 times wider: 1.23 against 1.10).

**Limits.** The split cannot see what all tracks of an event share (a common $z$ shift, field distortions), and one
factor cannot mend errors that are wrong by different factors for different tracks. On toy events $s$ comes out 3–4% too
small, since each fit drops its least compatible tracks. The cut $\lvert d_0\rvert < 1$ cm is applied before the
calibration, and the tracks it lost do not come back: a beam off by several mm belongs in `beam_position`, with new tracks. $v$ misses the
far outliers of whole events, so the vertex's error can still be too small. With track errors stated too small ($s = 1$ kept) both
halves also drop good tracks, and $v$ corrects only a part: on toy events 2 times too small, $v$ = 1.6 where 2.1 is needed. Without
a reference the errors shrink below those the SV cuts (§12) were tuned with ($\times$ 2.5), and more fake SVs pass.

**Differs from ACTS:** ACTS's vertexing has no such step.

**Sources** — Code: [calibration.py:Calibration](../train/downstream/vertexing/calibration.py#L23),
[calibration.py:fit_beam](../train/downstream/vertexing/calibration.py#L102),
[calibration.py:split_pulls](../train/downstream/vertexing/calibration.py#L159),
[calibration.py:calibrate](../train/downstream/vertexing/calibration.py#L187),
[calibration.py:calibration_losses](../train/downstream/vertexing/calibration.py#L238).
ACTS: none. Maths: M-estimator and its sandwich covariance [13].

### 6.2 Track scorer (`scorer`, off by default)

A network gives each track two numbers from all that is known of it before the vertex search: the score
$p \in (0, 1)$ for coming from a primary vertex, and a factor $k$ on its $z_0$ error. The analytic fit still gives the
vertex.

$$
p = \operatorname{sigmoid}(a),\qquad
k = \exp\!\Big(\Lambda\tanh\frac{b}{\Lambda}\Big),\ \Lambda = \ln 10\ (\texttt{k\_limit}),\qquad
C \leftarrow DCD,\ D = \operatorname{diag}(1, k, 1, 1, 1),
$$

with $(a, b)$ the network's outputs, so $0.1 < k < 10$. Every track starts at $p = 0.95$ (`p_start`), $k = 1$.

| `kind` | inputs per track | network | gives |
|---|---|---|---|
| `small` | $P(\text{empty})$, $P(\text{real})$, $q/(p_T + 1)$, $\theta$, $\sin\phi$, $\cos\phi$, $\lvert d_0\rvert$ | one hidden layer of 32, each track on its own | $p$ ($k = 1$) |
| `attention` | $P(\text{real})$, $q/(p_T + 1)$, $\theta$, $\sin\phi$, $\cos\phi$, $d_0$, $z_0 - z_\text{ref}$, $\ln\sigma_{d_0}$, $\ln\sigma_{z_0}$, hits / 50, silicon hits / 5, refit failed, no hit count; optionally the backbone's features | 2 self-attention layers over the event's tracks, width 128, 4 heads | $p$, $k$ |

$z_\text{ref}$ is the density seed of all tracks (§10 step 1), or their weighted mean $z_0$ without one. The backbone's
features of a track are the mean over the backbone's layers and then over the track's hits. The network runs in
float32, the fit in float64.

**Where $p$ acts:** in the density seed, in a track's membership of a primary vertex, and on its weight in that vertex's fit
(§10). It does not act on SVs: a decay product with a low $p$ keeps its full weight there.

**Where $k$ acts:** in everything that finds and fits the primary vertices, and in the reported `track_sigma`. The SVs (§12),
also the test whether a track is displaced from the PV, use $C$ without $k$: with it, true SV tracks look compatible with the
PV, and 35% of the real SVs were lost (9,417 simulated events), while their own $z_0$ errors got no better (pull spread 0.58
with $k$, 0.68 without). A track in both a PV and an SV thus has two different $z_0$ errors.

**Differs from ACTS:** ACTS has no learned track weights.

**Sources** — Code: [trackscorer.py:TrackScorer](../train/downstream/vertexing/trackscorer.py#L11),
[hybridvertexhead.py:HybridVertexHead.apply_scorer](../train/downstream/vertexing/hybridvertexhead.py#L179),
[headinputs.py:pool_features](../train/downstream/vertexing/headinputs.py#L11).
ACTS: none. Maths: —.

## 7. Helix geometry for vertexing

Three operations on a track's helix, used by every vertex fit. Their Jacobians $J$ come from automatic
differentiation (`torch.func.jacrev`).

**Perigee at a point** $\mathbf{x}$ (the perigee w.r.t. a line along $z$ through $\mathbf{x}$). With
$\hat{\mathbf{u}} = (\mathbf{x}_\perp - \mathbf{c})/\lvert\mathbf{x}_\perp - \mathbf{c}\rvert$:

$$
\text{PCA}_\perp = \mathbf{c} + \lvert\rho\rvert\hat{\mathbf{u}},\quad
\phi' = \operatorname{atan2}(-h u_x,\ h u_y),\quad
z = z_0 - \rho\operatorname{wrap}(\phi' - \phi)\cot\theta,
$$

$$
d_0' = (\text{PCA}_\perp - \mathbf{x}_\perp)\cdot(-\sin\phi', \cos\phi'),\quad
z_0' = z - x_z,\quad
C' = JCJ^T,\ J = \partial\mathbf{q}'/\partial\mathbf{q}.
$$

**3D impact** at $\mathbf{x}$. On the helix
$\mathbf{h}(\varphi) = \mathbf{O} + \rho(-\sin\varphi, \cos\varphi, -\varphi\cot\theta)$, with
$\mathbf{O} = \big(b_x - (d_0 - \rho)\sin\phi,\ b_y + (d_0 - \rho)\cos\phi,\ z_0 + \rho\phi\cot\theta\big)$,
Newton's method on $\tfrac12\lvert\mathbf{h}(\varphi) - \mathbf{x}\rvert^2$ from $\varphi = \phi$ (20 steps) gives the
closest point $\mathbf{P}$ and direction $\hat{\mathbf{T}} = (\cos\varphi\sin\theta, \sin\varphi\sin\theta, \cos\theta)$.
On the curvilinear axes $\hat{\mathbf{U}} = \hat{\mathbf{z}}\times\hat{\mathbf{T}}/\lvert\cdot\rvert$,
$\hat{\mathbf{V}} = \hat{\mathbf{T}}\times\hat{\mathbf{U}}$:

$$
\mathbf{l} = \big((\mathbf{P} - \mathbf{x})\cdot\hat{\mathbf{U}},\ (\mathbf{P} - \mathbf{x})\cdot\hat{\mathbf{V}}\big),\qquad
C_l = J_l C J_l^T .
$$

For SV seeds (*guarded*), Newton also starts from the transverse closest approach on the three turns nearest the point
in $z$, and the closest true minimum wins (far points, low $p_T$).

**Linearisation** at $\mathbf{x}_0$ (Billoir–Qian perigee parametrisation, Piacquadio's helix Jacobians). With the
perigee there $\mathbf{q}'$, its PCA $\mathbf{p}$ (3D), $X = p_x - x_{0,x} + \rho\sin\phi'$,
$Y = p_y - x_{0,y} - \rho\cos\phi'$, $S^2 = X^2 + Y^2$, $h = \operatorname{sign}\rho$, the perigee parameters as a
function of vertex $\mathbf{x}$ and momentum $\boldsymbol{\pi} = (\phi, \theta, q/p)$ are

$$
\mathbf{q}(\mathbf{x}, \boldsymbol{\pi}) \approx \mathbf{c}_0 + A\mathbf{x} + B\boldsymbol{\pi},\qquad
A = \begin{pmatrix} -hX/S & -hY/S & 0\\ \rho\cot\theta\,Y/S^2 & -\rho\cot\theta\,X/S^2 & 1\\ -Y/S^2 & X/S^2 & 0\\ 0&0&0\\ 0&0&0 \end{pmatrix},\quad
B = \begin{pmatrix} 0&0&0\\ \rho\cot\theta\,(1 - \lvert\rho\rvert/S) & 0 & 0\\ \lvert\rho\rvert/S & 0 & 0\\ 0&1&0\\ 0&0&1 \end{pmatrix},
$$

$\mathbf{c}_0 = \mathbf{q}' - A\mathbf{p} - B\boldsymbol{\pi}'$, and the track weight matrix $G = C'^{-1}$.

**Differs from ACTS:** ACTS propagates numerically to the perigee surface; here the helix is transported
analytically (uniform $B_z$ per track, the value at its perigee), in cm.

**Sources** — Code: [helix_tools.py:_perigee_at](../train/downstream/vertexing/helix_tools.py#L76),
[helix_tools.py:_impact_3d](../train/downstream/vertexing/helix_tools.py#L91),
[helix_tools.py:_transport](../train/downstream/vertexing/helix_tools.py#L170),
[helix_tools.py:_linearise](../train/downstream/vertexing/helix_tools.py#L177).
ACTS: [HelicalTrackLinearizer.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/HelicalTrackLinearizer.cpp),
[ImpactPointEstimator.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/ImpactPointEstimator.cpp).
Maths: [2], [6].

## 8. Kalman vertex update

The vertex position from a prior and the linearised tracks, each with a weight $\omega_i$ (fit weight $\times$ track
weight $w_i$, for primary vertices $\times$ the score $p_i$ of §6.2). With

$$
W_i = (B_i^T G_i B_i)^{-1},\qquad G_i^B = G_i - G_i B_i W_i B_i^T G_i,
$$

the prior $(\mathbf{x}_p, C_p)$ ($C_p = \sigma_p^2I$, $\sigma_p^2$ = `initial_variance` = 1 cm², ACTS's $10^2$ mm²; the
beam spot has its own width per axis, §10):

$$
C_v^{-1} = C_p^{-1} + \sum_i\omega_i A_i^T G_i^B A_i,\qquad
\hat{\mathbf{x}} = C_v\Big(C_p^{-1}\mathbf{x}_p + \sum_i\omega_i A_i^T G_i^B(\mathbf{q}_i - \mathbf{c}_{0,i})\Big).
$$

This is the one-track-at-a-time Kalman update written as one sum (same result). Residual
$\mathbf{r}_i = \mathbf{q}_i - \mathbf{c}_{0,i} - A_i\hat{\mathbf{x}}$, and

$$
\chi^2 = (\hat{\mathbf{x}} - \mathbf{x}_p)^TC_p^{-1}(\hat{\mathbf{x}} - \mathbf{x}_p) + \sum_i\omega_i\,\mathbf{r}_i^T G_i^B\mathbf{r}_i,\qquad
\text{ndf} = 2\sum_i\omega_i - 3 .
$$

Each track's momentum refitted to the vertex: $\tilde{\boldsymbol{\pi}}_i = W_i B_i^T G_i\,\mathbf{r}_i$ (used for SV
momenta, §12).

**Sources** — Code: [vertexfit.py:VertexFit._kalman](../train/downstream/vertexing/vertexfit.py#L149),
[secondaryvertex.py:SecondaryVertices._vertex_momentum](../train/downstream/vertexing/secondaryvertex.py#L198).
ACTS: [KalmanVertexUpdater.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/KalmanVertexUpdater.cpp),
[KalmanVertexUpdater.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Vertexing/KalmanVertexUpdater.hpp).
Maths: [4], [5], [6].

## 9. Adaptive multi-vertex fit

Several vertices are fitted together; each track's weight is shared between the vertices it may belong to, so a
track pulled by two vertices counts mostly for the closer one.

Each vertex $v$ keeps its tracks' 3D impact $\mathbf{l}_i$ and weight $C_l^{-1}$ at its seed $\mathbf{s}_v$ (§7). In
each iteration, with temperature $T$:

1. Relinearise a vertex's tracks if it moved more than 0.05 cm in $x$-$y$ from its linearisation point
   (`max_dist_to_lin_point`).
2. Compatibility of track $i$ with vertex $v$ at its current position $\mathbf{x}_v$:
   $$
   \chi^2_{iv} = \mathbf{e}^T C_l^{-1}\mathbf{e},\qquad
   \mathbf{e} = \mathbf{l}_i - \big((\mathbf{x}_v - \mathbf{s}_v)\cdot\hat{\mathbf{U}},\ (\mathbf{x}_v - \mathbf{s}_v)\cdot\hat{\mathbf{V}}\big).
   $$
3. Annealed weight, over the vertices the track is linked to ($f_{iv} \in [0, 1]$: membership, §10), cut-off
   $\chi^2_c = 9$:
   $$
   \omega_{iv} = \frac{f_{iv}\,e^{-\chi^2_{iv}/2T}}{e^{-\chi^2_c/2T} + \sum_{v'}f_{iv'}\,e^{-\chi^2_{iv'}/2T}} ;
   $$
   $\omega \le 0.001$ (`fit_min_weight`) is set to 0.
4. Kalman update (§8) of every vertex with weights $\omega_{iv}w_i$ (primary vertices: $\omega_{iv}w_ip_i$).

Temperatures: one, $T = 1$ (as ACTS's example algorithm). The fit stops after the last temperature once every vertex's
shift satisfies $\Delta\mathbf{x}^T C_v^{-1}\Delta\mathbf{x} \le 0.01$ (`max_relative_shift`), or after 30 iterations.
With `shared=False` (SV seeds) the sum in the denominator has only the vertex's own term.

**Sources** — Code: [vertexfit.py:VertexFit.fit](../train/downstream/vertexing/vertexfit.py#L199),
[vertexfit.py:VertexFit.compatibility](../train/downstream/vertexing/vertexfit.py#L133),
[vertexfit.py:VertexFit._relinearise](../train/downstream/vertexing/vertexfit.py#L140),
[vertexfit.py:VertexFit.new_vertices](../train/downstream/vertexing/vertexfit.py#L85).
ACTS: [AdaptiveMultiVertexFitter.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/AdaptiveMultiVertexFitter.cpp),
[AdaptiveMultiVertexFitter.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Vertexing/AdaptiveMultiVertexFitter.hpp),
[AnnealingUtility.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Utilities/AnnealingUtility.cpp),
[ImpactPointEstimator.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/ImpactPointEstimator.cpp)
(3D compatibility).
Maths: [1], [3].

## 10. Primary vertices: adaptive multi-vertex finder

Vertices are found one at a time: seed a $z$ from the track density, attach compatible tracks, fit, keep or delete,
and repeat on the tracks not yet used. The settings default to ACTS's `AdaptiveMultiVertexFinderAlgorithm` (Gaussian
seeder), converted to cm.

**1. Seed** (Gaussian track density, over the unused tracks). Each track contributes a Gaussian in $z$ from its
$(d_0, z_0)$ covariance $\Sigma = \begin{pmatrix}c_{dd} & c_{dz}\\ c_{dz} & c_{zz}\end{pmatrix}$, $\det\Sigma = \Delta$:

$$
\ln\rho_i(z) = c_0 + c_1 z + c_2 z^2 + \ln\frac{w_i}{2\pi\sqrt\Delta},\qquad
c_0 = -\frac{d_0^2c_{zz} + z_0^2c_{dd} + 2d_0z_0c_{dz}}{2\Delta},\quad
c_1 = \frac{d_0c_{dz} + z_0c_{dd}}{\Delta},\quad
c_2 = -\frac{c_{dd}}{2\Delta},
$$

used only if $d_0^2/c_{dd} \le 3.5^2$ and only inside its window $c_0 + c_1z + c_2z^2 \ge -2\cdot12^2$. The density
$\sum_i\rho_i(z)$ is evaluated at each track's $z_0$ and after each of two Newton steps on its logarithm,
$z \leftarrow z + \rho\rho'/(\rho'^2 - \rho\rho'')$; the highest value wins (first in track order on ties). With a track
scorer (§6.2) $w_i$ is $w_ip_i$ here. The seed is $(b_x, b_y, z)$, which is also the vertex prior.

**Beam spot** (`beam_spot`, off by default). The prior of every primary vertex is then the beam spot instead: centre
$(b_x, b_y, z_b)$, widths $\sigma_{xy}$ in $x$ and $y$ and $\sigma_{z,b}$ in $z$ (`beam_spot_sigma_xy` 0.01 cm,
`beam_spot_z` 0, `beam_spot_sigma_z` 10 cm). It needs a beam whose position and width are known.

**2. Preselection** (membership $f_i$, soft, over all input tracks):

$$
f_i = S_\text{below}\big(\lvert z_{0,i} - z_\text{seed}\rvert;\ \Delta z\big)\cdot
S_\text{below}\Big(\sqrt{(d_0'/\sigma_{d_0'})^2 + (z_0'/\sigma_{z_0'})^2};\ 5\Big)\cdot p_i,
$$

with $\Delta z$ = 0.1 cm by default (`tracks_max_z_interval`, ACTS's) and 1 cm in the sPHENIX detector file: several times the TPC tracks' $z_0$
error (about 0.2 cm), so that a vertex keeps its tracks. $d_0', z_0'$ and their errors are from the perigee at the seed (§7); $p_i = 1$ without a track scorer. A track is linked if $f_i > 0.5$. If no track is
linked, the seed moves to the nearest unused track's $z_0$ (the prior stays); if still none, the search stops.

**3. Fit** the new vertex together with every kept vertex it shares linked tracks with (§9).

**4. Keep or delete.** The new vertex's linked, unused tracks with $\chi^2 < 18.42$ (`max_vertex_chi2`) leave the pool
(if there are none: its least compatible unused track, or else the unused track nearest in $z$). The vertex is kept if

* at least 2 such tracks,
* contamination $\sum_i\omega_i(1 - \omega_i)/\sum_i\omega_i^2 \le 0.5$,
* $\lvert z - z_k\rvert \ge 3\sqrt{\sigma_z^2 + \sigma_{z,k}^2}$ for every kept vertex $k$ (not merged).

Otherwise it is deleted and the vertices it was fitted with are refitted without it.

**5. Repeat** while at least 2 tracks are unused and fewer than `max_vertices` (10) are kept.

The **PV** is the first vertex kept. All kept vertices are output (`primary_vertices`) with each track's vertex.

**PV fallback.** Events where no vertex is kept are searched again with a looser preselection, step by step
(`fallback_preselection`: (z interval, significance) = (0.3 cm, 7), then (1 cm, 10)); vertices are still kept by the
rules of step 4. Off with `hard_cuts` or `pv_fallback=False`. With a track scorer these events are first searched again
without $p$ at the usual preselection, and the looser ones are without $p$ too: scores alone never lose a vertex that
the tracks give. `vertex_fallback_step` records the search that found the PV (0: the first, −1: none).

**Average fallback** (`average_fallback`; on in the sPHENIX detector file). An event with tracks and still no vertex,
also one with a single track, gets the average of its tracks on the beam line, after the SV search (it is too poor a PV
to measure SVs from). With $a_i = w_ip_i/\sigma_{z_0,i}^2$ and shares $h_i = a_i/\sum_ja_j$:

$$
\bar z = \sum_ih_iz_{0,i},\qquad
\sigma_{\bar z}^2 = \sum_ih_i^2\sigma_{z_0,i}^2\cdot\max\Big(1,\ \frac{\chi^2}{n - 1}\Big),\qquad
\chi^2 = \sum_i\frac{w_ip_i}{\max_j w_jp_j}\,\frac{(z_{0,i} - \bar z)^2}{\sigma_{z_0,i}^2} .
$$

Tracks that disagree thus state a large error. $x$ and $y$ are not measured (variance `initial_variance`).
`vertex_from_average` marks these events.

**Differs from ACTS:** soft membership cuts (§11); per-track weights $w$ (§6) and $p$ (§6.2) in the density and the fit;
the fallbacks (ACTS returns no vertex); a cap of `max_vertices`; lengths in cm. Without `beam_spot` there is no
beam-spot constraint, as in ACTS's shipped AMVF: the prior is the seed with 1 cm² in each coordinate.

**Sources** — Code: [primaryvertex.py:_density_seed](../train/downstream/vertexing/primaryvertex.py#L15),
[primaryvertex.py:PrimaryVertices._links](../train/downstream/vertexing/primaryvertex.py#L214),
[primaryvertex.py:PrimaryVertices._amvf](../train/downstream/vertexing/primaryvertex.py#L226),
[primaryvertex.py:PrimaryVertices.forward](../train/downstream/vertexing/primaryvertex.py#L146) (fallback),
[primaryvertex.py:PrimaryVertices._seed_and_prior](../train/downstream/vertexing/primaryvertex.py#L124) (beam spot),
[primaryvertex.py:PrimaryVertices.average_vertices](../train/downstream/vertexing/primaryvertex.py#L189), [hybridvertexhead.py:HybridVertexHead._primary_outputs](../train/downstream/vertexing/hybridvertexhead.py#L257) (PV).
ACTS: [AdaptiveMultiVertexFinder.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/AdaptiveMultiVertexFinder.cpp)
(`doSeeding`, `canRecoverFromNoCompatibleTracks`, `keepNewVertex`, `isMergedVertex`),
[AdaptiveMultiVertexFinder.hpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/include/Acts/Vertexing/AdaptiveMultiVertexFinder.hpp),
[GaussianTrackDensity.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/GaussianTrackDensity.cpp),
[TrackDensityVertexFinder.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/TrackDensityVertexFinder.cpp),
[AdaptiveMultiVertexFinderAlgorithm.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Examples/Algorithms/Vertexing/src/AdaptiveMultiVertexFinderAlgorithm.cpp)
and its [header](https://github.com/acts-project/acts/blob/v48.2.0/Examples/Algorithms/Vertexing/include/ActsExamples/Vertexing/AdaptiveMultiVertexFinderAlgorithm.hpp)
(the shipped settings).
Maths: [3], [10], [1].

## 11. Soft cuts

Every cut that decides track membership or an SV seed is a sigmoid, so gradients can flow through it:

$$
S_\text{below}(v; c) = \sigma\!\left(\frac{c - v}{\epsilon}\right),\qquad
S_\text{above}(v; c) = \sigma\!\left(\frac{v - c}{\epsilon}\right),
$$

with width $\epsilon$ = `cut_softness_cm` (0.005 cm), `cut_softness_sigma` (0.25 σ) or `cut_softness_hits` (1 hit).
A cut on a $\chi^2$ uses $\epsilon = 2\sqrt{\chi^2_c}\cdot0.25$ (0.25 σ expressed in $\chi^2$). NaN gives 0. With
`hard_cuts=True` the sigmoids become steps, which reproduces ACTS. The keep/delete decisions of §10 step 4 and the SV
selection of §12 step 4 stay hard.

**Differs from ACTS:** ACTS uses hard cuts throughout.

**Sources** — Code: [helix_tools.py:_soft_below](../train/downstream/vertexing/helix_tools.py#L35),
[vertexfit.py:VertexFit.width](../train/downstream/vertexing/vertexfit.py#L76).
ACTS: none (ACTS cuts are hard). Maths: —.

## 12. Secondary vertices

Displaced tracks are paired where their circles cross; each pair seeds a vertex fitted with the same machinery (§9).
The selection follows sPHENIX's `SecondaryVertexFinder` (written from its description, not its code).

**1. Candidates** (soft), from the tracks not used by the other primary vertices (their weight there $< 0.5$):

* at least `sv_min_track_hits` (20) TPC hits;
* displaced from the PV: with silicon hits, $\lvert d_0'\rvert > 0.02$ cm and $\lvert z_0'\rvert > 0.02$ cm at the PV
  (sPHENIX's cuts); TPC-only tracks (too coarse for those), compatibility with the PV $\chi^2_\text{PV} > 9$.

**2. Pair seeds.** For candidate circles $i, j$ (centres $\mathbf{c}_{1,2}$, radii $r_{1,2} = \lvert\rho\rvert$,
$d = \lvert\mathbf{c}_2 - \mathbf{c}_1\rvert$, $\hat{\mathbf{e}} = (\mathbf{c}_2 - \mathbf{c}_1)/d$), both intersections

$$
\mathbf{x}_\perp = \mathbf{c}_1 + a\hat{\mathbf{e}} \pm h\hat{\mathbf{e}}_\perp,\qquad
a = \frac{r_1^2 - r_2^2 + d^2}{2d},\quad h = \sqrt{r_1^2 - a^2}.
$$

At each, both helices give a point $\mathbf{x}_{1,2}$ (with $z = z_0 - \rho\operatorname{wrap}(\phi_\text{at} - \phi)\cot\theta$)
and tangent $\hat{\mathbf{u}}_{1,2}$. The tangent lines' closest approach, with
$\mathbf{w} = \mathbf{x}_1 - \mathbf{x}_2$, $b = \hat{\mathbf{u}}_1\cdot\hat{\mathbf{u}}_2$,
$d_k = \hat{\mathbf{u}}_k\cdot\mathbf{w}$:

$$
t_1 = \frac{b d_2 - d_1}{1 - b^2},\quad t_2 = \frac{d_2 - b d_1}{1 - b^2},\qquad
\text{DCA} = \lvert\mathbf{x}_1 + t_1\hat{\mathbf{u}}_1 - \mathbf{x}_2 - t_2\hat{\mathbf{u}}_2\rvert,
$$

and the seed is the midpoint of those two points. A seed passes if $\lvert\mathbf{x}_\perp\rvert < 40$ cm,
$\lvert z_1 - z_2\rvert < 1$ cm, DCA $< 0.5$ cm and its distance from the PV $> 0.2$ cm (all soft). The 32
(`sv_max_seeds`) passing seeds with the smallest DCA are fitted, also when that is fewer than the SVs kept (`max_sv_per_event`).

**3. Fit.** Each seed is fitted on its own (§9 with `shared=False`, guarded 3D impact) with its pair and the
candidates of $\chi^2 \le 9$ at the seed (soft).

**4. Selection.** Kept if at least 2 linked tracks have $\chi^2 < 18.42$, ndf $> 0$, $\chi^2/\text{ndf} \le 10$ and
decay length $> 0.2$ cm. Of SVs closer than 0.1 cm to each other only the lowest $\chi^2/\text{ndf}$ is kept;
of the rest, the 6 (`max_sv_per_event`) with the smallest seed DCA.

**5. Outputs** (KFParticle-style topology). With $\mathbf{L} = \mathbf{x}_\text{SV} - \mathbf{x}_\text{PV}$,
$\hat{\mathbf{L}} = \mathbf{L}/L$, and the tracks of weight $\ge 0.5$:

$$
\mathbf{p} = \sum_i\frac{(\cos\tilde\phi_i\sin\tilde\theta_i,\ \sin\tilde\phi_i\sin\tilde\theta_i,\ \cos\tilde\theta_i)}{\lvert\widetilde{q/p}_i\rvert},\qquad
\text{DIRA} = \frac{\hat{\mathbf{L}}\cdot\mathbf{p}}{\lvert\mathbf{p}\rvert},\qquad
\frac{L}{\sigma_L} = \frac{L}{\sqrt{\hat{\mathbf{L}}^T(C_\text{SV} + C_\text{PV})\hat{\mathbf{L}}}},
$$

with the refitted momenta $\tilde{\boldsymbol{\pi}}_i$ of §8; plus the seed's pair DCA.

**Differs from sPHENIX/ACTS:** soft candidate and seed cuts; the TPC-only displacement test by $\chi^2_\text{PV}$; helix
(not straight-line) intersections, tangents and 3D impact; the ACTS vertex fit (§9) for every seed.

**Sources** — Code: [secondaryvertex.py:SecondaryVertices.forward](../train/downstream/vertexing/secondaryvertex.py#L104),
[secondaryvertex.py:SecondaryVertices._sv_seeds](../train/downstream/vertexing/secondaryvertex.py#L62),
[secondaryvertex.py:SecondaryVertices.outputs](../train/downstream/vertexing/secondaryvertex.py#L176),
[secondaryvertex.py:SecondaryVertices._vertex_momentum](../train/downstream/vertexing/secondaryvertex.py#L198).
sPHENIX: [SecondaryVertexFinder.cc](https://github.com/sPHENIX-Collaboration/coresoftware/blob/master/offline/packages/trackreco/SecondaryVertexFinder.cc),
[SecondaryVertexFinder.h](https://github.com/sPHENIX-Collaboration/coresoftware/blob/master/offline/packages/trackreco/SecondaryVertexFinder.h)
(master branch; not pinned). ACTS: as §9.
Maths: decay-length significance and DIRA as in KFParticle [11]; vertex fit [1], [4].

## 13. Joint PV + SV refit

In events with a PV and at least one SV, the PV and its SVs are fitted together (§9 with shared weights, each vertex
keeping its own linked tracks). A track linked to both is shared by weight, which removes the SV's tracks' pull on
the PV. The PV and the SV outputs (§12 step 5, measured from the refitted PV) are then taken from this refit; the SV
selection is unchanged. Off with `refit_pv=False`, and with a track scorer (§6.2): its PV and SV fits use different track errors,
so the PV stays as found and the SVs are measured from it.

**Differs from ACTS / sPHENIX:** neither refits the PV with the SVs; this step is ours.

**Sources** — Code: [hybridvertexhead.py:HybridVertexHead._find_secondary](../train/downstream/vertexing/hybridvertexhead.py#L220).
ACTS: [AdaptiveMultiVertexFitter.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Core/src/Vertexing/AdaptiveMultiVertexFitter.cpp)
(the multi-vertex fit reused). Maths: [1].

## 14. ACTS reference run

The check against ACTS runs ACTS's own `AdaptiveMultiVertexFinderAlgorithm` (Gaussian seeder, as shipped) on the same
perigee tracks (mm) and compares its first vertex with HybridVertexHead's PV; `hard_cuts=True` is the like-for-like setting.

**Sources** — Code: [acts_vertexing.py:main](../scripts/acts/acts_vertexing.py#L23),
[compare_vertexing.py:main](../scripts/acts/compare_vertexing.py#L263).
ACTS: [AdaptiveMultiVertexFinderAlgorithm.cpp](https://github.com/acts-project/acts/blob/v48.2.0/Examples/Algorithms/Vertexing/src/AdaptiveMultiVertexFinderAlgorithm.cpp).
Maths: [12].

## 15. Training losses

What is trained, on the frozen backbone: the pure head by `train_vertex_reconstruction.py`
([vertex_reconstruction_trainer.py](../train/downstream/vertex_reconstruction_trainer.py)), the hybrid's track scorer
(§6.2) by [`train_track_scorer.py`](../train/downstream/train_track_scorer.py) on exported tracks. Both use AdamW
(weight decay $10^{-4}$, gradient norm clipped to 1). Lengths are in cm, $B$ is the number of events of a batch. The pure
head trains on batches of `--train_batch_size` (32) events and validates on batches of 1 (`valid_batch_size = 1`), with the same function
([vertex_reconstruction_trainer.py:_batch_losses](../train/downstream/vertex_reconstruction_trainer.py#L544)) for both.

### 15.1 Pure head (`PureVertexHead`)

Per event: $N$ real hits, $V$ vertex slots (`n_vertex_slots`, 10). Slot $k$ outputs

* $p_k$, $\bar p_k = 1 - p_k$: probability of real / empty (`vertex_class_probs`, softmax over 2 logits, index 1 = real),
* $q_{ki} \in (0, 1)$: probability that hit $i$ belongs to slot $k$ (`vertex_mask_probs`, a sigmoid per slot and hit;
  a softmax over slots with `softmax_mask`),
* $\boldsymbol{\mu}_k \in \mathbb{R}^3$: position (`vertex_position`), cm,
* $\boldsymbol{\ell}_k \in \mathbb{R}^3$: log of the position variance (`vertex_log_variance`), $\sigma_{k,c}^2 = e^{\ell_{k,c}}$, cm².

With `position_mode='vote'` each hit $i$ also outputs a vote $\mathbf{v}_i$ (cm) and $\boldsymbol{\lambda}_i$ (log variance, cm²).

**Sources** — Code: [purevertexhead.py:PureVertexHead](../train/downstream/vertexing/purevertexhead.py#L16),
[loss.py:compute_vertex_set_loss](../train/downstream/loss.py#L905),
[vertex_reconstruction_trainer.py:_batch_losses](../train/downstream/vertex_reconstruction_trainer.py#L544).

#### 15.1.1 Truth targets

Per event, from the per-hit truth ([downstream_util.py:get_vertex_label](../train/downstream/downstream_util.py#L84),
called by [vertex_reconstruction_trainer.py:_truth_labels](../train/downstream/vertex_reconstruction_trainer.py#L511)):

1. A hit counts if it is real and its particle's production vertex $(x, y)$ lies within `truth_radius` (CLI
   `--truth_radius`, default 1.0 cm) of the beam line $\mathbf{b}$.
2. Each particle (truth ID) has one origin: the production vertex of its first counted hit. Origins are rounded to a
   grid of `tolerance_cm` = $10^{-3}$ cm (`torch.round(origin / tolerance)`); particles with the same rounded origin
   form a cluster.
3. A cluster is a primary vertex if it holds at least `min_particles` = 2 primary particles (truth ID $\ge 0$). The
   primary vertices are ranked by their number of primary particles, most first (ties: the order of `torch.unique` over
   the rounded origins).
4. The truth set of an event is the $n_b$ primary vertices, each with
   * label 1 (real), the only class (the empty class is 0),
   * position $\mathbf{x}_g$: the mean of the origins of its primary particles (each particle once), cm,
   * mask $t_{gi} = 1$ if counted hit $i$ belongs to a primary particle of vertex $g$, else 0. A hit that is not counted,
     of a secondary particle (ID $< 0$) or of a particle in a cluster with fewer than 2 primary particles is in no mask.
     The masks are disjoint.

$n_b$ varies per event and can be 0 (every slot is then empty). The **truth PV** (`vertex_target`) is $\mathbf{x}_0$, the
vertex with the most primary particles; with no primary vertex it is the mean origin of the cluster with the most
particles (all IDs); with no counted hit the event has `vertex_valid = False` and its target is 0.

#### 15.1.2 Matching

Per event, a Hungarian assignment (`scipy.optimize.linear_sum_assignment`, minimum cost, no gradient) of the $V$ slots to
the $n_b$ truth vertices; $\min(V, n_b)$ pairs are matched, the other truth vertices (if $n_b > V$) are unmatched and not
in any loss. The cost of slot $k$ and truth vertex $g$:

$$
C_{kg} = -w_\text{cls}\,p_k
+ w_\text{dice}\,\Big(1 - \frac{2\sum_i q_{ki}t_{gi} + \varepsilon}{\sum_i q_{ki} + \sum_i t_{gi} + \varepsilon}\Big)
+ w_\text{foc}\,\frac{1}{N}\sum_i f(q_{ki}, t_{gi})
+ w_\text{pos}\sum_{c}\frac{\lvert\mu_{k,c} - x_{g,c}\rvert}{s_c},
$$

with $\varepsilon = 10^{-6}$, $f$ the focal term of §15.1.7, sums over the real hits, and

| symbol | value | default | set by |
|---|---|---|---|
| $w_\text{cls}$ | weight of `loss_matched_ce` | 0.5 | `pure_vertex_loss_matched_ce_weight` |
| $w_\text{dice}$ | weight of `loss_dice` | 1.0 | `pure_vertex_loss_dice_weight` |
| $w_\text{foc}$ | weight of `loss_focal` | 30.0 | `pure_vertex_loss_focal_weight` |
| $w_\text{pos}$ | `cost_position_weight` | 1.0 | `pure_vertex_cost_position_weight` |
| $s_c$ | the head's `position_scale` (cm) | $(1, 1, 10)$ | `pure_vertex_position_scale_xy`, `pure_vertex_position_scale_z` |

The class, dice and focal costs are thus the loss weights themselves (not independent settings). The class term uses
only $p_k$ (the weight of the matched cross-entropy); the position cost uses the L1 distance with each coordinate in
units of $s_c$ and is computed in float32. The cost is evaluated on the detached predictions.

**Sources** — Code: [loss.py:VertexHungarianMatcher](../train/downstream/loss.py#L867),
[loss.py:batch_dice_loss](../train/downstream/loss.py#L74), [loss.py:batch_focal_loss](../train/downstream/loss.py#L138),
[vertex_reconstruction_trainer.py:train](../train/downstream/vertex_reconstruction_trainer.py#L585) (matcher built).

#### 15.1.3 Terms with the matching

Every term below uses the matched pairs $\mathcal{M}_b = \{(k, g)\}$ of event $b$ and the unmatched slots
$\mathcal{U}_b$ of event $b$ ($V - \lvert\mathcal{M}_b\rvert$ slots); $M = \sum_b\lvert\mathcal{M}_b\rvert$. All sums are over
the batch and divided by the number of events $B$ (not by $M$), except `loss_vote`.

#### 15.1.4 `loss_matched_ce`

$$
L_\text{matched\,ce} = \frac1B\sum_b\sum_{(k, g)\in\mathcal{M}_b} -\ln(p_k + 10^{-6}).
$$

Weight 0.5 (`pure_vertex_loss_matched_ce_weight`). Summed over matched slots, no class weighting, no normalisation by the
number of matched slots. Source: [loss.py:compute_point_loss](../train/downstream/loss.py#L452).

#### 15.1.5 `loss_unmatched_ce`

$$
L_\text{unmatched\,ce} = \frac1B\sum_b\sum_{k\in\mathcal{U}_b} -\ln(\bar p_k + 10^{-6}).
$$

Weight 0.1 (`pure_vertex_loss_unmatched_ce_weight`). Over every unmatched slot of every event (events with $n_b = 0$:
all $V$ slots). Source: [loss.py:compute_point_loss](../train/downstream/loss.py#L452).

#### 15.1.6 `loss_dice`

$$
L_\text{dice} = \frac1B\sum_b\sum_{(k, g)\in\mathcal{M}_b}\Big(1 - \frac{2\sum_i q_{ki}t_{gi} + \varepsilon}{\sum_i q_{ki} + \sum_i t_{gi} + \varepsilon}\Big),
$$

$\varepsilon = 10^{-6}$, sums over the real hits (padding is zeroed in $q$ and $t$), $q$ the mask probabilities (soft Dice,
no squares). Weight 1.0 (`pure_vertex_loss_dice_weight`). Summed over matched pairs. Source:
[loss.py:matched_dice_loss](../train/downstream/loss.py#L104).

#### 15.1.7 `loss_focal`

$$
f(q, t) = t\,\alpha(1 - q)^\gamma\big(-\ln q\big) + (1 - t)(1 - \alpha)\,q^\gamma\big(-\ln(1 - q)\big),\qquad
L_\text{focal} = \frac1B\sum_b\sum_{(k, g)\in\mathcal{M}_b}\frac{1}{N_b}\sum_{i} f(q_{ki}, t_{gi}),
$$

$\alpha = 0.25$, $\gamma = 2$ (fixed in the code, not settings), $N_b$ the number of real hits of event $b$, the logarithms
as `binary_cross_entropy` (clamped at $-100$), computed in float32. Weight 30.0 (`pure_vertex_loss_focal_weight`). Mean
over hits, sum over matched pairs. Source: [loss.py:matched_focal_loss](../train/downstream/loss.py#L179).

#### 15.1.8 `loss_position`

Over the matched pairs, per coordinate $c$, with $r_{k,c} = \mu_{k,c} - x_{g,c}$ and $\beta$ = `position_beta`:

$$
L_\text{position} = \frac1B\sum_b\sum_{(k, g)\in\mathcal{M}_b}\sum_{c=1}^{3}
\operatorname{sg}\!\big[(\sigma_{k,c}^2)^\beta\big]\cdot\frac12\Big(\ell_{k,c} + \frac{r_{k,c}^2}{\sigma_{k,c}^2}\Big),
$$

where $\operatorname{sg}$ is stop-gradient: the factor $(\sigma^2)^\beta = e^{\beta\ell}$ is detached. Gaussian negative
log-likelihood without the $\tfrac12\ln2\pi$ constant ($\beta = 0$) and the $\beta$-NLL weighting otherwise. Summed over
matched slots and the three coordinates, divided by $B$; units: the residual is in cm, so $\sigma^2$ in cm² and the term
is dimensionless for $\beta = 0$. Weight 1.0 (`pure_vertex_loss_position_weight`). $\beta$ default 0.5 (CLI
`--position_beta`, `pure_vertex_position_beta`). Gradients reach $\boldsymbol{\mu}$ and $\boldsymbol{\ell}$ (and through
them the head). Source: [loss.py:compute_vertex_set_loss](../train/downstream/loss.py#L905).

#### 15.1.9 `loss_position_l1`

$$
L_\text{position\,l1} = \frac1B\sum_b\sum_{(k, g)\in\mathcal{M}_b}\sum_{c=1}^{3}\lvert\mu_{k,c} - x_{g,c}\rvert .
$$

Units cm (no per-axis scaling). Weight 1.0 (CLI `--position_l1_weight`, `pure_vertex_loss_position_l1_weight`). Summed
over matched slots and coordinates, divided by $B$. Source:
[loss.py:compute_vertex_set_loss](../train/downstream/loss.py#L905).

#### 15.1.10 `loss_vote`

Only with `position_mode='vote'` (else 0). Over the set $\mathcal{V}$ of real hits that lie in a truth mask (of any truth
vertex of their event, whether or not it is matched), with $\mathbf{x}(i)$ the position of the vertex that hit belongs to,
$r_{i,c} = v_{i,c} - x_c(i)$ and $\lambda_{i,c}$ the hit's log variance:

$$
L_\text{vote} = \frac{1}{\max(\lvert\mathcal{V}\rvert, 1)}\sum_{i\in\mathcal{V}}\sum_{c=1}^{3}
\operatorname{sg}\!\big[e^{\beta\lambda_{i,c}}\big]\cdot\frac12\Big(\lambda_{i,c} + \frac{r_{i,c}^2}{e^{\lambda_{i,c}}}\Big).
$$

The same likelihood as `loss_position` (same $\beta$, same detach), but for each hit's vote against its own true vertex,
independent of the slot matching; summed over the three coordinates, averaged over the voting hits of the whole batch
(not divided by $B$). Weight 1.0 (CLI `--vote_weight`, `pure_vertex_loss_vote_weight`). Source:
[loss.py:compute_vertex_set_loss](../train/downstream/loss.py#L905).

#### 15.1.11 Position and variance entering the loss

Both modes use $\sigma_c^2 \leftarrow \sigma_c^2 + \sigma_{\min,c}^2$ at the end (`torch.logaddexp(log_variance,
log_min_variance)`), with $\sigma_{\min} = $ `min_sigma_xy` (CLI `--min_sigma_xy`) for $x, y$ and `min_sigma_z` (CLI
`--min_sigma_z`) for $z$; default 0 (no floor). With $\mathbf{s} = (s_{xy}, s_{xy}, s_z)$ = `position_scale` (default
$(1, 1, 10)$ cm). The queries $\mathbf{u}_k$ are the refined slot embeddings.

**`query`** (default): $\boldsymbol{\mu}_k = \mathrm{MLP}_\text{pos}(\mathbf{u}_k)\odot\mathbf{s}$ and
$\ell_{k,c} = \mathrm{MLP}_\text{var}(\mathbf{u}_k)_c + 2\ln s_c$, i.e. $\sigma^2_{k,c} = e^{\mathrm{MLP}_c}s_c^2$.

**`vote`**: each hit $i$ (cylindrical radius $r_i$ and $z_i$ in cm from the normalised input, padded hits as a hit at
normalised 0) gives $(a_x, a_y, a_s, \lambda'_x, \lambda'_y, \lambda'_z) = \mathrm{MLP}_\text{vote}([\text{hit feature},
\text{normalised hit}])$ and

$$
v_{i,x} = s_{xy}a_x,\quad v_{i,y} = s_{xy}a_y,\quad
v_{i,z} = z_i - r_i a_s\ \ (\texttt{vote\_z\_from\_origin}\text{: } v_{i,z} = -r_i a_s),
$$

$$
\lambda_{i,x} = \lambda'_x + 2\ln s_{xy},\quad \lambda_{i,y} = \lambda'_y + 2\ln s_{xy},\quad \lambda_{i,z} = \lambda'_z + 2\ln r_i .
$$

(`vote_z_from_origin` is CLI `--vote_z_from_origin`, default off.) Each slot's position is the weighted mean of the votes
of the real hits, per coordinate, with $\varepsilon_v$ = `vote_eps` ($10^{-6}$):

$$
\omega_{kic} = \frac{q_{ki} + \varepsilon_v}{e^{\lambda_{i,c}}},\qquad
\mu_{k,c} = \frac{\sum_i\omega_{kic}v_{i,c}}{\sum_i\omega_{kic}},\qquad
\ell_{k,c} = \mathrm{MLP}_\text{var}(\mathbf{u}_k)_c - \ln\sum_i\omega_{kic},
$$

so $\sigma^2_{k,c} = e^{\mathrm{MLP}_c}/\sum_i\omega_{kic}$. No detach: the position loss reaches the votes, the mask
probabilities and the slot's variance factor. The slot variance floor above applies to the slot, not to a hit's vote
variance. The votes are computed once, from the hit features, and shared by the final and the auxiliary outputs.

**Sources** — Code: [purevertexhead.py:PureVertexHead.votes](../train/downstream/vertexing/purevertexhead.py#L85),
[purevertexhead.py:PureVertexHead.predict](../train/downstream/vertexing/purevertexhead.py#L101),
[detector.py:_unnormalize_hits](../train/downstream/vertexing/detector.py#L73).

#### 15.1.12 Total

For one output (final or auxiliary), with $w_t$ the weights above (`PURE_LOSS_WEIGHTS`):

$$
L = 0.5\,L_\text{matched\,ce} + 0.1\,L_\text{unmatched\,ce} + 1\cdot L_\text{dice} + 30\,L_\text{focal}
+ 1\cdot L_\text{position} + 1\cdot L_\text{position\,l1} + 1\cdot L_\text{vote}.
$$

Each weight is `pure_vertex_<term>_weight`; only `loss_position_l1` and `loss_vote` have a CLI flag. Each output has its
own matching.

* **Training**: $L$ of the final output plus $L$ of each auxiliary output, all with the same weights. The auxiliary
  outputs are the head's predictions before each refinement layer (`aux_list`, `num_refinement_layers` of them, 2 by
  default, so 3 outputs in all). They carry no votes, so their `loss_vote` is 0 (their positions in `vote` mode still
  come from the shared votes). The backpropagated loss is this sum, of one batch. The logged `Train_Loss` is the mean
  of it over the batches of the epoch.
* **Validation** (eval mode, no gradient): $L$ of the final output only, no auxiliary terms. The logged `Val_Loss` is
  the mean over the validation events (batch size 1) of the epoch; it is the value used for the best checkpoint and
  early stopping. The logged columns `loss_matched_ce` ... `loss_vote` are the validation means of the seven unweighted
  terms of the final output. With `--val_on_train` the validation set is the training set (and its terms are then the
  training set's).
* The training log has no per-term columns.

**Sources** — Code: [vertex_reconstruction_trainer.py:_batch_losses](../train/downstream/vertex_reconstruction_trainer.py#L544),
[vertex_reconstruction_trainer.py:PURE_LOSS_WEIGHTS](../train/downstream/vertex_reconstruction_trainer.py#L474),
[vertex_reconstruction_trainer.py:downstream_end_to_end_one_epoch](../train/downstream/vertex_reconstruction_trainer.py#L763),
[vertex_reconstruction_trainer.py:validate_end_to_end_one_epoch](../train/downstream/vertex_reconstruction_trainer.py#L787).

#### 15.1.13 Logged metrics that are not losses

**Reported PV** ([purevertexhead.py:pure_outputs](../train/downstream/vertexing/purevertexhead.py#L191)): a slot is a
vertex if $p_k \ge$ `real_threshold` (0.5, `pure_vertex_real_threshold`). The vertex slots are ordered by
$p_k\sum_{i\,\in\,\text{real}}q_{ki}$, largest first; the first `max_vertices` (10) are kept and the first is the PV
(`vertex_estimate`, position $\boldsymbol{\mu}_k$, covariance $\operatorname{diag}(e^{\boldsymbol{\ell}_k})$). The event has
a PV (`fit_is_valid`) if its best slot is a vertex.

**PV residual** per event with a PV and a valid truth: $\lVert\hat{\mathbf{x}}_\text{PV} - \mathbf{x}_0\rVert$ (3D, cm), with
$\mathbf{x}_0$ the truth PV of §15.1.1. `Train_PV_median_cm` / `Val_PV_median_cm` are the medians over the residuals of the
epoch (training: from the training-mode forward pass; validation: of the validation events). `Val_PV_rate` is the number of
validation residuals divided by the number of validation events (an event without a PV or without a valid truth is not
in it). The best-PV checkpoint is the epoch with the lowest `Val_PV_median_cm`
among those with `Val_PV_rate` of at least `min_pv_rate` (`--min_pv_rate`, default 0.9).

**Sources** — Code: [vertex_reconstruction_trainer.py:train](../train/downstream/vertex_reconstruction_trainer.py#L585),
[vertex_reconstruction_trainer.py:_batch_losses](../train/downstream/vertex_reconstruction_trainer.py#L544).

### 15.2 Track scorer of the hybrid head (`TrackScorer`)

Trained are the scorer's weights only. The backbone, the track finder and ACTS run once: `export_vertex_tracks.py` stores the
vertex fit's tracks (§6), their truth and the backbone's features per track, and training reads those.

**Truth of a track:** the particle that owns more than half of its hits, if one does. Its label is $y_i = 1$ if that
particle comes from a primary vertex of §15.1.1, else 0; $\mathbf{o}_i$ is where it was produced. Tracks without such a particle
have no label.

**Error likelihood** $\ell$, of a residual $r$ with stated error $\sigma$: a Student-t with $\nu = 4$ (`--dof`), whose
heavy tails keep wrong tracks from inflating the errors:

$$
\ell(r, \sigma) = \ln(c_\nu\sigma) + \frac{\nu + 1}{2}\ln\!\Big(1 + \frac{r^2}{\nu c_\nu^2\sigma^2}\Big) + \text{const},\qquad
\Big\langle\frac{(\nu + 1)x^2}{\nu c_\nu^2 + x^2}\Big\rangle_{x\sim N(0, 1)} = 1 .
$$

The width $c_\nu$ ($c_4 = 0.83$) makes $\ell$ lowest at the true $\sigma$ for Gaussian residuals; the plain Student-t
($c = 1$) would state errors 17% too small.

**Losses**, weight 1 each (`--pv_label_weight`, `--track_z_weight`, `--vertex_z_weight`):

$$
L = \underbrace{\big\langle\mathrm{BCE}(p_i, y_i)\big\rangle_i}_{\texttt{pv\_label}}
+ \underbrace{\big\langle\ell(z_i(\mathbf{o}_i) - o_{i,z},\ \sigma_{z,i})\big\rangle_i}_{\texttt{track\_z}}
+ \underbrace{\big\langle\ell(\hat z_g - x_{g,z},\ \sigma_{\hat z,g})\big\rangle_g}_{\texttt{vertex\_z}} .
$$

* `pv_label`: over the tracks with a label.
* `track_z`: over the tracks with a known origin; $z_i(\mathbf{o}_i)$ and its error (with $k$) from the perigee at the
  origin (§7). It trains $k$. Not for `kind small`, which has none.
* `vertex_z`: over the true primary vertices $g$ of the batch, each fitted once from its event's tracks without those of
  the event's other true vertices. Because of the $\ln\sigma$, scores cannot shrink to 0 to hide from the fit: the stated
  error would grow.

A term with nothing to score is 0.

**The single fit** of `vertex_z` ([vertexfit.py:VertexFit.fit_once](../train/downstream/vertexing/vertexfit.py#L180)): the seed and
memberships of §10, then the annealed fit of §9 for one vertex on its own, at least two passes, each linearised at the last
one's position. Gradients flow through the weights and the covariance, not through the seed or the
linearisation points. The search itself (keep, delete, repeat) has no gradient and is used only for validation and scoring.

**Variation.** Each training event is changed at random, so that the scorer tolerates a somewhat different detector
([variation.py:vary_tracks](../train/downstream/vertexing/variation.py#L70)): errors $\times f$, $f \in [1, 1.5]$, with $d_0$ and
$z_0$ smeared to match, by $\sqrt{f^2 - 1}$ of their true errors, 0.71 of the stated ones (`--vary_true_error_ratio`; measured on
simulation at `track_error_scale` 2.5); the stated errors alone up to 10% too large or small; the event moved by up to 0.02 cm in $x$ and
$y$ under a fixed beam line; 10% of the tracks dropped. The backbone's features are not varied.

**Schedule and selection.** Batches of 256 events; learning rate warmed up over 3 epochs to $10^{-3}$, then a cosine to
$10^{-5}$ over 60 epochs. After every epoch $S$ (§16) of the first 2,000 validation events, through the full finder,
decides the best epoch; 15 epochs without a better one start a 20-epoch anneal, then training stops. No validation event is
varied or trained on.

**Sources** — Code: [trackloss.py:track_losses](../train/downstream/vertexing/trackloss.py#L68),
[trackloss.py:error_nll](../train/downstream/vertexing/trackloss.py#L34),
[trackloss.py:true_vertex_residuals](../train/downstream/vertexing/trackloss.py#L51),
[primaryvertex.py:PrimaryVertices.single_vertex](../train/downstream/vertexing/primaryvertex.py#L133),
[trackexport.py:track_truth](../train/downstream/vertexing/trackexport.py#L32),
[train_track_scorer.py:train_epoch](../train/downstream/train_track_scorer.py#L123).

### 15.3 Comparison

| | pure | hybrid's track scorer |
|---|---|---|
| trained | all of `PureVertexHead` | `TrackScorer`; the vertex fit has no parameters |
| input | the backbone's features of every hit | the fit's tracks, optionally the backbone's features per track |
| supervised | slot set: class, hit masks, positions, variances (and votes) | each track's label and $z$ error, each true vertex's $z$ and its error |
| matching | Hungarian per event (cost of §15.1.2), each output | none (tracks by their particle) |
| terms | 7, weights 0.5, 0.1, 1, 30, 1, 1, 1 | 3, weight 1 each |
| normalisation | sums over matched / unmatched slots divided by $B$; focal mean over hits; `loss_vote` mean over voting hits | means over tracks, tracks and true vertices of the batch |
| events that contribute | all (an event without truth vertex adds unmatched terms) | all with a labelled track or a true vertex |
| best epoch by | validation loss; also the PV median | $S$ |

## 16. How a head is judged

From the reconstructed PV $\hat z$ and the true one $z$ of each event
([scores.py](../train/downstream/vertexing/scores.py)); only $z$ counts, the beam gives $x$ and $y$.

**Main score.** The share of the $n$ events with a true PV whose PV is close enough. A missed PV counts as a failure, so
finding fewer, easier vertices cannot raise it:

$$
S = \frac1n\sum_e\mathbb{1}\big[\lvert\hat z_e - z_e\rvert < 0.25\ \text{cm}\big],\qquad
\sigma_S = \sqrt{S(1 - S)/n}.
$$

With the average fallback (§10), $S$ is also given with those events counted as missed.

**Two heads on the same events.** The error of $S_B - S_A$ is the standard deviation over 1,000 bootstrap draws of the events,
the same draw for both heads. It is smaller than $\sigma_S$ suggests, since both fail on mostly the same events.

**Pull spread.** For residuals $r$ with stated errors $\sigma$, $u = r/\sigma$:
$1.4826\,\operatorname{median}\lvert u - \operatorname{median}u\rvert$: 1 for honest errors, below 1 for errors stated too
large. Its own error is $1.166/\sqrt n$ of it.

**SVs.** A reconstructed SV is real if it shares at least 2 tracks with a true SV, one per true SV; the others are fakes. A
true SV is an origin at least 0.1 cm from the PV, shared by the tracks of 2 or more particles that come from no
primary vertex.

**Success checks** of a scorer B against the baseline A (`score_vertices.py compare`): $S_B \ge 80\%$;
$S_B - S_A$ more than twice its error; at most 10% fewer real SVs than the untrained hybrid on the same events (`--untrained`);
the pull spreads of the PV $z$ and the SV decay length between 0.8 and 1.2. Within one error of its limit a check says
"can't tell"; the few SVs' pull spread fails only when more than twice its error outside.

**From simulation to data.** Exports of the same events with altered hits (beam moved 0.1 cm with the hits
kept at their radii, resolution
$\times$ 1.5, 10% of the hits lost: [variation.py:alter_hits](../train/downstream/vertexing/variation.py#L28)) show whether
a scorer survives those changes, before and after the self-calibration (§6.1): on none of them may $S$ be below the untrained
hybrid's by more than twice the paired error. `score_vertices.py average` checks that and gives the mean difference, its
error from the same events drawn in all sets. They do not show that it works on real data.

**Sources** — Code: [scores.py:score](../train/downstream/vertexing/scores.py#L82),
[scores.py:paired](../train/downstream/vertexing/scores.py#L116),
[scores.py:pull_spread](../train/downstream/vertexing/scores.py#L122),
[scores.py:match_svs](../train/downstream/vertexing/scores.py#L10),
[scores.py:checks](../train/downstream/vertexing/scores.py#L158).
ACTS: none. Maths: bootstrap [14].

## References

Licences: ACTS is MPL-2.0, KFParticle GPL-3.0, sPHENIX's coresoftware has no licence. This code is written from the
published maths below and the algorithms' descriptions, and checked against ACTS's output.

1. W. Waltenberger, R. Frühwirth, P. Vanlaer, *Adaptive vertex fitting*, J. Phys. G 34 (2007) N343.
   [doi:10.1088/0954-3899/34/12/N01](https://doi.org/10.1088/0954-3899/34/12/N01)
2. G. Piacquadio, *Identification of b-jets and investigation of the discovery potential of a Higgs boson in the
   WH → lνbb̄ channel with the ATLAS experiment*, PhD thesis, Freiburg (2010), CERN-THESIS-2010-027.
   [cds.cern.ch/record/1243771](https://cds.cern.ch/record/1243771)
3. G. Piacquadio, K. Prokofiev, A. Wildauer, *Primary vertex reconstruction in the ATLAS experiment at LHC*,
   J. Phys. Conf. Ser. 119 (2008) 032033. [doi:10.1088/1742-6596/119/3/032033](https://doi.org/10.1088/1742-6596/119/3/032033)
4. R. Frühwirth, *Application of Kalman filtering to track and vertex fitting*, Nucl. Instrum. Meth. A 262 (1987) 444.
   [doi:10.1016/0168-9002(87)90887-4](https://doi.org/10.1016/0168-9002(87)90887-4)
5. P. Billoir, R. Frühwirth, M. Regler, *Track element merging strategy and vertex fitting in complex modular
   detectors*, Nucl. Instrum. Meth. A 241 (1985) 115. [doi:10.1016/0168-9002(85)90523-6](https://doi.org/10.1016/0168-9002(85)90523-6)
6. P. Billoir, S. Qian, *Fast vertex fitting with a local parametrization of tracks*, Nucl. Instrum. Meth. A 311
   (1992) 139. [doi:10.1016/0168-9002(92)90859-3](https://doi.org/10.1016/0168-9002(92)90859-3)
7. G. Taubin, *Estimation of planar curves, surfaces, and nonplanar space curves defined by implicit equations, with
   applications to edge and range image segmentation*, IEEE Trans. PAMI 13 (1991) 1115.
   [doi:10.1109/34.103273](https://doi.org/10.1109/34.103273)
8. N. Chernov, *Circular and Linear Regression: Fitting Circles and Lines by Least Squares*, CRC Press (2010).
   [doi:10.1201/EBK1439835906](https://doi.org/10.1201/EBK1439835906)
9. W. E. Deming, *Statistical Adjustment of Data*, Wiley (1943).
10. ATLAS Collaboration, *Development of ATLAS Primary Vertex Reconstruction for LHC Run 3*, ATL-PHYS-PUB-2019-015
    (Gaussian track-density seeder and AMVF). [cds.cern.ch/record/2670380](https://cds.cern.ch/record/2670380)
11. S. Gorbunov, I. Kisel, *Reconstruction of decayed particles based on the Kalman filter*, CBM-SOFT-note-2007-003
    (2007); KFParticle source: [github.com/cbmsw/KFParticle](https://github.com/cbmsw/KFParticle)
12. X. Ai et al., *A Common Tracking Software Project*, Comput. Softw. Big Sci. 6 (2022) 8.
    [doi:10.1007/s41781-021-00078-8](https://doi.org/10.1007/s41781-021-00078-8),
    [arXiv:2106.13593](https://arxiv.org/abs/2106.13593)
13. P. J. Huber, *The behavior of maximum likelihood estimates under nonstandard conditions*, Proc. Fifth Berkeley
    Symp. Math. Statist. Prob. 1 (1967) 221.
14. B. Efron, *Bootstrap methods: another look at the jackknife*, Ann. Statist. 7 (1979) 1.
    [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)
