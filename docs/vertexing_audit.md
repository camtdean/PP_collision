# Vertexing audit (opened 2026-12-08)

Open items from the 2026-12-08 session on the vertex heads (Pure, Hybrid) and the FM4NPP backbone. Each item says
what is known, how it was checked, and what is still to do. Status: **open** / **fixed (uncommitted)** / **done**.

## 1. Training stops before the learning rate decays: fixed (uncommitted)

- Both heads of the Nov 13-20 run (`~/checkpoint/vertex_full_d70000.out` on gpuserver0) stopped at epoch 74 of 199.
  This was by design: stagnation is counted only from `early_stop_warmup` = 60, with patience 15.
- The cosine schedule spans 200 epochs (warmup 20). The last checkpoints hold a learning rate of 0.81 x max
  (hybrid 8.1e-4, pure 8.1e-5), so neither head was ever annealed.
- Fix in `train/downstream/vertex_reconstruction_trainer.py` (`_end_of_epoch`, `_anneal_lr`): when patience runs
  out, the learning rate is annealed to `min_lr` over `<prefix>anneal_epochs` (default 20, 0 = old behaviour), then
  the head stops. The anneal state is saved in checkpoints. Older checkpoints resume into an anneal after one epoch.
- Verified by replaying both real logs through the new code with the server's scheduler class: anneal from
  epoch 74 to 94, ending at `min_lr`; `anneal_epochs=0` stops at 74. Not yet run in a real training epoch.
- The file is byte-identical locally and on gpuserver0. The server backup is `/tmp/vertex_reconstruction_trainer.py.bak`.
- Versions: the laptop copy is on `34fb169` (2026-11-15) and gpuserver0's `/home/bmartin/PP_collision` on `40b2ec1`
  (2026-11-13; it lacks the `scripts/sphenix/` commits). The trainer is the same at both commits. Nothing is pushed.
  This audit file exists only on the laptop.
- **To do:** commit (both copies); a real run.

## 2. Hybrid is trained on one quantity and selected on another: done

- Training gradient: mean L1 over the events with a fitted PV only, with no term for missed PVs.
- Validation / checkpoint loss: adds 1.8 cm per missed PV, about 25x a typical residual.
- So selection rewarded acceptance. Val loss fell 0.68 -> 0.22 as the PV rate rose 0.64 -> 0.90, while the
  val median got worse (0.061 -> 0.071) and the train L1 rose (0.046 -> 0.11). The best-loss checkpoint was
  epoch 7, still in warmup. This is the "untrained Hybrid is better except in acceptance" symptom.
- Fix: Hybrid early-stops on, and selects `_checkpoint.pth` by, the val PV median among epochs with rate >= 0.85
  (`SELECT_ON`, `<prefix>select_on`). Its logged train loss is now per true-PV event with the penalty, as val is.
  The gradient is unchanged.
- **Closed (2026-12-22):** this training is gone. The hybrid's track scorer trains on every labelled track and on a fit
  of every true vertex, and is selected on S, the share of events with the PV within 0.25 cm in z, where a missed PV
  fails (vertexing_mathematics.md, 15.2 and 16).
- **Relaunch notes:** Pure can resume (`--resume`, about 21 epochs of anneal).

## 3. Backbone context issue: open, must be ruled out before relaunching

User's suspicion: a bug in FM4NPP limits the context the Pure head gets.

Ruled out (by reading the code, plus CPU tests of a randomly initialised `MambaGPT`):
- Padding leaking into real hits: collation pads at the end and the model is causal; diff 1.8e-7.
- Other events in the batch leaking in: diff 8e-7.
- Events cut into chunks: `chunk_training: false` in all configs.
- Random noise in features: none; the "Add slight noise" comment in `mambagpt.py:46` is stale.
- The old CPU-fallback bugs: fixed, as documented in `mamba2.py`; the server runs the fused kernel anyway.

Open leads, none checked on trained weights:
- **Causal reach.** A hit's features only see hits earlier in the serialization order. With random weights, a hit
  ~1500 positions back has no measurable effect (1e-7).
- **Features are layer increments.** `mambagpt.py:53` taps `feature.append(z)`, each layer's increment, not the
  running state `x`. `Mamba1GPT:96` has `#feature.append(x)` commented out. `pure_vertex_point_embed_scale`
  defaults to 0 and no config sets it, so the Pure head never sees hit coordinates directly. This is the best
  candidate for "Pure is worse than it should be".
- **Probe to write and run** (a short, read-only GPU job; ask before running): on the trained checkpoint,
  (a) the reach of a hit's influence vs distance per layer, (b) batch-size invariance under the kernel,
  (c) whether Pure's PV moves when an event is re-serialized.

## 4. Hit-count cut drops large events: open

`fm4npp/datasets/dataset.py:403` hard-codes `filter_data(high_thr = 3200)`: events with more than 3200 hits are
dropped from training and eval alike. This is a selection bias on busy events. Decide whether it should be a setting
and what the vertex eval should use.

## 5. ACTS failures feeding Hybrid: open

In the training run's ACTS worker summary, ~31% of propagations failed:
- 29M reached the maximum step count;
- ~31M hit B-field interpolation out of bounds (including Kalman refits);
- 8M had global-to-local failures.

Hybrid falls back to its hit fit for those tracks. Look at the step limit and the field map's extent.

## 6. AMVF (`vertexing/primaryvertex.py`, `vertexfit.py`): findings from measuring, open

From mutation tests on toy events (scratch harness, 2026-12-08). The package has no tests.
- `primaryvertex.py:149` `alive = alive & ~kept.all(dim=1)` carries real weight: without it, an event with more
  than `max_vertices` (10) vertices overwrites slot 0, the PV (12-vertex toy: PV 0.003 -> 4.004).
- The prior stays at the stale density seed when the seed moves (`:156-168`), as in ACTS v48. With
  sigma(z0) = 1 cm, this pulls the PV by 0.086 cm vs 0.005 cm with the prior moved. Design choice still open.
- Relinearisation on the transverse distance only (`vertexfit.py:183`) matches ACTS and changes z by <= 1e-5 cm.
  Not a bug.
- On clean events the following mutants survive, so tests are needed if this code changes: the guard above, the
  connected-vertex loop (`:181`, killed only by chain events), contamination's sum(w^2) (`:201`), and merge off.
- The exam on this code (4 questions, answer key verified) is set; its walkthrough and study note are still to do.

## 7. `track_chi2` of tracks outside the fit: done

Tracks with weight 0 got their `track_chi2` from a stand-in linearisation. They now use their own perigee and covariance,
linearised at the PV's seed as the fit's tracks (`HybridVertexHead._track_chi2`); NaN without a covariance.
