# Fixing the shortcomings of MG-YOLOv8 driver-fatigue detection

**Paper chosen:** C. Chen et al., "Lightweight and Real-Time Driver Fatigue Detection Based on MG-YOLOv8 with Facial Multi-Feature Fusion", *J. Imaging* 11(11):385, 2025 (ref. [10] in your synopsis).
**Why this one:** it is the only paper in your table that already does what your synopsis proposes (multi-cue EAR/PERCLOS/MAR/head-pose + sliding window + adaptive threshold), so fixing its weaknesses *is* your research contribution. It also states its own future scope, which gives a principled to-do list.

## 1. Shortcomings (with where the evidence comes from)

| # | Shortcoming | Evidence |
|---|---|---|
| 1 | Fusion weights / cut-offs hand-tuned (12 candidate weightings) | Paper Table 3; conclusion says weights come from "empirical tuning" — **authors' future scope** |
| 2 | Speech counted as yawning | Conclusion says it "occasionally misclassifies speech-related mouth movements as yawning" — **authors' future scope**; Table 8: Conversation class is worst (91.8%) |
| 3 | No Recall / F1 | **authors' future scope** |
| 4 | Only 12 participants, all aged 20–25; sunglasses videos removed (320→298) | Sec. 4.4 |
| 5 | "Individual adaptation" is mostly nominal: only the EAR threshold is personalised, and it is initialised from the **first two frames** as `min(mean, 0.25)`; BF/PERCLOS/YF/NF normalisation (Table 2) and MAR=0.75 / HPR=10 are population constants | Sec. 3.2.2, Tables 1–2. For a driver whose resting EAR is ≈0.22 the threshold sits at the open-eye value, so PERCLOS is ~30 % even when alert (our simulation) |
| 6 | Weights tuned on the same YawDD set used for the headline accuracy; YawDD "fatigue" videos are yawning videos, not sleep-deprived drivers | Sec. 4.4 (weights ablation and evaluation use the same dataset); Sec. 4.2 (YawDD classes: silent / talking / yawning) |
| 7 | Frame-count windows (T=900, S=150) → behaviour depends on camera FPS | Sec. 3.2.2 |
| 8 | Nod = Euler-angle change > 10 with no pose gating → glances/mirror checks look like nods | Sec. 3.2.1, Table 1 |
| 9 | **Internal inconsistencies I found by recomputing from the paper's own tables** (run `python check_paper.py`): in Table 10, cases 4 and 6 have a status that disagrees with Algorithm 2's cut-offs given the reported F; case 7 has PERCLOS 0.48 > 0.4, which Algorithm 2 labels "sleeping" but is reported "Severe"; 6 of 12 reported F values are not reproducible within 0.03 from Tables 2–3 | possibly unit/rounding conventions I cannot see — treat as "could not reproduce", not "wrong" |

## 2. What was implemented (`drowsy/`)

| Fix | Module | Replaces |
|---|---|---|
| Per-driver calibration over the first 60 s: open-eye EAR (P75), closed-mouth MAR (P25), resting pitch; closure = EAR < 72 % of *own* open EAR; personal blink-rate / PERCLOS reference | `events.py: calibrate, personal_closures` | #5 |
| Speech-aware yawn model: candidate = MAR sustained above personal baseline; logistic regression on duration, plateau shape, peak, oscillation rate (3–6 Hz syllables), eye squeeze | `events.py: yawn_candidates`, `pipeline.py: fit_yawn_model` | #2 (paper's future scope) |
| Pose-gated nod detector relative to personal resting pitch; ignores head turns | `events.py: personal_nods` | #8 |
| Time-based (seconds) windows, valid-time normalisation, face-lost = unknown not "hold" | `pipeline.py: window_raw` | #7 |
| Learned fusion (multinomial LR on 8 personalised features incl. eyelid droop, long closures) + causal probability smoothing, subject-wise cross-validation, Recall/F1/false-alarm/latency reporting | `pipeline.py` | #1, #3, #6 (paper's future scope) |
| MediaPipe front-end, online monitor, webcam demo | `frontend.py, monitor.py, live_demo.py` | deployment |

The baseline is a re-implementation from the paper's text (not the authors' code). Parameters the paper leaves unspecified (hysteresis width, min. segment lengths, how HPR is differenced) were **tuned on 12 separate development drivers in the baseline's favour**: macro-F1 moved only 0.411 → 0.414, so these assumptions are not what handicaps it.

## 3. Results (simulated drivers — read section 4 first)

40 drivers per scenario, subject-wise 5-fold CV (models fitted on training drivers only), 95 % CIs from a paired bootstrap over drivers. Full tables: `results.md`; figure: `results.png`.

| | S1: 30 fps | S2: mixed 15/20/30 fps | S3: train clean → test 2× noisier camera |
|---|---|---|---|
| Paper-style (detectors + rule) macro-F1 | 0.469 | 0.433 | 0.437 |
| **FULL** macro-F1 | **0.654** | **0.675** | 0.599 (0.631 with noise-augmented training) |
| Δ vs paper [95 % CI] | +0.186 [+0.136, +0.235] | +0.242 [+0.195, +0.292] | +0.161 [+0.110, +0.212] |
| Binary "any fatigue" F1: paper → FULL | 0.79 → 0.85 | 0.72 → 0.84 | 0.71 → 0.84 |

**Detector-level (events vs ground truth, pooled):**
- Yawn: precision 0.70 → 0.96 at equal recall (0.95); 141 of the paper-style detector's 256 false yawns were caused by speech/singing/laughing, vs 11 of 28 for ours.
- Eye closure: F1 0.80 → 0.89; worst-driver F1 **0.00 → 0.84** (S1) — the first-two-frames threshold fails completely for some drivers.
- Nod: precision 0.41 → 0.65 but recall 0.99 → 0.82 (a real trade-off).

**Where the gain actually comes from (window-level, S1 / S2):**
- Replacing the hand-set fusion with a learned one, keeping the paper's detectors: +0.12 / +0.19 (the largest single effect).
- Improved detectors on top of learned fusion: +0.059 [+0.015, +0.102] / +0.050 [+0.018, +0.083].
- Re-fitting only the paper's cut-offs (keeping its weights) with the paper's detectors: +0.009 / +0.039 — i.e. the *weights*, not just the cut-offs, were the problem.
- Improved detectors **with the paper's fixed rule are worse than the paper** (0.376 vs 0.469 on S1): the hand-set cut-offs are tied to the old detectors' output scale. The fixes only pay off together.
- Leave-one-out: per-driver calibration is worth +0.055 [+0.019, +0.089] (S1) and +0.046 (S2). The yawn model, pose gating, time-based windows and smoothing are **statistically indistinguishable from zero at window level** (CIs include 0, or are ≤0.008) even though the yawn and nod fixes are large at event level — the learned fusion simply down-weights the noisy cues the old detectors produced. Time-based windows matter for FPS robustness: with mixed-FPS cameras, missed drowsy onsets rise 5 % → 11 % without them (S2).

## 4. What this does and does not show

- **It is a simulation I wrote.** I could not download YawDD / NTHU-DDD in this sandbox (network allow-list), so the comparison runs on a landmark-level simulator built to include the paper's own failure cases. A simulator written by me can favour methods whose assumptions I know; I limited this by using subject-wise CV, mixed phenotypes where fatigue shows up differently per driver, a tuned baseline, and a distribution-shift scenario — but **none of these numbers are claims about real drivers**, and they say nothing against the paper's 94.5 % on YawDD (a different task: YawDD "fatigue" = yawning).
- **S3 is a weakness.** Under a 2× noisier camera the full system loses to simpler variants (calibration estimated from 60 s of noisy signal hurts: −0.066 [−0.101, −0.033]; learned fusion trained on clean data over-flags). Noise-augmented training recovers +0.032 [+0.018, +0.048] of it, not all, and the test noise level lies inside the augmentation range, so even that is optimistic.
- **Absolute accuracy is modest** (macro-F1 ≈ 0.65; ~25 % of alert windows flagged). The simulator deliberately includes drivers whose fatigue is barely visible. Latency is *not* better than the paper's (median ≈ 20 s vs 15 s in S1) — the paper-style system is quicker partly because it flags 39 % of alert windows.
- **Calibration assumes the driver is alert at trip start.** A driver who starts drowsy gets a biased baseline (the paper's first-two-frames rule has the same weakness, worse).
- **Untested pieces:** the MediaPipe front-end, pitch sign convention and the webcam demo have never run on a real camera; the yawn/fusion models shipped in `models.joblib` are trained on simulated drivers and **must be re-fitted on real labelled data** (e.g. NTHU-DDD frame labels) before any real use. This is a research prototype, not a safety system.

## 5. Next steps to make it publishable
1. Export landmarks for YawDD/NTHU-DDD with `FaceSignals` → build `Session` objects → re-run `run_experiment.py`'s evaluation with real labels (the detector and CV code are data-agnostic).
2. Use a driver-held-out split on real data and report Recall/F1 per class (already supported).
3. Fix S3: noise-aware calibration (longer / robust calibration, shrinkage toward population priors).
