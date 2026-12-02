
### Scenario S1: 30 fps, 5-fold subject-wise CV (baseline's home turf)  (40 drivers, 4248 clean 30-s windows)

| system | macro-F1 | ΔF1 vs paper [95% CI] | acc | recall A/F/D | alert→flagged | alert+speech→flagged | alert-no-speech→flagged | per-driver acc mean (min) | median latency to Drowsy | missed drowsy onsets |
|---|---|---|---|---|---|---|---|---|---|---|
| B0  paper detectors + paper rule (= MG-YOLOv8 temporal stage) | 0.469 | — | 0.503 | 0.61/0.18/0.70 | 39% | 39% | 39% | 0.50 (0.31) | 15s | 10% |
| P-refit  paper detectors + re-fitted cut-offs | 0.478 | +0.009 [-0.016, +0.034] | 0.495 | 0.46/0.29/0.72 | 54% | 53% | 55% | 0.50 (0.26) | 14s | 10% |
| P-learn  paper detectors + learned fusion | 0.588 | +0.120 [+0.083, +0.155] | 0.597 | 0.73/0.39/0.66 | 27% | 27% | 26% | 0.60 (0.34) | 23s | 3% |
| I-rule  improved detectors + paper rule | 0.376 | -0.092 [-0.149, -0.033] | 0.444 | 0.98/0.10/0.26 | 2% | 3% | 2% | 0.44 (0.25) | 32s | 32% |
| I-refit  improved detectors + re-fitted cut-offs | 0.602 | +0.134 [+0.076, +0.195] | 0.596 | 0.60/0.57/0.62 | 40% | 40% | 38% | 0.60 (0.32) | 20s | 8% |
| I-learn  improved detectors + learned fusion | 0.647 | +0.179 [+0.130, +0.229] | 0.652 | 0.74/0.47/0.73 | 26% | 27% | 24% | 0.65 (0.39) | 18s | 1% |
| FULL  improved detectors + learned fusion + smoothing | 0.654 | +0.186 [+0.136, +0.235] | 0.660 | 0.75/0.47/0.75 | 25% | 27% | 24% | 0.66 (0.40) | 20s | 1% |
| FULL - per-driver EAR calibration | 0.599 | +0.131 [+0.093, +0.169] | 0.612 | 0.76/0.37/0.70 | 24% | 24% | 24% | 0.61 (0.39) | 24s | 3% |
| FULL - speech-aware yawn model | 0.654 | +0.186 [+0.139, +0.235] | 0.661 | 0.76/0.47/0.74 | 24% | 28% | 21% | 0.66 (0.40) | 20s | 1% |
| FULL - pose-gated nod detector | 0.658 | +0.189 [+0.141, +0.237] | 0.663 | 0.74/0.48/0.75 | 26% | 28% | 24% | 0.66 (0.38) | 20s | 1% |
| FULL - time-based windows (use frames) | 0.654 | +0.186 [+0.136, +0.235] | 0.660 | 0.75/0.47/0.75 | 25% | 27% | 24% | 0.66 (0.40) | 20s | 1% |
| FULL - temporal smoothing | 0.647 | +0.179 [+0.130, +0.229] | 0.652 | 0.74/0.47/0.73 | 26% | 27% | 24% | 0.65 (0.39) | 18s | 1% |

Leave-one-out Δ (FULL minus variant), macro-F1 [95% CI over drivers]:

- per-driver EAR calibration: +0.055 [+0.019, +0.089]
- speech-aware yawn model: -0.000 [-0.009, +0.009]
- pose-gated nod detector: -0.003 [-0.013, +0.005]
- time-based windows (use frames): +0.000 [+0.000, +0.000]
- temporal smoothing: +0.007 [-0.002, +0.017]

Binary 'any fatigue' (state ≥ Fatigued) — paper: precision 0.80, recall 0.77, F1 0.79; FULL: precision 0.87, recall 0.83, F1 0.85

### Scenario S2: mixed 15/20/30 fps, 5-fold subject-wise CV  (40 drivers, 4351 clean 30-s windows)

| system | macro-F1 | ΔF1 vs paper [95% CI] | acc | recall A/F/D | alert→flagged | alert+speech→flagged | alert-no-speech→flagged | per-driver acc mean (min) | median latency to Drowsy | missed drowsy onsets |
|---|---|---|---|---|---|---|---|---|---|---|
| B0  paper detectors + paper rule (= MG-YOLOv8 temporal stage) | 0.433 | — | 0.470 | 0.60/0.13/0.69 | 40% | 42% | 40% | 0.47 (0.24) | 23s | 16% |
| P-refit  paper detectors + re-fitted cut-offs | 0.473 | +0.039 [+0.015, +0.061] | 0.481 | 0.41/0.34/0.69 | 59% | 60% | 57% | 0.48 (0.24) | 22s | 16% |
| P-learn  paper detectors + learned fusion | 0.618 | +0.185 [+0.143, +0.229] | 0.619 | 0.70/0.45/0.71 | 30% | 28% | 29% | 0.62 (0.36) | 30s | 9% |
| I-rule  improved detectors + paper rule | 0.402 | -0.032 [-0.084, +0.020] | 0.459 | 0.97/0.09/0.33 | 3% | 5% | 3% | 0.46 (0.32) | 35s | 18% |
| I-refit  improved detectors + re-fitted cut-offs | 0.627 | +0.195 [+0.149, +0.241] | 0.623 | 0.66/0.54/0.68 | 34% | 36% | 34% | 0.62 (0.39) | 26s | 4% |
| I-learn  improved detectors + learned fusion | 0.667 | +0.235 [+0.187, +0.284] | 0.668 | 0.75/0.51/0.75 | 25% | 25% | 24% | 0.67 (0.38) | 21s | 4% |
| FULL  improved detectors + learned fusion + smoothing | 0.675 | +0.242 [+0.195, +0.292] | 0.675 | 0.76/0.52/0.76 | 24% | 25% | 23% | 0.68 (0.37) | 24s | 5% |
| FULL - per-driver EAR calibration | 0.629 | +0.197 [+0.152, +0.244] | 0.631 | 0.73/0.46/0.71 | 27% | 23% | 28% | 0.63 (0.34) | 26s | 5% |
| FULL - speech-aware yawn model | 0.667 | +0.234 [+0.188, +0.281] | 0.667 | 0.73/0.51/0.77 | 27% | 30% | 24% | 0.67 (0.37) | 24s | 5% |
| FULL - pose-gated nod detector | 0.677 | +0.245 [+0.197, +0.294] | 0.678 | 0.76/0.52/0.76 | 24% | 25% | 22% | 0.68 (0.39) | 25s | 4% |
| FULL - time-based windows (use frames) | 0.673 | +0.241 [+0.187, +0.293] | 0.675 | 0.77/0.51/0.75 | 23% | 20% | 24% | 0.68 (0.39) | 30s | 11% |
| FULL - temporal smoothing | 0.667 | +0.235 [+0.187, +0.284] | 0.668 | 0.75/0.51/0.75 | 25% | 25% | 24% | 0.67 (0.38) | 21s | 4% |

Leave-one-out Δ (FULL minus variant), macro-F1 [95% CI over drivers]:

- per-driver EAR calibration: +0.046 [+0.013, +0.081]
- speech-aware yawn model: +0.008 [+0.000, +0.017]
- pose-gated nod detector: -0.002 [-0.008, +0.003]
- time-based windows (use frames): +0.002 [-0.013, +0.017]
- temporal smoothing: +0.007 [+0.001, +0.014]

Binary 'any fatigue' (state ≥ Fatigued) — paper: precision 0.77, recall 0.68, F1 0.72; FULL: precision 0.87, recall 0.81, F1 0.84

### Scenario S3: train on S1 drivers, test on 2x-noisier unseen drivers  (40 drivers, 4265 clean 30-s windows)

| system | macro-F1 | ΔF1 vs paper [95% CI] | acc | recall A/F/D | alert→flagged | alert+speech→flagged | alert-no-speech→flagged | per-driver acc mean (min) | median latency to Drowsy | missed drowsy onsets |
|---|---|---|---|---|---|---|---|---|---|---|
| B0  paper detectors + paper rule (= MG-YOLOv8 temporal stage) | 0.437 | — | 0.466 | 0.67/0.16/0.59 | 33% | 30% | 38% | 0.47 (0.18) | 19s | 23% |
| P-refit  paper detectors + re-fitted cut-offs | 0.481 | +0.042 [+0.007, +0.075] | 0.479 | 0.44/0.40/0.61 | 56% | 52% | 61% | 0.48 (0.21) | 24s | 17% |
| P-learn  paper detectors + learned fusion | 0.658 | +0.220 [+0.172, +0.270] | 0.655 | 0.70/0.53/0.74 | 30% | 28% | 34% | 0.66 (0.40) | 27s | 3% |
| I-rule  improved detectors + paper rule | 0.473 | +0.035 [-0.020, +0.088] | 0.520 | 0.91/0.10/0.57 | 9% | 9% | 9% | 0.52 (0.28) | 25s | 16% |
| I-refit  improved detectors + re-fitted cut-offs | 0.630 | +0.193 [+0.138, +0.251] | 0.632 | 0.63/0.48/0.80 | 37% | 35% | 42% | 0.63 (0.31) | 20s | 4% |
| I-learn  improved detectors + learned fusion | 0.602 | +0.164 [+0.114, +0.214] | 0.619 | 0.63/0.34/0.91 | 37% | 34% | 40% | 0.62 (0.37) | 13s | 0% |
| FULL  improved detectors + learned fusion + smoothing | 0.599 | +0.161 [+0.110, +0.212] | 0.616 | 0.64/0.33/0.90 | 36% | 34% | 40% | 0.62 (0.37) | 15s | 0% |
| FULL - per-driver EAR calibration | 0.665 | +0.228 [+0.178, +0.281] | 0.662 | 0.72/0.53/0.74 | 28% | 24% | 34% | 0.66 (0.42) | 23s | 3% |
| FULL - speech-aware yawn model | 0.591 | +0.153 [+0.104, +0.203] | 0.608 | 0.62/0.33/0.89 | 38% | 36% | 41% | 0.61 (0.37) | 15s | 1% |
| FULL - pose-gated nod detector | 0.597 | +0.160 [+0.108, +0.211] | 0.615 | 0.64/0.33/0.90 | 36% | 34% | 41% | 0.61 (0.37) | 14s | 0% |
| FULL - time-based windows (use frames) | 0.594 | +0.157 [+0.104, +0.210] | 0.608 | 0.60/0.36/0.89 | 40% | 39% | 43% | 0.61 (0.37) | 19s | 3% |
| FULL - temporal smoothing | 0.602 | +0.164 [+0.114, +0.214] | 0.619 | 0.63/0.34/0.91 | 37% | 34% | 40% | 0.62 (0.37) | 13s | 0% |

Leave-one-out Δ (FULL minus variant), macro-F1 [95% CI over drivers]:

- per-driver EAR calibration: -0.066 [-0.101, -0.033]
- speech-aware yawn model: +0.009 [-0.001, +0.019]
- pose-gated nod detector: +0.002 [-0.005, +0.009]
- time-based windows (use frames): +0.005 [-0.010, +0.019]
- temporal smoothing: -0.003 [-0.010, +0.005]

Binary 'any fatigue' (state ≥ Fatigued) — paper: precision 0.79, recall 0.65, F1 0.71; FULL: precision 0.82, recall 0.86, F1 0.84

### Detector-level (event) precision / recall vs ground truth, S1+S2+S3 pooled over test drivers

| detector | paper: P / R / F1 | ours: P / R / F1 | paper false yawns caused by speech | ours |
|---|---|---|---|---|
| yawn | 0.70 / 0.95 / 0.81 | 0.96 / 0.95 / 0.95 | 141 of 256 FPs | 11 of 28 FPs |
| nod | 0.41 / 0.99 / 0.58 | 0.65 / 0.82 / 0.72 | — of — FPs | — of — FPs |
| closure | 0.83 / 0.77 / 0.80 | 0.84 / 0.96 / 0.89 | — of — FPs | — of — FPs |

Eye-closure detection F1 per driver (S1): paper mean 0.80, worst 0.00; ours mean 0.94, worst 0.84

Eye-closure detection F1 per driver (S2): paper mean 0.82, worst 0.45; ours mean 0.94, worst 0.84

Eye-closure detection F1 per driver (S3): paper mean 0.69, worst 0.06; ours mean 0.82, worst 0.52