"""Reproduces every number/figure in REPORT.md.  Usage:  python run_experiment.py  [--drivers 40]"""
import sys, json, time, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from drowsy.synth import make_session
from drowsy.events import PAPER
from drowsy.pipeline import *
from drowsy.pipeline import _prf
import pickle

ap = argparse.ArgumentParser(); ap.add_argument("--drivers", type=int, default=40); ap.add_argument("--out", default="results")
args = ap.parse_args(); N = args.drivers
t00 = time.time()


def log(*a): print(f"[{time.time()-t00:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- 1. fair baseline: tune what the paper leaves unspecified
log("tuning the baseline's unspecified parameters on 12 separate development drivers (30 fps) ...")
dev = [make_session(5000 + i, fps=30) for i in range(12)]
dev_folds = [(np.arange(0), np.arange(len(dev)))]
free = dict(hyst=[0.005, 0.01, 0.02], Ly=[20, 30, 45, 60], Ln=[3, 6, 10], hpr_lag=[15, 30, 45], min_closed=[1, 2, 3])
best = {k: PAPER[k] for k in free}


def dev_score(params):
    ca = [build_cache(s, params, light=True) for s in dev]
    return summarize(run_config(FACTORIAL[0], dev, ca, dev_folds), dev)["macro_f1"]


bscore = dev_score(best)
for _ in range(2):
    for k, vals in free.items():
        for v in vals:
            trial = {**best, k: v}; sc = dev_score(trial)
            if sc > bscore + 1e-9: best, bscore = trial, sc
log("baseline dev macro-F1 with paper defaults-as-assumed:", round(dev_score({k: PAPER[k] for k in free}), 3),
    "-> tuned:", round(bscore, 3), best)
PAPER_TUNED = best

# ---------------------------------------------------------------- 2. data
log("simulating drivers ...")
S1 = [make_session(1 + i, fps=30) for i in range(N)]                       # paper's regime: 30 fps
S2 = [make_session(101 + i) for i in range(N)]                             # 15/20/30 fps cameras
S3 = [make_session(201 + i, noise=2.0) for i in range(N)]                  # noisier camera, unseen at training time
caches = {k: [build_cache(s, PAPER_TUNED) for s in S] for k, S in [("S1", S1), ("S2", S2), ("S3", S3)]}
log("caches built")

scen = {
    "S1": dict(sessions=S1, caches=caches["S1"], folds=make_folds(N, 5), desc="30 fps, 5-fold subject-wise CV (baseline's home turf)"),
    "S2": dict(sessions=S2, caches=caches["S2"], folds=make_folds(N, 5), desc="mixed 15/20/30 fps, 5-fold subject-wise CV"),
    "S3": dict(sessions=S1 + S3, caches=caches["S1"] + caches["S3"], folds=[(np.arange(N), np.arange(N, 2 * N))],
               desc="train on S1 drivers, test on 2x-noisier unseen drivers"),
}
configs = FACTORIAL + LEAVE_ONE_OUT
R, SUM = {}, {}
for sk, sc in scen.items():
    for cfg in configs:
        res = run_config(cfg, sc["sessions"], sc["caches"], sc["folds"])
        if sk == "S3": res_t = res[N:]; sess_t = sc["sessions"][N:]
        else: res_t = res; sess_t = sc["sessions"]
        R[(sk, cfg.name)] = res_t
        SUM[(sk, cfg.name)] = summarize(res_t, sess_t)
    log(f"scenario {sk} done")

# ---------------------------------------------------------------- 3. event-level
EV = {sk: event_eval(scen[sk]["sessions"][:N] if sk != "S3" else scen[sk]["sessions"][N:],
                     scen[sk]["caches"][:N] if sk != "S3" else scen[sk]["caches"][N:],
                     scen[sk]["folds"] if sk != "S3" else make_folds(N, 5))
      for sk in ["S1", "S2", "S3"]}
log("event-level done")
pickle.dump(dict(SUM=SUM, EV=EV, N=N, desc={k: v["desc"] for k, v in scen.items()}, tuned=PAPER_TUNED), open(f"{args.out}.pkl", "wb"))

# ---------------------------------------------------------------- 4. tables
B0, FULLN = FACTORIAL[0].name, FULL.name
lines = []
def P(*a): lines.append(" ".join(str(x) for x in a))
for sk in ["S1", "S2", "S3"]:
    P(f"\n### Scenario {sk}: {scen[sk]['desc']}  ({N} drivers, {SUM[(sk, B0)]['n_windows']} clean 30-s windows)\n")
    P("| system | macro-F1 | ΔF1 vs paper [95% CI] | acc | recall A/F/D | alert→flagged | alert+speech→flagged | alert-no-speech→flagged | per-driver acc mean (min) | median latency to Drowsy | missed drowsy onsets |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for cfg in configs:
        S = SUM[(sk, cfg.name)]
        if cfg.name == B0: d = "—"
        else:
            m, lo, hi = paired_bootstrap(SUM[(sk, B0)]["cms"], S["cms"]); d = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        P(f"| {cfg.name} | {S['macro_f1']:.3f} | {d} | {S['acc']:.3f} | {'/'.join(f'{x:.2f}' for x in S['recall'])} | "
          f"{S['fa_any']*100:.0f}% | {S['speech_fa']*100:.0f}% | {S['nospeech_fa']*100:.0f}% | {S['drv_acc_mean']:.2f} ({S['drv_acc_min']:.2f}) | "
          f"{S['lat_median']:.0f}s | {S['miss_rate']*100:.0f}% |")
    P("\nLeave-one-out Δ (FULL minus variant), macro-F1 [95% CI over drivers]:\n")
    for cfg in LEAVE_ONE_OUT:
        m, lo, hi = paired_bootstrap(SUM[(sk, cfg.name)]["cms"], SUM[(sk, FULLN)]["cms"])
        P(f"- {cfg.name.replace('FULL - ', '')}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    S = SUM[(sk, FULLN)]; Sb = SUM[(sk, B0)]
    P(f"\nBinary 'any fatigue' (state ≥ Fatigued) — paper: precision {Sb['bin_precision']:.2f}, recall {Sb['bin_recall']:.2f}, F1 {Sb['bin_f1']:.2f}; "
      f"FULL: precision {S['bin_precision']:.2f}, recall {S['bin_recall']:.2f}, F1 {S['bin_f1']:.2f}")
P("\n### Detector-level (event) precision / recall vs ground truth, S1+S2+S3 pooled over test drivers\n")
P("| detector | paper: P / R / F1 | ours: P / R / F1 | paper false yawns caused by speech | ours |")
P("|---|---|---|---|---|")
def pool(key):
    tp = sum(EV[s][key]["tp"] for s in EV); fp = sum(EV[s][key]["fp"] for s in EV); fn = sum(EV[s][key]["fn"] for s in EV)
    sps = sum(EV[s][key]["fp_speech"] for s in EV)
    r = _prf(tp, fp, fn); return r, sps
for name in ["yawn", "nod", "closure"]:
    a, sa = pool(f"{name}_paper"); b, sb = pool(f"{name}_ours")
    P(f"| {name} | {a['precision']:.2f} / {a['recall']:.2f} / {a['f1']:.2f} | {b['precision']:.2f} / {b['recall']:.2f} / {b['f1']:.2f} | "
      f"{sa if name=='yawn' else '—'} of {a['fp'] if name=='yawn' else '—'} FPs | {sb if name=='yawn' else '—'} of {b['fp'] if name=='yawn' else '—'} FPs |")
for sk in EV:
    d = EV[sk]["closure_driver_f1"]
    P(f"\nEye-closure detection F1 per driver ({sk}): paper mean {d['paper']['mean']:.2f}, worst {d['paper']['min']:.2f}; ours mean {d['ours']['mean']:.2f}, worst {d['ours']['min']:.2f}")
open(f"{args.out}.md", "w").write("\n".join(lines)); print("\n".join(lines))

# ---------------------------------------------------------------- 5. figure
fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
names = ["B0 paper", "P-refit", "P-learn", "I-rule", "I-refit", "I-learn", "FULL"]
cols = ["#b0413e", "#d98f8c", "#d98f8c", "#8fb3d9", "#8fb3d9", "#3a78b5", "#1f4e79"]
x = np.arange(7); w = 0.27
for j, sk in enumerate(["S1", "S2", "S3"]):
    ax[0, 0].bar(x + (j - 1) * w, [SUM[(sk, c.name)]["macro_f1"] for c in FACTORIAL], w, label=f"{sk}", color=["#4c4c4c", "#7a7a7a", "#b5b5b5"][j])
ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(names, rotation=30, ha="right"); ax[0, 0].set_ylabel("macro-F1 (3 classes)")
ax[0, 0].set_title("Detectors × fusion: fixing only one half is not enough"); ax[0, 0].legend(title="scenario")
lo = ["B0", "−calibration", "−yawn model", "−pose nods", "−time windows", "−smoothing"]
for j, sk in enumerate(["S1", "S2", "S3"]):
    vals = [SUM[(sk, FULLN)]["macro_f1"] - SUM[(sk, FULLN)]["macro_f1"]] + [SUM[(sk, FULLN)]["macro_f1"] - SUM[(sk, c.name)]["macro_f1"] for c in LEAVE_ONE_OUT]
    ax[0, 1].bar(np.arange(1, 6) + (j - 1) * w, vals[1:], w, color=["#4c4c4c", "#7a7a7a", "#b5b5b5"][j], label=sk)
ax[0, 1].axhline(0, color="k", lw=.6); ax[0, 1].set_xticks(np.arange(1, 6)); ax[0, 1].set_xticklabels(lo[1:], rotation=30, ha="right")
ax[0, 1].set_ylabel("ΔmacroF1 lost when component removed"); ax[0, 1].set_title("Leave-one-out: what each fix is worth"); ax[0, 1].legend()
# speech FA
for j, sk in enumerate(["S1", "S2", "S3"]):
    ax[0, 2].bar(np.arange(2) + (j - 1) * w, [SUM[(sk, B0)]["speech_fa"] * 100, SUM[(sk, FULLN)]["speech_fa"] * 100], w, color=["#4c4c4c", "#7a7a7a", "#b5b5b5"][j], label=sk)
ax[0, 2].set_xticks([0, 1]); ax[0, 2].set_xticklabels(["paper", "FULL"]); ax[0, 2].set_ylabel("% of alert windows with talking flagged as fatigue")
ax[0, 2].set_title("Speech false alarms (paper's own failure case)"); ax[0, 2].legend()
# per-driver scatter S1
a = SUM[("S1", B0)]["drv_acc"]; b = SUM[("S1", FULLN)]["drv_acc"]
ax[1, 0].scatter(a, b, c="#1f4e79"); ax[1, 0].plot([0, 1], [0, 1], "k--", lw=.7); ax[1, 0].set_xlim(0, 1); ax[1, 0].set_ylim(0, 1)
ax[1, 0].set_xlabel("per-driver accuracy: paper"); ax[1, 0].set_ylabel("per-driver accuracy: FULL"); ax[1, 0].set_title("S1: each dot = one held-out driver")
for k, (nm, sk) in enumerate([("paper", B0), ("FULL", FULLN)]):
    cm = SUM[("S1", sk)]["cm"]; cmn = cm / cm.sum(1, keepdims=True)
    axx = ax[1, 1 + k]; axx.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): axx.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black")
    axx.set_xticks(range(3)); axx.set_yticks(range(3)); axx.set_xticklabels(["Alert", "Fatigued", "Drowsy"]); axx.set_yticklabels(["Alert", "Fatigued", "Drowsy"])
    axx.set_xlabel("predicted"); axx.set_ylabel("true"); axx.set_title(f"S1 confusion ({nm}), macro-F1 {SUM[('S1', sk)]['macro_f1']:.2f}")
plt.tight_layout(); plt.savefig(f"{args.out}.png", dpi=130)
json.dump({f"{k[0]} | {k[1]}": {m: (v.tolist() if hasattr(v, 'tolist') else v) for m, v in S.items() if m not in ("cms", "drv_acc")} for k, S in SUM.items()},
          open(f"{args.out}.json", "w"), indent=1, default=float)
log("done")
