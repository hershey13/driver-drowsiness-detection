"""Does training on a mix of clean + noisy drivers repair the S3 (noisy-camera) weakness?  Test drivers are the SAME S3 drivers."""
import pickle, numpy as np
from dataclasses import replace
from drowsy.synth import make_session
from drowsy.pipeline import *
D = pickle.load(open("results.pkl", "rb")); N = D["N"]; tuned = D["tuned"]
S1 = [make_session(1 + i, fps=30) for i in range(N)]
S3 = [make_session(201 + i, noise=2.0) for i in range(N)]
rng = np.random.default_rng(0)
AUG = [make_session(301 + i, noise=float(rng.uniform(1.3, 2.7))) for i in range(20)]     # disjoint seeds from S3
pool = S1 + AUG + S3
C = [build_cache(s, tuned) for s in pool]
tr, te = np.arange(N + 20), np.arange(N + 20, len(pool))
out = {}
for cfg in [FACTORIAL[0], FACTORIAL[2], FULL, LEAVE_ONE_OUT[0]]:
    for tag, tr_idx in [("clean-only training", np.arange(N)), ("clean + 20 noisy-augmented drivers", tr)]:
        if cfg is FACTORIAL[0] and tag != "clean-only training": continue
        res = run_config(cfg, pool, C, [(tr_idx, te)])
        S = summarize([res[i] for i in te], [pool[i] for i in te])
        out[(cfg.name, tag)] = S
        print(f"{cfg.name[:55]:55s} | {tag:36s} | macroF1={S['macro_f1']:.3f} recall={np.round(S['recall'],2)} alert-flagged={S['fa_any']*100:.0f}%")
pickle.dump({k: {m: v for m, v in S.items() if m in ("macro_f1", "cm", "cms", "recall", "fa_any")} for k, S in out.items()}, open("augment.pkl", "wb"))
a = out[(FULL.name, "clean-only training")]["cms"]; b = out[(FULL.name, "clean + 20 noisy-augmented drivers")]["cms"]
print("FULL: augmented vs clean-only, paired bootstrap ΔmacroF1 [95% CI]:", np.round(paired_bootstrap(a, b), 3))
p = out[(FACTORIAL[0].name, "clean-only training")]["cms"]
print("FULL(augmented) vs paper:", np.round(paired_bootstrap(p, b), 3))
