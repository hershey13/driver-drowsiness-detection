"""Train the yawn model + fusion on simulated drivers.
   python train_deploy.py          -> models.joblib       (30 s window, 60 s calibration = the validated setting)
   python train_deploy.py --fast   -> models_fast.joblib  (15 s window, 30 s calibration = quicker demo, slightly less accurate)
Swap in real labelled data here when you have it."""
import sys, joblib, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import drowsy.pipeline as pl
from drowsy.synth import make_session

fast = "--fast" in sys.argv
pl.WIN_S = 15.0 if fast else 30.0
calib = 30.0 if fast else 60.0
out = "models_fast.joblib" if fast else "models.joblib"
S = [make_session(9000 + i, calib_s=calib) for i in range(40)]
C = [pl.build_cache(s) for s in S]
ym = pl.fit_yawn_model(C)
X, Y = [], []
for s, c in zip(S, C):
    for te in pl.eval_times(s):
        r = pl.window_raw(s, c, te, pl.FULL, ym); y, pur, _, _ = pl.truth_for(s, te)
        if pur >= .75: X.append(pl.learned_vec(r, (c["cal"].blink_rate0, c["cal"].perclos0))); Y.append(y)
lr = make_pipeline(StandardScaler(), LogisticRegression(C=.5, class_weight="balanced", max_iter=1000)).fit(np.array(X), np.array(Y))
joblib.dump(dict(yawn=ym, fusion=lr), out); print("saved", out)