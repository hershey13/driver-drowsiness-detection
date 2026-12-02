"""Window features, fusion (paper rule vs learned), cross-validated evaluation."""
from dataclasses import dataclass, replace
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .events import (paper_detect, calibrate, personal_closures, yawn_candidates, label_candidates,
                     personal_nods, YAWN_FEATS)

WIN_S, STRIDE_S, WIN_FRAMES = 30.0, 5.0, 900     # the paper's own T=900 frames, S=150 frames @30 fps
PAPER_BASE = np.array([15, 5, 1, 3.])             # Table 2
PAPER_MAX = np.array([40, 50, 5, 10.])
PAPER_W = np.array([.10, .40, .30, .20])          # Table 3, group G4


@dataclass(frozen=True)
class Cfg:
    name: str
    eye: str = "paper"        # paper | personal      (closure threshold)
    yawn: str = "paper"       # paper | clf           (yawn detector)
    nod: str = "paper"        # paper | personal      (nod detector)
    win: str = "frames"       # frames | seconds
    norm: str = "static"      # static | personal     (normalisation of the rule-based index)
    fusion: str = "rule"      # rule | learned
    smooth: bool = False      # causal smoothing of window probabilities


# Factorial design: {paper-style, improved} detectors  x  {paper rule, re-fitted cut-offs, learned LR} fusion
P_DET = dict(eye="paper", yawn="paper", nod="paper", win="frames", norm="static")
I_DET = dict(eye="personal", yawn="clf", nod="personal", win="seconds", norm="personal")
FACTORIAL = [
    Cfg("B0  paper detectors + paper rule (= MG-YOLOv8 temporal stage)", **P_DET),
    Cfg("P-refit  paper detectors + re-fitted cut-offs", fusion="rule_refit", **P_DET),
    Cfg("P-learn  paper detectors + learned fusion", fusion="learned", **P_DET),
    Cfg("I-rule  improved detectors + paper rule", **I_DET),
    Cfg("I-refit  improved detectors + re-fitted cut-offs", fusion="rule_refit", **I_DET),
    Cfg("I-learn  improved detectors + learned fusion", fusion="learned", **I_DET),
    Cfg("FULL  improved detectors + learned fusion + smoothing", fusion="learned", smooth=True, **I_DET),
]
FULL = FACTORIAL[-1]
LEAVE_ONE_OUT = [
    replace(FULL, name="FULL - per-driver EAR calibration", eye="paper"),
    replace(FULL, name="FULL - speech-aware yawn model", yawn="paper"),
    replace(FULL, name="FULL - pose-gated nod detector", nod="paper"),
    replace(FULL, name="FULL - time-based windows (use frames)", win="frames"),
    replace(FULL, name="FULL - temporal smoothing", smooth=False),
]


# ------------------------------------------------------------------ per-session cache of detector outputs
def build_cache(sess, paper_params=None, cal=None, light=False):
    """light=True: paper detectors only (used to tune the baseline quickly)."""
    if light:
        pa = paper_detect(sess, paper_params); pc = pa["closures"]; pc = pc[pc[:, 0] < sess.calib_s] if len(pc) else pc
        cs = sess.calib_s
        pref = (60.0 * len(pc) / cs, float(np.sum(np.minimum(pc[:, 1], cs) - pc[:, 0])) / cs if len(pc) else 0.0)
        return dict(paper=pa, paper_ref=pref, down=np.zeros(len(sess.t), bool))
    cal = cal or calibrate(sess)
    cands = yawn_candidates(sess, cal)
    if sess.events:
        label_candidates(cands, sess.events["yawn"])
    nods, down = personal_nods(sess, cal)
    pa = paper_detect(sess, paper_params)
    pc = pa["closures"]; pc = pc[pc[:, 0] < sess.calib_s] if len(pc) else pc
    cs = max(sess.calib_s, 1e-9)
    pref = (60.0 * len(pc) / cs, float(np.sum(np.minimum(pc[:, 1], cs) - pc[:, 0])) / cs if len(pc) else 0.0)
    return dict(cal=cal, paper=pa, paper_ref=pref,
                closures=personal_closures(sess.t, sess.ear, cal.ear_open),
                cands=cands, nods=nods, down=down)


# ------------------------------------------------------------------ yawn model (speech vs yawn)
def fit_yawn_model(caches):
    X = [c["x"] for ch in caches for c in ch["cands"] if "y" in c]
    y = [c["y"] for ch in caches for c in ch["cands"] if "y" in c]
    if len(set(y)) < 2: return None
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=500))
    return m.fit(np.array(X), np.array(y))


def yawn_decisions(cands, model):
    if not cands: return np.zeros(0, bool)
    return model.predict(np.array([c["x"] for c in cands])).astype(bool) if model is not None else np.zeros(len(cands), bool)


# ------------------------------------------------------------------ window features
def _starts_in(iv, ts, te):
    return iv[(iv[:, 0] >= ts) & (iv[:, 0] < te)] if len(iv) else iv


def window_raw(sess, c, te, cfg, ymodel):
    t, dt = sess.t, sess.dt
    ts = te - WIN_S if cfg.win == "seconds" else te - WIN_FRAMES * dt
    i0, i1 = int(np.searchsorted(t, ts)), int(np.searchsorted(t, te))
    win_s = te - ts
    valid_s = max(np.isfinite(sess.ear[i0:i1]).sum() * dt, 1.0)
    denom = win_s if cfg.eye == "paper" else valid_s
    cl = c["paper"]["closures"] if cfg.eye == "paper" else c["closures"]
    cls = _starts_in(cl, ts, te)
    closed_t = float(np.sum(np.clip(np.minimum(cl[:, 1], te) - np.maximum(cl[:, 0], ts), 0, None))) if len(cl) else 0.0
    d = cls[:, 1] - cls[:, 0] if len(cls) else np.array([])
    if cfg.yawn == "paper":
        yw = _starts_in(c["paper"]["yawns"], ts, te)
    else:
        dec = yawn_decisions(c["cands"], ymodel)
        st = np.array([[k["t0"], k["t1"]] for k, ok in zip(c["cands"], dec) if ok]).reshape(-1, 2)
        yw = _starts_in(st, ts, te)
    nd = _starts_in(c["paper"]["nods"] if cfg.nod == "paper" else c["nods"], ts, te)
    seg = sess.ear[i0:i1]
    droop = float(np.nanmedian(seg) / c["cal"].ear_open) if (cfg.eye == "personal" and np.isfinite(seg).any()) else 1.0
    return dict(
        bf=60.0 * len(cls) / denom, perclos=min(closed_t / denom, 1.0),
        long_rate=60.0 * float((d >= 0.5).sum()) / denom, mean_closure=float(d.mean()) if len(d) else 0.0,
        yf=60.0 * len(yw) / denom, nf=60.0 * len(nd) / denom, droop=droop,
        headdown=float(np.mean(c["down"][i0:i1])) if i1 > i0 else 0.0, valid_frac=valid_s / win_s)


def rule_index(raw, ref, norm):
    """Paper's fatigue index F = sum_i W_i * normalise(X_i)  (Eq. 11-12, Tables 2-3)."""
    base, mx = PAPER_BASE.copy(), PAPER_MAX.copy()
    if norm == "personal":      # scale to the driver's own alert-state baseline instead of population constants
        b = max(ref[0], 8.0); base[0], mx[0] = b, b * 40 / 15
        base[1] = ref[1] * 100; mx[1] = base[1] + 45
    x = np.array([raw["bf"], raw["perclos"] * 100, raw["yf"], raw["nf"]])
    return float(np.clip((x - base) / (mx - base), 0, 1) @ PAPER_W)


def rule_level(F, raw, cuts=(.25, .45)):
    if raw["perclos"] > 0.4: return 2             # paper Algorithm 2: "driver is sleeping"
    return 0 if F < cuts[0] else 1 if F < cuts[1] else 2


def _ref(c, cfg):
    return (c["cal"].blink_rate0, c["cal"].perclos0) if cfg.eye == "personal" else c["paper_ref"]


LEARN_FEATS = ["blink_ratio", "d_perclos_pct", "long_rate", "mean_closure", "droop", "yawn_rate", "nod_rate", "head_down_pct"]


def learned_vec(raw, ref):
    return np.array([(raw["bf"] + 1) / (ref[0] + 1), 100 * (raw["perclos"] - ref[1]), raw["long_rate"],
                     raw["mean_closure"], raw["droop"], raw["yf"], raw["nf"], 100 * raw["headdown"]])


# ------------------------------------------------------------------ evaluation grid + truth
def eval_times(sess):
    return np.arange(sess.calib_s + WIN_S, sess.t[-1] - 1e-6, STRIDE_S)


def truth_for(sess, te):
    i0, i1 = int(np.searchsorted(sess.t, te - WIN_S)), int(np.searchsorted(sess.t, te))
    s = sess.state[i0:i1]
    cnt = np.bincount(s, minlength=3)
    sp = sum(max(0.0, min(b, te) - max(a, te - WIN_S)) for a, b in sess.events["speech"]) / WIN_S
    return int(cnt.argmax()), cnt.max() / max(len(s), 1), int(sess.state[min(i1, len(sess.state)) - 1]), sp


def _window_table(sess, c, cfg, ymodel):
    tes = eval_times(sess)
    raws = [window_raw(sess, c, te, cfg, ymodel) for te in tes]
    return tes, raws


def _fit_cuts(Fs, ys):
    """re-fit the two cut-offs of the paper's rule on training windows (weights stay the paper's)."""
    Fs, ys = np.array(Fs), np.array(ys); best, cuts = -1, (.25, .45)
    grid = np.linspace(0.0, 0.9, 46)
    for a in grid:
        for b in grid[grid > a]:
            p = np.where(Fs < a, 0, np.where(Fs < b, 1, 2))
            f = macro_f1_from_cm(confusion(ys, p))
            if f > best: best, cuts = f, (float(a), float(b))
    return cuts


def run_config(cfg, sessions, caches, folds):
    """Subject-wise CV: models are fitted on the training drivers of each fold only.
    Returns list (per session) of dict(te, y, purity, y_end, speech, pred, F)."""
    out = [None] * len(sessions)
    for tr, te_idx in folds:
        ymodel = fit_yawn_model([caches[i] for i in tr]) if cfg.yawn == "clf" else None
        lr, cuts = None, (.25, .45)
        if cfg.fusion in ("learned", "rule_refit"):
            X, Y = [], []
            for i in tr:
                tes, raws = _window_table(sessions[i], caches[i], cfg, ymodel)
                for te, r in zip(tes, raws):
                    y, pur, _, _ = truth_for(sessions[i], te)
                    if pur >= 0.75:
                        ref = _ref(caches[i], cfg)
                        X.append(learned_vec(r, ref) if cfg.fusion == "learned" else rule_index(r, ref, cfg.norm)); Y.append(y)
            if cfg.fusion == "learned":
                lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)).fit(np.array(X), np.array(Y))
            else:
                cuts = _fit_cuts(X, Y)
        for i in te_idx:
            s, c = sessions[i], caches[i]
            tes, raws = _window_table(s, c, cfg, ymodel)
            ref = _ref(c, cfg)
            pred, F, ps = [], [], None
            for r in raws:
                if cfg.fusion in ("rule", "rule_refit"):
                    f = rule_index(r, ref, cfg.norm); pred.append(rule_level(f, r, cuts)); F.append(f)
                else:
                    p = lr.predict_proba(learned_vec(r, ref).reshape(1, -1))[0]
                    if cfg.smooth: ps = p if ps is None else 0.6 * p + 0.4 * ps; p = ps
                    pred.append(int(np.argmax(p))); F.append(float(p[2]))
            tr_ = [truth_for(s, te) for te in tes]
            out[i] = dict(te=tes, y=np.array([a[0] for a in tr_]), purity=np.array([a[1] for a in tr_]),
                          y_end=np.array([a[2] for a in tr_]), speech=np.array([a[3] for a in tr_]),
                          pred=np.array(pred), F=np.array(F), fps=s.fps)
    return out


# ------------------------------------------------------------------ metrics
def confusion(y, p, k=3):
    m = np.zeros((k, k), int)
    np.add.at(m, (y, p), 1)
    return m


def macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    pr = tp / np.maximum(cm.sum(0), 1); rc = tp / np.maximum(cm.sum(1), 1)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return float(f.mean())


def summarize(res, sessions):
    clean = [r["purity"] >= 0.75 for r in res]
    cms = [confusion(r["y"][m], r["pred"][m]) for r, m in zip(res, clean)]
    cm = sum(cms)
    y = np.concatenate([r["y"][m] for r, m in zip(res, clean)])
    p = np.concatenate([r["pred"][m] for r, m in zip(res, clean)])
    sp = np.concatenate([r["speech"][m] for r, m in zip(res, clean)])
    alert = y == 0
    tp = np.diag(cm); rc = tp / np.maximum(cm.sum(1), 1); pr = tp / np.maximum(cm.sum(0), 1)
    # binary "any fatigue" (state>=1) -- the recall / F1 the paper says it still has to report
    yb, pb = (y >= 1), (p >= 1)
    bp = (yb & pb).sum() / max(pb.sum(), 1); br = (yb & pb).sum() / max(yb.sum(), 1)
    # per-driver accuracy
    acc = np.array([np.mean(r["y"][m] == r["pred"][m]) for r, m in zip(res, clean)])
    # latency to first Drowsy alert after each drowsy-block onset
    lat, miss = [], 0
    for r, s in zip(res, sessions):
        st = s.state
        on = np.flatnonzero((st[1:] == 2) & (st[:-1] != 2)) + 1
        for o in on:
            end = o + np.flatnonzero(st[o:] != 2)[0] if (st[o:] != 2).any() else len(st)
            t0, t1 = s.t[o], s.t[min(end, len(s.t) - 1)]
            hit = np.flatnonzero((r["te"] >= t0) & (r["te"] <= t1) & (r["pred"] == 2))
            if len(hit): lat.append(r["te"][hit[0]] - t0)
            else: miss += 1
    return dict(
        cm=cm, cms=cms, macro_f1=macro_f1_from_cm(cm), acc=float(np.trace(cm) / cm.sum()),
        recall=rc, precision=pr, bin_precision=float(bp), bin_recall=float(br),
        bin_f1=float(2 * bp * br / max(bp + br, 1e-9)),
        fa_drowsy=float(np.mean(p[alert] == 2)), fa_any=float(np.mean(p[alert] >= 1)),
        speech_fa=float(np.mean(p[alert & (sp >= .2)] >= 1)), nospeech_fa=float(np.mean(p[alert & (sp < .02)] >= 1)),
        drv_acc_mean=float(acc.mean()), drv_acc_std=float(acc.std()), drv_acc_min=float(acc.min()), drv_acc=acc,
        lat_median=float(np.median(lat)) if lat else float("nan"), miss_rate=miss / max(miss + len(lat), 1),
        n_windows=int(cm.sum()))


def paired_bootstrap(cms_a, cms_b, B=2000, seed=0):
    """Resample DRIVERS (the unit of independence). Returns mean and 95% CI of macro-F1(b) - macro-F1(a)."""
    rng = np.random.default_rng(seed); n = len(cms_a); d = []
    A, Bm = np.array(cms_a), np.array(cms_b)
    for _ in range(B):
        ix = rng.integers(0, n, n)
        d.append(macro_f1_from_cm(Bm[ix].sum(0)) - macro_f1_from_cm(A[ix].sum(0)))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def make_folds(n, k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(idx, k)
    return [(np.concatenate([parts[j] for j in range(k) if j != f]), parts[f]) for f in range(k)]


# ------------------------------------------------------------------ event-level evaluation
def _overlap(a, iv):
    return max((max(0.0, min(a[1], b[1]) - max(a[0], b[0])) for b in iv), default=0.0)


def _prf(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9))


def event_eval(sessions, caches, folds):
    """Detector-level precision/recall against ground-truth events (calibration period excluded).
    yawn FP are split into 'caused by speech/singing/laughing' and 'other'."""
    acc = {k: dict(tp=0, fp=0, fn=0, fp_speech=0) for k in
           ["yawn_paper", "yawn_ours", "nod_paper", "nod_ours", "closure_paper", "closure_ours"]}
    drv_closure = {"paper": [], "ours": []}
    for tr, te in folds:
        ym = fit_yawn_model([caches[i] for i in tr])
        for i in te:
            s, c = sessions[i], caches[i]; t0 = s.calib_s
            gt_y = [e for e in s.events["yawn"] if e[0] >= t0]
            gt_n = [e for e in s.events["nod"] if e[0] >= t0]
            gt_c = [e for e in s.events["blink"] + s.events["long_closure"] if e[0] >= t0]
            sp = s.events["speech"]
            dec = yawn_decisions(c["cands"], ym)
            dets = {
                "yawn_paper": (c["paper"]["yawns"], gt_y), "nod_paper": (c["paper"]["nods"], gt_n),
                "closure_paper": (c["paper"]["closures"], gt_c), "nod_ours": (c["nods"], gt_n),
                "closure_ours": (c["closures"], gt_c),
                "yawn_ours": (np.array([[k["t0"], k["t1"]] for k, ok in zip(c["cands"], dec) if ok]).reshape(-1, 2), gt_y)}
            for k, (d, gt) in dets.items():
                d = [x for x in d if x[0] >= t0]
                thr = 0.5 if k.startswith("yawn") else 0.02
                tp_d = [x for x in d if _overlap(x, gt) >= thr]
                fp_d = [x for x in d if _overlap(x, gt) < thr]
                fn = sum(1 for g in gt if _overlap(g, d) < thr)
                acc[k]["tp"] += len(tp_d); acc[k]["fp"] += len(fp_d); acc[k]["fn"] += fn
                if k.startswith("yawn"):
                    acc[k]["fp_speech"] += sum(1 for x in fp_d if _overlap(x, sp) > 0.3)
                if k.startswith("closure"):
                    drv_closure[k.split("_")[1]].append(_prf(len(tp_d), len(fp_d), fn)["f1"])
    out = {k: {**_prf(v["tp"], v["fp"], v["fn"]), "fp_speech": v["fp_speech"]} for k, v in acc.items()}
    out["closure_driver_f1"] = {k: dict(mean=float(np.mean(v)), min=float(np.min(v)), p10=float(np.percentile(v, 10))) for k, v in drv_closure.items()}
    return out
