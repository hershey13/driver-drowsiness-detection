"""
Event detectors.

  paper_*     : re-implementation of the temporal stage of MG-YOLOv8 (Chen et al., J. Imaging 2025, 11(11):385)
                exactly as far as the paper specifies it (EWMA alpha=0.2, EAR threshold = min(mean of first two
                frames, 0.25) + hysteresis, MAR > 0.75, HPR > 10, frame-count windows).  Anything the paper does not
                specify (hysteresis width, min. segment lengths L_y / L_n, how HPR is differenced) is an explicit,
                documented assumption below.
  personal_*  : our replacements (per-driver calibration, speech-aware yawn model, pose-gated nods, seconds not frames).
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks


# ----------------------------------------------------------------------------- helpers
def ewma(x, alpha, nan_mode="keep"):
    """EWMA. nan_mode='keep' -> NaN stays NaN at lost frames; 'hold' -> last value is carried (paper has no
    face-lost handling, so the baseline replica uses 'hold')."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    prev = np.nan
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = prev if nan_mode == "hold" else np.nan
        else:
            prev = v if np.isnan(prev) else alpha * v + (1 - alpha) * prev
            out[i] = prev
    return out


def runs(mask):
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return np.stack([s, e], 1) if len(s) else np.empty((0, 2), int)


def hyst_below(x, enter, exit_):
    st, out = False, np.zeros(len(x), bool)
    for i, v in enumerate(x):
        if not np.isnan(v):
            if st and v > exit_: st = False
            elif (not st) and v < enter: st = True
        out[i] = st
    return out


def hyst_above(x, enter, exit_):
    st, out = False, np.zeros(len(x), bool)
    for i, v in enumerate(x):
        if not np.isnan(v):
            if st and v < exit_: st = False
            elif (not st) and v > enter: st = True
        out[i] = st
    return out


def _ffill(x):
    x = np.asarray(x, float).copy()
    idx = np.where(~np.isnan(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    y = x[idx]
    first = np.flatnonzero(~np.isnan(x))
    if len(first): y[: first[0]] = x[first[0]]
    return y


def _interp_nan(x):
    x = np.asarray(x, float).copy()
    ok = ~np.isnan(x)
    if ok.sum() == 0: return np.zeros_like(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])


def _intervals(t, dt, r):
    """frame runs -> (t_start, t_end) seconds"""
    if len(r) == 0: return np.empty((0, 2))
    return np.stack([t[r[:, 0]], t[np.minimum(r[:, 1] - 1, len(t) - 1)] + dt], 1)


# ----------------------------------------------------------------------------- paper replica
PAPER = dict(alpha=0.2, ear_cap=0.25, hyst=0.01, mar_thr=0.75, hpr_thr=10.0,
             Ly=45, Ln=3, min_closed=2, hpr_lag=30)   # Ly/Ln/hyst/hpr_lag/min_closed = our assumptions (frames @30fps)


def paper_detect(sess, params=None):
    """Frame-based detectors of the paper. Returns event intervals in seconds."""
    P = {**PAPER, **(params or {})}
    t, dt = sess.t, sess.dt
    ear = ewma(sess.ear, P["alpha"], "hold")
    mar = ewma(sess.mar, P["alpha"], "hold")
    pit = ewma(sess.pitch, P["alpha"], "hold")
    # EAR threshold: min(mean of first two frames, 0.25)   (paper, Sec. 3.2.2)
    thr = min(float(np.nanmean(sess.ear[:2])), P["ear_cap"])
    closed = hyst_below(ear, thr - P["hyst"], thr + P["hyst"])
    cr = runs(closed); cr = cr[(cr[:, 1] - cr[:, 0]) >= P["min_closed"]] if len(cr) else cr
    yr = runs(mar > P["mar_thr"]); yr = yr[(yr[:, 1] - yr[:, 0]) >= P["Ly"]] if len(yr) else yr
    # HPR = change of Euler angle over `hpr_lag` frames (paper: "change in Euler angles exceeds the HPR threshold")
    lag = P["hpr_lag"]
    hpr = np.abs(pit - np.concatenate([np.full(lag, pit[0]), pit[:-lag]]))
    nr = runs(hpr > P["hpr_thr"]); nr = nr[(nr[:, 1] - nr[:, 0]) >= P["Ln"]] if len(nr) else nr
    return dict(closures=_intervals(t, dt, cr), yawns=_intervals(t, dt, yr), nods=_intervals(t, dt, nr),
                ear_thr=thr)


# ----------------------------------------------------------------------------- calibration
@dataclass
class Calib:
    ear_open: float
    mar_base: float
    pitch_base: float
    blink_rate0: float      # blinks / min while alert
    perclos0: float         # closed fraction while alert (personal threshold)


def personal_closures(t, ear, ear_open, enter=0.72, exit_=0.82, alpha=0.35, min_dur=0.06):
    """Eye closure = EAR < 72 % of the driver's own open-eye EAR (hysteresis 82 %). Returns (t0, t1) seconds."""
    dt = float(np.median(np.diff(t)))
    e = ewma(ear, alpha, "keep") / ear_open
    r = runs(hyst_below(e, enter, exit_))
    if len(r) == 0: return np.empty((0, 2))
    iv = _intervals(t, dt, r)
    return iv[(iv[:, 1] - iv[:, 0]) >= min_dur]


def calibrate(sess):
    m = sess.t < sess.calib_s
    f = lambda a: a[m][np.isfinite(a[m])]
    ear, mar, pit = f(sess.ear), f(sess.mar), f(sess.pitch)
    ear_open = float(np.percentile(ear, 75))       # robust to blinks / squints
    mar_base = float(np.percentile(mar, 25))       # robust to a little talking
    pitch_base = float(np.median(pit))
    cl = personal_closures(sess.t[m], sess.ear[m], ear_open)
    valid_s = max(np.isfinite(sess.ear[m]).sum() * sess.dt, 1.0)
    dur = cl[:, 1] - cl[:, 0] if len(cl) else np.array([])
    return Calib(ear_open, mar_base, pitch_base, 60.0 * len(dur) / valid_s, float(dur.sum()) / valid_s)


# ----------------------------------------------------------------------------- speech-aware yawn model
YAWN_FEATS = ["duration", "plateau", "peak", "peaks_per_s", "eye_squeeze", "eye_mean"]


def yawn_candidates(sess, cal, thr=0.30, min_dur=0.8):
    """Candidate = MAR sustained > baseline+0.30 for >= 0.8 s.  Each candidate gets shape features that separate a
    yawn (long, plateau-shaped, no 3-6 Hz oscillation, eyes squeeze) from speech/singing/laughing."""
    t, dt = sess.t, sess.dt
    m = ewma(sess.mar, 0.3, "keep") - cal.mar_base
    er = ewma(sess.ear, 0.35, "keep") / cal.ear_open
    out = []
    for s, e in runs(np.nan_to_num(m, nan=-1) > thr):
        if (e - s) * dt < min_dur: continue
        seg = m[s:e]; peak = float(np.nanmax(seg))
        c0, c1 = int(np.searchsorted(t, t[s] - 2.0)), int(np.searchsorted(t, t[e - 1] + 2.0))
        ctx = _interp_nan(ewma(sess.mar[c0:c1], 0.5, "hold"))
        pk, _ = find_peaks(ctx, prominence=0.08)
        eseg = er[s:e]
        f = [(e - s) * dt, float(np.mean(seg >= 0.75 * peak)), peak, len(pk) / max((c1 - c0) * dt, 1e-3),
             float(np.nanmin(eseg)) if np.isfinite(eseg).any() else 1.0,
             float(np.nanmean(eseg)) if np.isfinite(eseg).any() else 1.0]
        out.append(dict(t0=float(t[s]), t1=float(t[e - 1] + dt), x=np.array(f)))
    return out


def label_candidates(cands, true_yawns):
    for c in cands:
        ov = sum(max(0.0, min(c["t1"], b) - max(c["t0"], a)) for a, b in true_yawns)
        c["y"] = int(ov >= 0.5 * (c["t1"] - c["t0"]))
    return cands


# ----------------------------------------------------------------------------- pose-aware nods
def personal_nods(sess, cal, peak_thr=12.0, min_dur=0.3, yaw_gate=20.0):
    """Nod = pitch rises >=12 deg above the driver's own resting pitch for >= 0.3 s with the head NOT turned
    sideways (|yaw| < 20 deg) -> glances at mirrors are excluded.  Also returns a per-frame head-down mask."""
    t, dt = sess.t, sess.dt
    p = ewma(sess.pitch, 0.4, "keep") - cal.pitch_base
    yw = ewma(sess.yaw, 0.4, "keep")
    above = hyst_above(p, 6.0, 3.0)
    ev = []
    for s, e in runs(above):
        if (e - s) * dt < min_dur: continue
        if np.nanmax(p[s:e]) < peak_thr: continue
        if np.nanmax(np.abs(yw[s:e])) >= yaw_gate: continue
        ev.append((t[s], t[e - 1] + dt))
    down = np.nan_to_num(p, nan=0.0) > peak_thr
    return np.array(ev).reshape(-1, 2), down
