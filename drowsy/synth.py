"""
Landmark-level driver simulator.

WHY: the real benchmarks (YawDD, NTHU-DDD) cannot be downloaded in this sandbox, and the weaknesses
we want to test are about *signal handling* (per-driver baselines, speech vs yawn, frame-rate, fusion
weights) rather than about the face detector.  The simulator therefore generates EAR / MAR / head-pitch /
yaw time-series directly, in the *paper's* 68-point scale (closed-mouth MAR ~0.2-0.4, yawn > 0.7,
open-eye EAR ~0.19-0.36), with deliberately nasty confounders:

  * drivers differ a lot in resting EAR / MAR / blink rate               (individual differences)
  * fatigue shows up differently per driver (eyes vs yawns vs head)      (phenotypes -> multi-cue needed)
  * talking / singing / laughing with MAR peaks overlapping real yawns   (the paper's own failure case)
  * squinting episodes, slow lighting drift, landmark glitches, dropouts (real-camera noise)
  * glances and dashboard checks that look like head nods                (pose confounders)
  * optional mixed camera frame-rates (15/20/30 fps)

It is a *stress test of the logic*, not a substitute for real data — see README for how to run the same
engine on YawDD / NTHU-DDD landmark exports.
"""
import numpy as np
from scipy.signal import lfilter
from .session import Session


def _ss(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _add_pulse(arr, t, t0, rise, hold, fall, amp, mode="add"):
    i0 = int(np.searchsorted(t, t0))
    i1 = int(np.searchsorted(t, t0 + rise + hold + fall)) + 1
    if i0 >= len(t):
        return
    i1 = min(i1, len(t))
    tt = t[i0:i1]
    up = _ss((tt - t0) / max(rise, 1e-3))
    down = 1 - _ss((tt - (t0 + rise + hold)) / max(fall, 1e-3))
    p = amp * up * down
    if mode == "max":
        arr[i0:i1] = np.maximum(arr[i0:i1], p)
    else:
        arr[i0:i1] += p


def _ar1(rng, n, sigma, phi=0.6):
    w = rng.normal(0, sigma * np.sqrt(1 - phi ** 2), n)
    return lfilter([1.0], [1.0, -phi], w)


def make_session(seed, fps=None, calib_s=60.0, n_blocks=6, noise=1.0):
    rng = np.random.default_rng(seed)
    fps = float(fps if fps is not None else rng.choice([15, 20, 30]))
    # ---- state schedule: calibration (alert) then shuffled alert/fatigued/drowsy blocks ----
    order = list(rng.permutation([0, 1, 2])) + list(rng.permutation([0, 1, 2]))
    order = order[:n_blocks]
    blocks, cur = [(0.0, calib_s, 0)], calib_s
    for s in order:
        d = rng.uniform(70, 140)
        if blocks[-1][2] == s:
            blocks[-1] = (blocks[-1][0], cur + d, s)
        else:
            blocks.append((cur, cur + d, s))
        cur += d
    T = cur
    n = int(T * fps)
    t = np.arange(n) / fps
    state = np.zeros(n, np.int8)
    for b0, b1, s in blocks:
        state[(t >= b0) & (t < b1)] = s

    # ---- driver profile (large between-driver variation) ----
    P = dict(
        ear_open=rng.uniform(0.19, 0.36), ear_sigma=rng.uniform(0.008, 0.02) * noise,
        blink_rate=float(np.clip(rng.normal(16, 4.5), 7, 28)),
        mar_closed=rng.uniform(0.20, 0.40), yawn_amp=rng.uniform(0.45, 0.95),
        speech_amp=rng.uniform(0.12, 0.40), talk_frac=rng.uniform(0.05, 0.35),
        pitch0=rng.normal(0, 5), w=rng.uniform(0.25, 1.4, 3), fps=fps,
    )
    w_eye, w_yawn, w_head = P["w"]
    ev = dict(speech=[], yawn=[], nod=[], long_closure=[], blink=[])
    closure = np.zeros(n)          # 0..1 eyelid closure
    mar_ev = np.zeros(n)
    pitch_ev = np.zeros(n)
    yaw_ev = np.zeros(n)
    scale = np.ones(n)             # multiplicative eye-opening scale (droop, squint, drift)

    def rate(s, vals):
        return vals[s]

    for b0, b1, s in blocks:
        dur_min = (b1 - b0) / 60.0
        pois = lambda r: rng.poisson(max(r, 0) * dur_min)
        unif = lambda k: rng.uniform(b0, b1, k)
        # blinks
        br = P["blink_rate"] * (1 + [0, 0.45, 0.9][s] * w_eye)
        bdur_add = [0, 0.08, 0.18][s] * w_eye
        for t0 in unif(pois(br)):
            D = rng.uniform(0.10, 0.30) + bdur_add * rng.uniform(0.5, 1.2)
            D = min(D, 0.48)
            _add_pulse(closure, t, t0, D * .35, D * .2, D * .45, rng.uniform(.8, 1.0), "max")
            ev["blink"].append((t0, t0 + D))
        # long closures / micro-sleeps
        for t0 in unif(pois([0.0, 0.3, 2.5][s] * w_eye)):
            D = rng.uniform(0.6, 2.5)
            _add_pulse(closure, t, t0, .15, D, .25, rng.uniform(.85, 1.0), "max")
            ev["long_closure"].append((t0, t0 + D))
        # yawns (rare when alert)
        for t0 in unif(pois([0.05, 0.5 * w_yawn, 1.3 * w_yawn][s])):
            D = rng.uniform(3.0, 6.5)
            r_, f_ = rng.uniform(.6, 1.2), rng.uniform(.6, 1.2)
            amp = P["yawn_amp"] * rng.uniform(.9, 1.1)
            _add_pulse(mar_ev, t, t0, r_, max(D - r_ - f_, .3), f_, amp, "max")
            if rng.random() < 0.8:      # eyes squeeze / shut during a yawn
                a = rng.uniform(.9, 1.0) if rng.random() < .4 else rng.uniform(.25, .6)
                _add_pulse(closure, t, t0 + .2, r_ * .6, max(D - r_ - f_, .3), f_ * .8, a, "max")
            ev["yawn"].append((t0, t0 + D))
        # speech / singing
        frac = P["talk_frac"] * [1.0, 0.7, 0.3][s]
        gap_mean = 12.0 * (1 - frac) / max(frac, 1e-3)
        c = b0 + rng.exponential(gap_mean)
        while c < b1:
            D = rng.uniform(4, 20)
            t1 = min(c + D, b1 + 5)
            i0, i1 = int(np.searchsorted(t, c)), int(np.searchsorted(t, t1))
            if i1 - i0 > 4:
                tt = t[i0:i1] - c
                env = np.clip(np.minimum(tt, (t1 - c) - tt) / .25, 0, 1)
                amp = P["speech_amp"] * rng.uniform(.8, 1.15)
                if rng.random() < 0.75:   # talking: 3-6 Hz syllables
                    f = rng.uniform(3, 6)
                    ph = rng.uniform(0, 6.28, 3)
                    osc = .5 * (1 + np.sin(2 * np.pi * f * tt + ph[0] + .6 * np.sin(2 * np.pi * .37 * tt + ph[1])))
                    am = .65 + .35 * np.sin(2 * np.pi * .23 * tt + ph[2])
                    mar_ev[i0:i1] = np.maximum(mar_ev[i0:i1], amp * am * (.3 + .7 * osc) * env)
                else:                     # singing: sustained notes up to ~2 s
                    cur_t = c
                    while cur_t < t1 - .3:
                        nd = rng.uniform(.5, 2.0)
                        _add_pulse(mar_ev, t, cur_t, .12, nd, .15, amp * rng.uniform(.8, 1.4), "max")
                        cur_t += nd + rng.uniform(.1, .4)
                ev["speech"].append((c, t1))
            c = t1 + rng.exponential(gap_mean)
        # laughs / wide-open (short yawn look-alikes)
        for t0 in unif(pois(0.25)):
            D = rng.uniform(1.0, 2.0)
            _add_pulse(mar_ev, t, t0, .15, D, .25, P["speech_amp"] * rng.uniform(1.2, 2.6), "max")
        # head: nods and head-down holds
        for t0 in unif(pois([0.1, 0.8 * w_head, 3.0 * w_head][s])):
            tr, tf = rng.uniform(.4, .9), rng.uniform(.6, 1.5)
            _add_pulse(pitch_ev, t, t0, tr, rng.uniform(0, .5), tf, rng.uniform(14, 35))
            ev["nod"].append((t0, t0 + tr + tf))
        for t0 in unif(pois([0.0, 0.05 * w_head, 0.3 * w_head][s])):
            D = rng.uniform(2, 6)
            _add_pulse(pitch_ev, t, t0, .8, D, 1.0, rng.uniform(15, 30))
            ev["nod"].append((t0, t0 + D + 1.8))
        # confounders present in every state: dashboard checks, glances, squints
        for t0 in unif(pois(1.5)):
            _add_pulse(pitch_ev, t, t0, .25, rng.uniform(.3, .9), .3, rng.uniform(7, 15))
        for t0 in unif(pois(3.0)):
            D = rng.uniform(.8, 2.0)
            sg = rng.choice([-1, 1])
            _add_pulse(yaw_ev, t, t0, .3, D, .3, sg * rng.uniform(25, 55))
            _add_pulse(pitch_ev, t, t0, .3, D, .3, rng.uniform(-4, 8))
        for t0 in unif(pois(0.8)):
            _add_pulse(scale, t, t0, 1.0, rng.uniform(3, 12), 1.0, -rng.uniform(.08, .22))

    # state-dependent eyelid droop, smoothed across block transitions
    from scipy.ndimage import uniform_filter1d
    droop = np.array([1.0, 1 - .03 * w_eye, 1 - .10 * w_eye])[state]
    droop = uniform_filter1d(droop, size=max(int(10 * fps), 1), mode="nearest")
    drift = 1 + .04 * np.sin(2 * np.pi * t / rng.uniform(300, 900) + rng.uniform(0, 6.28)) \
              + .02 * np.sin(2 * np.pi * t / rng.uniform(60, 200) + rng.uniform(0, 6.28))
    floor = rng.uniform(.15, .30)
    ear = P["ear_open"] * (droop + (scale - 1.0)) * drift * (1 - (1 - floor) * np.clip(closure, 0, 1))
    ear = ear + _ar1(rng, n, P["ear_sigma"])
    mar = P["mar_closed"] + mar_ev + _ar1(rng, n, 0.012, .5)
    pitch = P["pitch0"] + pitch_ev + _ar1(rng, n, .7, .9) + np.cumsum(rng.normal(0, .004, n))
    yaw = yaw_ev + _ar1(rng, n, 1.5, .9)

    # landmark glitches + dropouts (face lost / sunglasses / occlusion)
    g = rng.random(n) < 0.002 * noise
    ear[g] *= rng.uniform(.3, .5, g.sum())
    g2 = rng.random(n) < 0.002 * noise
    mar[g2] += .3
    for _ in range(rng.poisson(0.015 * noise * T / 1.1)):
        d0 = rng.uniform(0, T - 2)
        m = (t >= d0) & (t < d0 + rng.uniform(.3, 2.0))
        ear[m] = mar[m] = pitch[m] = yaw[m] = np.nan
    return Session(t=t, ear=ear, mar=mar, pitch=pitch, yaw=yaw, fps=fps, calib_s=calib_s,
                   state=state, events=ev, driver=int(seed), profile=P)
