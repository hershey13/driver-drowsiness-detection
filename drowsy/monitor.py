"""Online driver monitor: feed (t, ear, mar, pitch, yaw) per frame, get a state every `stride` s after calibration.
Faster recovery: (1) state is re-evaluated every 2 s instead of 5 s, (2) if the model says 'calmer than the current
state' twice in a row, the old state is dropped immediately instead of being averaged away.
Low-light robustness: (3) events (yawns / nods / long closures) are counted even while the state is 'Unknown',
(4) the real camera frame rate is measured (webcams drop to ~15 fps in the dark), (5) the face-visible threshold is lower.
"""

import warnings
import numpy as np
from . import pipeline as _pl
from .session import Session, STATE_NAMES
from .events import calibrate
from .pipeline import build_cache, window_raw, learned_vec, yawn_decisions, FULL

warnings.filterwarnings("ignore", category=RuntimeWarning)


class OnlineMonitor:
    def __init__(
        self,
        models,
        fps=30.0,
        calib_s=60.0,
        buffer_s=45.0,
        stride=2.0,
        fast_recovery=True,
        min_valid=0.35,
    ):
        self.ymodel, self.lr = models["yawn"], models["fusion"]
        self.fps, self.calib_s, self.buffer_s, self.stride, self.fast = (
            fps,
            calib_s,
            buffer_s,
            stride,
            fast_recovery,
        )
        self.min_valid, self.last_valid = (
            min_valid,
            1.0,
        )  # min share of the window with a visible face; last measured share
        self.rows, self.cal, self.t0, self.next_eval, self.ps, self.calm = (
            [],
            None,
            None,
            None,
            None,
            0,
        )
        self.events = dict(
            blinks=[], long=[], yawns=[], nods=[]
        )  # unique events so far: (start_time, duration)
        self.last_raw, self.last_win_s, self.cal_yaw_base, self._cal_yaw = (
            None,
            None,
            0.0,
            [],
        )
        self.cal_mar_base, self._cal_mar = (
            0.0,
            [],
        )  # driver's own closed-mouth MAR (median over calibration)
        self.last_cands, self.last_yawn_ok = (
            0,
            0,
        )  # debug: yawn candidates found / accepted in the last window

    def _add(self, kind, t0, dur):
        lst = self.events[kind]
        tol = (
            2.5 if kind == "yawns" else 0.25
        )  # same yawn seen by two detectors -> count once
        if all(abs(t0 - x[0]) > tol for x in lst[-40:]):
            lst.append((float(t0), float(dur)))

    def _collect(self, c, te):
        lo = te - _pl.WIN_S
        for a, b in c["closures"]:
            if a >= lo and b <= te - 1.0:
                self._add("blinks" if b - a < 0.5 else "long", a, b - a)
        dec = yawn_decisions(c["cands"], self.ymodel)
        self.last_cands, self.last_yawn_ok = len(c["cands"]), int(
            sum(bool(x) for x in dec)
        )
        for k, ok in zip(c["cands"], dec):
            if ok and k["t0"] >= lo and k["t1"] <= te - 0.5:
                self._add("yawns", k["t0"], k["t1"] - k["t0"])
        for a, b in c["nods"]:
            if a >= lo and b <= te - 0.5:
                self._add("nods", a, b - a)

    def _real_fps(self, t):
        """Measured frame rate of the rows (the camera slows down in the dark). Falls back to the nominal fps."""
        if len(t) < 10 or t[-1] - t[0] <= 0:
            return self.fps
        return float(np.clip((len(t) - 1) / (t[-1] - t[0]), 5.0, 60.0))

    def _session(self, rows, calib_s):
        a = np.array(rows, float)
        return Session(
            t=a[:, 0],
            ear=a[:, 1],
            mar=a[:, 2],
            pitch=a[:, 3],
            yaw=a[:, 4],
            fps=self._real_fps(a[:, 0]),
            calib_s=calib_s,
        )

    def update(self, t, ear, mar, pitch, yaw):
        """Returns None, ('calibrating', fraction), ('calibrated', cal) or ('state', name, probabilities)."""
        if self.t0 is None:
            self.t0 = t
        self.rows.append((t, ear, mar, pitch, yaw))
        if self.cal is None:
            if np.isfinite(yaw):
                self._cal_yaw.append(yaw)
            if np.isfinite(mar):
                self._cal_mar.append(mar)
            if t - self.t0 < self.calib_s:
                return ("calibrating", (t - self.t0) / self.calib_s)
            self.cal = calibrate(self._session(self.rows, self.calib_s))
            self.cal_yaw_base = (
                float(np.median(self._cal_yaw)) if self._cal_yaw else 0.0
            )
            self.cal_mar_base = (
                float(np.median(self._cal_mar)) if self._cal_mar else 0.0
            )
            self.next_eval = t + _pl.WIN_S
            return ("calibrated", self.cal)
        if t < self.next_eval:
            return None
        self.next_eval += self.stride
        keep = [r for r in self.rows if r[0] >= t - self.buffer_s]
        self.rows = keep
        s = self._session(keep, 0.0)
        c = build_cache(s, cal=self.cal)
        raw = window_raw(s, c, t, FULL, self.ymodel)
        self.last_valid = float(raw["valid_frac"])
        self._collect(
            c, t
        )  # count yawns / nods / long closures even if the state is Unknown
        if raw["valid_frac"] < self.min_valid:
            return ("state", "Unknown (face not visible)", None)
        self.last_raw, self.last_win_s = raw, _pl.WIN_S
        p = self.lr.predict_proba(
            learned_vec(raw, (self.cal.blink_rate0, self.cal.perclos0)).reshape(1, -1)
        )[0]
        if self.ps is None:
            self.ps = p
        else:
            smooth = 0.6 * p + 0.4 * self.ps
            if self.fast and int(np.argmax(p)) < int(np.argmax(self.ps)):
                self.calm += 1
            else:
                self.calm = 0
            self.ps = p if (self.fast and self.calm >= 2) else smooth
        return ("state", STATE_NAMES[int(np.argmax(self.ps))], self.ps)
