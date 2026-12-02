"""Demo-level add-ons, all pure logic (no camera, no sound) so they can be tested headless:
instant microsleep guard, distraction guard, backup yawn guard, break reminder, plain-language explanation, trip statistics.
"""

import numpy as np
from .monitor import OnlineMonitor
from .session import STATE_NAMES


class MicrosleepGuard:
    """Eyes closed (< 72 % of the driver's own open-eye EAR) continuously for >= trigger_s -> alarm NOW,
    without waiting for the 15-30 s window. Stops the moment the eyes re-open."""

    def __init__(
        self, trigger_s=1.5, enter=0.72, exit_=0.82, alpha=0.35, max_gap_s=1.0
    ):
        self.trigger_s, self.enter, self.exit_, self.alpha, self.max_gap = (
            trigger_s,
            enter,
            exit_,
            alpha,
            max_gap_s,
        )
        self.ear_open = None
        self.s = None
        self.closed_since = None
        self.nan_since = None
        self.active = False
        self.max_closure = 0.0
        self.count = 0
        self.ratio = 1.0

    def set_baseline(self, ear_open):
        self.ear_open = float(ear_open)

    def update(self, t, ear):
        """-> (active, just_started, closed_seconds)"""
        if self.ear_open is None:
            return False, False, 0.0
        if not np.isfinite(ear):
            if self.nan_since is None:
                self.nan_since = t
            if (
                t - self.nan_since > self.max_gap
            ):  # face lost for too long: stop guessing
                self.closed_since, self.active, self.s = None, False, None
            dur = (t - self.closed_since) if self.closed_since is not None else 0.0
            return self.active, False, dur
        self.nan_since = None
        self.s = ear if self.s is None else self.alpha * ear + (1 - self.alpha) * self.s
        self.ratio = self.s / self.ear_open
        if self.closed_since is None:
            if self.ratio < self.enter:
                self.closed_since = t
        elif self.ratio > self.exit_:
            self.closed_since = None
        dur = (t - self.closed_since) if self.closed_since is not None else 0.0
        self.max_closure = max(self.max_closure, dur)
        just = False
        if dur >= self.trigger_s and not self.active:
            self.active, just = True, True
            self.count += 1
        if self.closed_since is None:
            self.active = False
        return self.active, just, dur


class DistractionGuard:
    """Head turned sideways more than yaw_deg from the driver's own straight-ahead for >= trigger_s -> 'eyes on the road'.
    Face lost while turned counts as still turned. Repeats every repeat_s while the driver keeps looking away.
    """

    def __init__(self, yaw_deg=30.0, trigger_s=2.0, alpha=0.4, repeat_s=6.0):
        self.yaw_deg, self.trigger_s, self.alpha, self.repeat_s = (
            yaw_deg,
            trigger_s,
            alpha,
            repeat_s,
        )
        self.base = 0.0
        self.s = None
        self.since = None
        self.active = False
        self.last_fire = -1e9
        self.count = 0

    def set_base(self, b):
        self.base = float(b)

    def update(self, t, yaw):
        """-> (active, fire)"""
        if np.isfinite(yaw):
            self.s = (
                yaw if self.s is None else self.alpha * yaw + (1 - self.alpha) * self.s
            )
            turned = abs(self.s - self.base) > self.yaw_deg
            if turned and self.since is None:
                self.since = t
            if not turned:
                self.since, self.active = None, False
        fire = False
        if self.since is not None and t - self.since >= self.trigger_s:
            if not self.active:
                self.count += 1
            self.active = True
            if t - self.last_fire >= self.repeat_s:
                fire, self.last_fire = True, t
        return self.active, fire


class YawnGuard:
    """Backup yawn detector for conditions the trained yawn model has not seen (dark room, glasses, real faces).
    Counts one yawn when the mouth stays open wider than (the driver's own closed-mouth MAR + `above`) for >= min_s seconds.
    Talking opens and closes the mouth far too quickly to qualify. Tune `above` with the MAR value shown on screen.
    """

    def __init__(self, above=0.25, min_s=1.5, alpha=0.5, max_gap_s=0.7):
        self.above, self.min_s, self.alpha, self.max_gap = (
            above,
            min_s,
            alpha,
            max_gap_s,
        )
        self.base = None
        self.s = None
        self.since = None
        self.counted = False
        self.nan_since = None

    def set_base(self, b):
        self.base = float(b)

    def update(self, t, mar):
        """-> (active, just_counted, start_time)"""
        if self.base is None:
            return False, False, 0.0
        if not np.isfinite(mar):
            if self.nan_since is None:
                self.nan_since = t
            if t - self.nan_since > self.max_gap:
                self.since, self.counted, self.s = None, False, None
            return self.counted, False, (self.since if self.since is not None else 0.0)
        self.nan_since = None
        self.s = mar if self.s is None else self.alpha * mar + (1 - self.alpha) * self.s
        # hysteresis: opens above base+above, stays "open" until it drops below base+0.6*above
        opened = self.s > (
            self.base + self.above
            if self.since is None
            else self.base + 0.6 * self.above
        )
        if not opened:
            self.since, self.counted = None, False
            return False, False, 0.0
        if self.since is None:
            self.since = t
        if not self.counted and t - self.since >= self.min_s:
            self.counted = True
            return True, True, self.since
        return self.counted, False, self.since


class BreakReminder:
    """Accumulates time spent Fatigued/Drowsy; reminds after `after_s` (demo 120 s; use 300+ s for real use).
    The counter resets after `reset_s` of being Alert, and the reminder repeats at most every `cooldown_s`.
    """

    def __init__(self, after_s=120.0, reset_s=60.0, cooldown_s=600.0):
        self.after_s, self.reset_s, self.cooldown_s = after_s, reset_s, cooldown_s
        self.acc = 0.0
        self.alert_for = 0.0
        self.last_t = None
        self.last_fire = -1e9

    def update(self, t, state):
        dt = 0.0 if self.last_t is None else min(t - self.last_t, 1.0)
        self.last_t = t
        if state in ("Fatigued", "Drowsy"):
            self.acc += dt
            self.alert_for = 0.0
        elif state == "Alert":
            self.alert_for += dt
            if self.alert_for >= self.reset_s:
                self.acc = 0.0
        if self.acc >= self.after_s and t - self.last_fire >= self.cooldown_s:
            self.last_fire = t
            self.acc = 0.0
            return True
        return False


def explain(raw, cal, win_s):
    """One plain-language line: why is the system saying this?"""
    if raw is None:
        return ""
    dur = raw["valid_frac"] * win_s
    n_y, n_l, n_n = (
        round(raw["yf"] * dur / 60),
        round(raw["long_rate"] * dur / 60),
        round(raw["nf"] * dur / 60),
    )
    parts = []
    if n_y:
        parts.append(f"{n_y} yawn{'s' if n_y > 1 else ''}")
    if n_l:
        parts.append(f"{n_l} long eye closure{'s' if n_l > 1 else ''}")
    if n_n:
        parts.append(f"{n_n} head nod{'s' if n_n > 1 else ''}")
    if raw["perclos"] - cal.perclos0 >= 0.05:
        parts.append(
            f"eyes closed {raw['perclos']*100:.0f}% of the time (your normal {cal.perclos0*100:.0f}%)"
        )
    ratio = raw["bf"] / max(cal.blink_rate0, 1.0)
    if ratio >= 1.4:
        parts.append(f"blinking {ratio:.1f}x more than normal")
    elif ratio <= 0.6:
        parts.append("blinking much less than normal")
    if raw["droop"] <= 0.93:
        parts.append("eyelids drooping")
    if raw["headdown"] >= 0.10:
        parts.append(f"head down {raw['headdown']*100:.0f}% of the time")
    return (
        ("Why: " + ", ".join(parts))
        if parts
        else "Why: nothing unusual in the last %d s" % round(win_s)
    )


class DemoEngine:
    """Everything the live demo decides, with no camera and no sound. step() once per frame."""

    def __init__(
        self,
        models,
        fps=30.0,
        calib_s=30.0,
        break_after_s=120.0,
        fatigue_repeat_s=15.0,
        yawn_above=0.25,
        yawn_s=1.5,
    ):
        self.mon = OnlineMonitor(models, fps=fps, calib_s=calib_s)
        self.micro, self.distr, self.brk = (
            MicrosleepGuard(),
            DistractionGuard(),
            BreakReminder(after_s=break_after_s),
        )
        self.yawn = YawnGuard(above=yawn_above, min_s=yawn_s)
        self.state, self.probs, self.why, self.prev_shown = None, None, "", None
        self.fatigue_repeat_s = fatigue_repeat_s
        self.last_fatigue = -1e9
        self.timeline, self.events_log, self.calibrated, self.t_cal_end = (
            [],
            [],
            False,
            None,
        )

    @property
    def counters(self):
        e = self.mon.events
        return dict(
            blinks=len(e["blinks"]),
            long_closures=len(e["long"]),
            yawns=len(e["yawns"]),
            nods=len(e["nods"]),
            microsleeps=self.micro.count,
            distractions=self.distr.count,
        )

    def step(self, t, ear, mar, pitch, yaw, forced=None):
        one, calib_frac = [], None
        r = self.mon.update(t, ear, mar, pitch, yaw)
        if r:
            if r[0] == "calibrating":
                calib_frac = r[1]
            elif r[0] == "calibrated":
                self.calibrated, self.t_cal_end = True, t
                self.micro.set_baseline(self.mon.cal.ear_open)
                self.distr.set_base(self.mon.cal_yaw_base)
                self.yawn.set_base(self.mon.cal_mar_base)
            elif r[0] == "state":
                self.state, self.probs = r[1], r[2]
                self.why = (
                    explain(self.mon.last_raw, self.mon.cal, self.mon.last_win_s)
                    if r[2] is not None
                    else ""
                )
                if r[2] is not None:
                    self.timeline.append((t, r[1], *map(float, r[2])))
        micro_on, micro_just, micro_s = self.micro.update(t, ear)
        dist_on, dist_fire = self.distr.update(t, yaw)
        yawn_on, yawn_just, yawn_t0 = self.yawn.update(t, mar)
        if yawn_just:
            self.mon._add(
                "yawns", yawn_t0, t - yawn_t0
            )  # backup yawn count (deduplicated against the model's)
        if micro_just:
            self.events_log.append((t, "microsleep"))
            one.append("microsleep")
        if dist_fire:
            self.events_log.append((t, "distraction"))
            one.append("distraction")
        shown = forced or self.state
        if shown == "Fatigued" and (
            self.prev_shown != "Fatigued"
            or t - self.last_fatigue > self.fatigue_repeat_s
        ):
            self.last_fatigue = t
            one.append("fatigue")
        self.prev_shown = shown
        if self.brk.update(t, shown):
            self.events_log.append((t, "break"))
            one.append("break")
        p = self.probs
        risk = float(min(1.0, 0.5 * p[1] + p[2])) if p is not None else 0.0
        if forced == "Drowsy":
            risk = 1.0
        elif forced == "Fatigued":
            risk = max(risk, 0.5)
        return dict(
            calib=calib_frac,
            state=self.state,
            shown=shown,
            probs=p,
            why=self.why,
            risk=risk,
            alarm=(shown == "Drowsy") or micro_on,
            microsleep=micro_on,
            microsleep_s=micro_s,
            distraction=dist_on,
            oneshots=one,
            eye_ratio=self.micro.ratio,
            counters=self.counters,
            test=forced is not None,
        )
