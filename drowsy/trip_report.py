"""End-of-trip report: a timeline picture + a short text summary."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"Alert": "#7bc47f", "Fatigued": "#f5a742", "Drowsy": "#e05a4f"}


def make_report(engine, path_png, step_s=2.0):
    tl, ev, c = engine.timeline, engine.events_log, engine.counters
    if not tl: return None
    t = np.array([r[0] for r in tl]); st = [r[1] for r in tl]; pd = np.array([r[4] for r in tl])
    total = t[-1] - t[0] + step_s
    share = {k: 100 * sum(step_s for s in st if s == k) / total for k in COL}
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), gridspec_kw=dict(height_ratios=[3, 1.6]))
    for i, s in enumerate(st): ax[0].axvspan(t[i] / 60, (t[i] + step_s) / 60, color=COL.get(s, "#cccccc"), alpha=.45, lw=0)
    ax[0].plot(t / 60, pd, color="#222", lw=1.2, label="P(drowsy)")
    mk = {"microsleep": ("v", "#b00020", "microsleep alarm"), "distraction": ("s", "#1f5fbf", "distraction"), "break": ("*", "#6a1b9a", "break reminder")}
    for k, (m, col, lab) in mk.items():
        xs = [e[0] / 60 for e in ev if e[1] == k]
        if xs: ax[0].scatter(xs, [1.03] * len(xs), marker=m, c=col, s=70, label=lab, clip_on=False, zorder=5)
    for k, col, lab in [("yawns", "#e67e22", "yawn"), ("nods", "#8e44ad", "nod"), ("long", "#555", "long eye closure")]:
        xs = [e[0] / 60 for e in engine.mon.events[k]]
        if xs: ax[0].scatter(xs, [-.04] * len(xs), marker="|", c=col, s=120, label=lab, clip_on=False)
    ax[0].set_ylim(-.08, 1.1); ax[0].set_xlabel("minutes since monitoring started"); ax[0].set_ylabel("probability drowsy")
    ax[0].set_title("Trip timeline  (green = alert, orange = fatigued, red = drowsy)"); ax[0].legend(ncol=7, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax[1].axis("off")
    longest = max([d for _, d in engine.mon.events["long"]] + [engine.micro.max_closure])
    txt = (f"Monitored for {total/60:.1f} min   |   Alert {share['Alert']:.0f}%   Fatigued {share['Fatigued']:.0f}%   Drowsy {share['Drowsy']:.0f}%\n"
           f"Blinks {c['blinks']}   |   Yawns {c['yawns']}   |   Head nods {c['nods']}   |   Long eye closures {c['long_closures']}   |   "
           f"Longest eye closure {longest:.1f} s\n"
           f"Microsleep alarms {c['microsleeps']}   |   Distraction alerts {c['distractions']}   |   Break reminders {sum(1 for e in ev if e[1]=='break')}"
           "\n"
           "Research prototype - trained on simulated drivers, not a safety system.")
    ax[1].text(0.01, 0.9, txt, va="top", fontsize=11, linespacing=1.8)
    plt.tight_layout(); plt.savefig(path_png, dpi=130); plt.close(fig)
    return path_png


def save_trip(engine, prefix):
    """Writes <prefix>.png (timeline + summary), <prefix>_timeline.csv and <prefix>_events.csv. Returns the png path or None."""
    png = make_report(engine, prefix + ".png")
    if png is None: return None
    with open(prefix + "_timeline.csv", "w") as f:
        f.write("seconds,state,p_alert,p_fatigued,p_drowsy\n")
        for r in engine.timeline: f.write(f"{r[0]:.0f},{r[1]},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f}\n")
    with open(prefix + "_events.csv", "w") as f:
        f.write("seconds,event\n")
        names = {"yawns": "yawn", "nods": "nod", "long": "long_eye_closure"}
        rows = list(engine.events_log) + [(a, names[k]) for k in names for a, _ in engine.mon.events[k]]
        for t, k in sorted(rows): f.write(f"{t:.1f},{k}\n")
    return png