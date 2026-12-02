"""Driver monitor - live webcam demo (Windows).

Setup once:  pip install opencv-python mediapipe==0.10.14 joblib scikit-learn scipy numpy matplotlib pygame edge-tts
             python train_deploy.py --fast
             python gen_hindi_audio.py        (only if you use LANG = "hi" or "both")
Run:         python live_demo.py

Keys:  q quit (then a trip report opens) | m mute | r recalibrate (e.g. after lighting changed; starts a fresh trip)
       d TEST drowsy alarm | f TEST fatigue cue | e TEST "eyes on the road" cue | b TEST break reminder
UNVALIDATED research demo - the models were trained on simulated drivers, not real ones. Not a safety system.
"""

import os, time, datetime, joblib, cv2
import drowsy.pipeline as pl

# ======================= SETTINGS =======================
FAST = True  # True: 15 s window + 30 s calibration (needs models_fast.joblib). False: 30 s / 60 s (models.joblib)
LANG = "en"  # "en" English | "hi" Hindi | "both" English then Hindi   (Hindi needs audio/*.mp3 from gen_hindi_audio.py, or a Windows Hindi voice)
BREAK_AFTER_S = 120  # demo value: remind after 2 min of Fatigued/Drowsy. Use 300+ for realistic use.
SHOW_DEBUG = True  # small lines on screen: camera fps, face visibility, mouth-openness (MAR) and yawn candidates
YAWN_ABOVE = 0.25  # backup yawn detector: mouth must be this far above YOUR closed-mouth MAR ... (tune using the MAR on screen)
YAWN_MIN_S = 1.5  # ... for at least this many seconds
# ========================================================
if FAST:
    pl.WIN_S = 15.0
CALIB_S = 30.0 if FAST else 60.0
MODELS = "models_fast.joblib" if FAST else "models.joblib"

from drowsy.frontend import FaceSignals
from drowsy.extras import DemoEngine
from drowsy.alerts import AudioManager
from drowsy.ui import Dashboard
from drowsy.trip_report import save_trip
from drowsy.lowlight import LowLightEnhancer, FaceHold

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
sig = FaceSignals()


def new_engine():
    return DemoEngine(
        joblib.load(MODELS),
        fps=30,
        calib_s=CALIB_S,
        break_after_s=BREAK_AFTER_S,
        yawn_above=YAWN_ABOVE,
        yawn_s=YAWN_MIN_S,
    )


engine = new_engine()
audio, ui = AudioManager(LANG), Dashboard()
enh, hold = LowLightEnhancer(), FaceHold()
muted, forced, t_start = False, None, time.time()
t_prev, fps_s = time.time(), 30.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    tn = time.time()
    now = tn - t_start
    if tn > t_prev:
        fps_s = 0.9 * fps_s + 0.1 / (tn - t_prev)
    t_prev = tn

    proc, dark = enh(
        frame
    )  # brightened copy when the room is dark, otherwise the same frame
    ear, mar, pitch, yaw = hold(
        now, *sig(proc)
    )  # hold: bridges short face-lost gaps (head pose only)
    st = engine.step(now, ear, mar, pitch, yaw, forced=forced)

    audio.muted = muted
    if st["alarm"]:
        audio.alarm.set()
    else:
        audio.alarm.clear()  # alarm stops the moment the danger is gone
    for o in st["oneshots"]:
        if o in ("fatigue", "distraction", "break"):
            audio.play(o)

    img = ui.draw(proc if dark else frame, st, now, muted, forced)
    if dark:
        cv2.putText(
            img,
            "LOW LIGHT - enhanced",
            (15, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 215, 255),
            2,
        )
    if SHOW_DEBUG:
        m = engine.mon
        cv2.putText(
            img,
            f"fps {fps_s:.0f}   face visible in window {m.last_valid*100:.0f}%",
            (15, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            img,
            f"MAR {mar:.2f} (closed {m.cal_mar_base:.2f}, yawn if > {m.cal_mar_base + YAWN_ABOVE:.2f})  "
            f"candidates {m.last_cands} accepted {m.last_yawn_ok}",
            (15, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )
    cv2.imshow("driver monitor | q quit  m mute  d/f/e/b tests  r recalibrate", img)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("m"):
        muted = not muted
    if k == ord("d"):
        forced = None if forced == "Drowsy" else "Drowsy"
    if k == ord("f"):
        forced = None if forced == "Fatigued" else "Fatigued"
    if k == ord("e"):
        audio.play("distraction")
    if k == ord("b"):
        audio.play("break")
    if k == ord("r"):  # recalibrate after lighting changed (starts a fresh trip)
        audio.alarm.clear()
        engine = new_engine()
        ui.hist.clear()
        hold = FaceHold()
        t_start = time.time()
        forced = None

audio.alarm.clear()
cap.release()
cv2.destroyAllWindows()
prefix = "trip_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
png = save_trip(engine, prefix)
if png:
    print("Trip report saved:", png, "(+ _timeline.csv, _events.csv)")
    try:
        os.startfile(png)
    except Exception:
        pass
else:
    print(
        "No trip report: quit before the first state was produced (need calibration + one window)."
    )
