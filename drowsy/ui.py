"""On-screen dashboard drawn with OpenCV: state label, explanation, risk meter, counters, live eye-openness graph."""
from collections import deque
import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _wrap(text, n=58):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n: lines.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


class Dashboard:
    def __init__(self, seconds=10.0):
        self.hist = deque(); self.seconds = seconds

    def draw(self, frame, st, now, muted=False, forced=None, microsleep_thr=0.72):
        h, w = frame.shape[:2]; s = w / 640.0
        shown = st["shown"]
        col = (0, 0, 255) if shown == "Drowsy" else (0, 165, 255) if shown == "Fatigued" else (0, 255, 0)
        # --- top: state / calibration, explanation
        if st["calib"] is not None or (shown is None):
            label = f"calibrating {(st['calib'] or 0)*100:.0f}%  (look ahead, blink normally)"; col = (255, 255, 255)
        else:
            label = (forced + " (TEST)") if forced else str(shown)
            if st["probs"] is not None and not forced: label += f"  P(drowsy)={st['probs'][2]:.2f}"
        cv2.putText(frame, label, (int(15 * s), int(34 * s)), FONT, 0.8 * s, col, 2)
        for i, ln in enumerate(_wrap(st["why"] if not forced else "Why: test mode (keys d / f)")[:2]):
            cv2.putText(frame, ln, (int(15 * s), int((60 + 22 * i) * s)), FONT, 0.5 * s, (255, 255, 255), 1)
        # --- red border + banners
        if shown == "Drowsy": cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 10)
        if st["microsleep"]:
            cv2.putText(frame, f"MICROSLEEP! eyes closed {st['microsleep_s']:.1f}s", (int(15 * s), int(120 * s)), FONT, 0.85 * s, (0, 0, 255), 3)
        elif shown == "Drowsy":
            cv2.putText(frame, "WAKE UP!", (int(15 * s), int(120 * s)), FONT, 1.2 * s, (0, 0, 255), 3)
        if st["distraction"]:
            cv2.rectangle(frame, (0, int(h * 0.42)), (w, int(h * 0.42) + int(46 * s)), (0, 215, 255), -1)
            cv2.putText(frame, "EYES ON THE ROAD", (int(w * 0.22), int(h * 0.42) + int(33 * s)), FONT, 1.0 * s, (0, 0, 0), 3)
        # --- bottom panel
        ph = int(128 * s); ov = frame.copy(); cv2.rectangle(ov, (0, h - ph), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
        risk = st["risk"]; x0, y0, bw, bh = int(15 * s), h - ph + int(28 * s), int(210 * s), int(20 * s)
        cv2.putText(frame, f"Drowsiness risk {risk*100:.0f}%", (x0, y0 - int(8 * s)), FONT, 0.5 * s, (255, 255, 255), 1)
        cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (255, 255, 255), 1)
        cv2.rectangle(frame, (x0, y0), (x0 + int(bw * risk), y0 + bh), (0, int(255 * (1 - risk)), int(255 * risk)), -1)
        c = st["counters"]
        for i, t in enumerate([f"Blinks (approx) {c['blinks']}   Long closures {c['long_closures']}",
                               f"Yawns {c['yawns']}   Nods {c['nods']}",
                               f"Microsleeps {c['microsleeps']}   Distractions {c['distractions']}"]):
            cv2.putText(frame, t, (x0, y0 + int((44 + 19 * i) * s)), FONT, 0.5 * s, (220, 220, 220), 1)
        # --- live eye-openness graph (last 10 s)
        if st["calib"] is None and shown is not None:
            self.hist.append((now, st["eye_ratio"]))
        while self.hist and now - self.hist[0][0] > self.seconds: self.hist.popleft()
        gx0, gy0, gx1, gy1 = w - int(235 * s), h - ph + int(14 * s), w - int(12 * s), h - int(14 * s)
        cv2.rectangle(frame, (gx0, gy0), (gx1, gy1), (90, 90, 90), 1)
        ymap = lambda r: int(gy1 - (min(max(r, 0), 1.3) / 1.3) * (gy1 - gy0))
        cv2.line(frame, (gx0, ymap(microsleep_thr)), (gx1, ymap(microsleep_thr)), (0, 0, 200), 1)
        pts = [(int(gx0 + (t - (now - self.seconds)) / self.seconds * (gx1 - gx0)), ymap(r)) for t, r in self.hist]
        for a, b in zip(pts, pts[1:]): cv2.line(frame, a, b, (0, 255, 0), 2)
        cv2.putText(frame, "eye openness (red line = closed)", (gx0, gy0 - int(3 * s)), FONT, 0.38 * s, (200, 200, 200), 1)
        if muted: cv2.putText(frame, "MUTED", (w - int(100 * s), int(34 * s)), FONT, 0.7 * s, (200, 200, 200), 2)
        return frame