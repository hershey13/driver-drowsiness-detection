"""Low-light handling: auto gamma + CLAHE when the frame is dark (pass-through when lighting is fine),
and FaceHold, which bridges short face-tracking dropouts."""

import cv2, numpy as np


class LowLightEnhancer:
    def __init__(self, dark_thr=75.0, target=110.0, alpha=0.05):
        self.dark_thr, self.target, self.alpha = dark_thr, target, alpha
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.mean = None
        self.dark = False

    def __call__(self, frame):
        """-> (frame_for_detection, is_dark)"""
        m = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        self.mean = (
            m if self.mean is None else self.alpha * m + (1 - self.alpha) * self.mean
        )
        # hysteresis so it doesn't flicker around the threshold
        if self.mean < self.dark_thr:
            self.dark = True
        elif self.mean > self.dark_thr + 10:
            self.dark = False
        if not self.dark:
            return frame, False
        mm = min(max(self.mean, 5.0), self.target - 1)
        g = np.log(mm / 255.0) / np.log(
            self.target / 255.0
        )  # gamma that lifts mean -> target
        g = float(np.clip(g, 1.0, 3.0))
        lut = np.array([255 * (i / 255.0) ** (1.0 / g) for i in range(256)], np.uint8)
        out = cv2.LUT(frame, lut)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), True


class FaceHold:
    """When the tracker loses the face (common in the dark, or when the chin drops), repeat the last head pose
    (pitch, yaw) for up to hold_s seconds so a head-down nod is not erased from the signal.
    Eye and mouth values stay NaN (unknown) - they are never invented."""

    def __init__(self, hold_s=2.0):
        self.hold_s, self.last, self.t_last = hold_s, None, None

    def __call__(self, t, ear, mar, pitch, yaw):
        if np.isfinite(pitch) and np.isfinite(yaw):
            self.last, self.t_last = (pitch, yaw), t
            return ear, mar, pitch, yaw
        if self.last is not None and t - self.t_last <= self.hold_s:
            return ear, mar, self.last[0], self.last[1]
        return ear, mar, pitch, yaw
