"""A driving session = per-frame facial signals (+ optional ground truth for simulation)."""
from dataclasses import dataclass, field
import numpy as np

STATE_NAMES = ["Alert", "Fatigued", "Drowsy"]


@dataclass
class Session:
    t: np.ndarray            # seconds, monotonic
    ear: np.ndarray          # eye aspect ratio (NaN = face lost)
    mar: np.ndarray          # mouth aspect ratio
    pitch: np.ndarray        # head pitch in degrees, positive = head down
    yaw: np.ndarray          # head yaw in degrees
    fps: float
    calib_s: float = 60.0    # first calib_s seconds are assumed alert (start of trip)
    state: np.ndarray = None # per-frame ground truth 0/1/2 (simulation / labelled data only)
    events: dict = field(default_factory=dict)   # ground-truth event intervals (simulation only)
    driver: int = 0
    profile: dict = field(default_factory=dict)

    @property
    def dt(self):
        return 1.0 / self.fps
