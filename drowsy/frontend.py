"""
Camera front-end: MediaPipe Face Mesh -> per-frame (EAR, MAR, head pitch, head yaw).
NOT exercised in the sandbox (no camera / video available) — see README "what is and isn't validated".

MAR here is the *inner-lip* ratio (mean of 3 vertical gaps / mouth width), a different landmark set from the 68-point
outer-lip MAR the paper uses, so the paper's fixed 0.75 threshold would not transfer — which is exactly why
the engine works with per-driver baselines instead.
"""
import numpy as np

R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_V = [(81, 178), (13, 14), (311, 402)]
MOUTH_H = (78, 308)
POSE_IDX = [1, 152, 263, 33, 291, 61]            # nose tip, chin, eye corners, mouth corners
POSE_3D = np.array([[0, 0, 0], [0, -63.6, -12.5], [-43.3, 32.7, -26], [43.3, 32.7, -26],
                    [-28.9, -28.9, -24.1], [28.9, -28.9, -24.1]], dtype=np.float64)


def _d(a, b): return float(np.linalg.norm(a - b))


def ear_from(pts):  # pts: (6,2) in order p1..p6
    return (_d(pts[1], pts[5]) + _d(pts[2], pts[4])) / (2.0 * _d(pts[0], pts[3]) + 1e-9)


def landmarks_to_signals(lm, w, h):
    """lm: iterable of 468+ (x,y,z) normalised landmarks. Returns ear, mar, pitch_deg, yaw_deg."""
    import cv2
    P = np.array([[p.x * w, p.y * h] for p in lm])
    ear = 0.5 * (ear_from(P[R_EYE]) + ear_from(P[L_EYE]))
    mar = np.mean([_d(P[a], P[b]) for a, b in MOUTH_V]) / (_d(P[MOUTH_H[0]], P[MOUTH_H[1]]) + 1e-9)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(POSE_3D, P[POSE_IDX].astype(np.float64), cam, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return ear, mar, np.nan, np.nan
    R, _ = cv2.Rodrigues(rvec)
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2])); yaw = np.degrees(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])))
    pitch = (pitch + 180) % 360 - 180            # wrap; sign convention: positive = head down (verify on your camera!)
    return ear, mar, pitch, yaw


class FaceSignals:
    def __init__(self):
        import mediapipe as mp
        self.mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                                    min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def __call__(self, bgr):
        import cv2
        h, w = bgr.shape[:2]
        r = self.mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not r.multi_face_landmarks: return (np.nan,) * 4      # face lost -> NaN (handled, not hallucinated)
        return landmarks_to_signals(r.multi_face_landmarks[0].landmark, w, h)
