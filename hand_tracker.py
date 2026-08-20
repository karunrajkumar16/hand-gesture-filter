import numpy as np
import mediapipe as mp

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8


class HandState:
    """Per-hand smoothed landmark data and derived geometry."""

    def __init__(self, label):
        self.label = label  # "Left" or "Right" (as reported by MediaPipe)
        self.landmarks_px = None  # (21, 2) smoothed pixel coords
        self.present = False


class HandTracker:
    def __init__(self, max_hands=2, det_conf=0.6, track_conf=0.6,
                 smooth_min_cutoff=1.2, smooth_beta=0.4):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )

        # One smoother per tracked hand slot (left/right), persistent across frames
        from smoothing import LandmarkSmoother
        self._smoothers = {
            "Left": LandmarkSmoother(21, min_cutoff=smooth_min_cutoff, beta=smooth_beta),
            "Right": LandmarkSmoother(21, min_cutoff=smooth_min_cutoff, beta=smooth_beta),
        }

        self.hands = {"Left": HandState("Left"), "Right": HandState("Right")}

    def close(self):
        self._hands.close()

    def process(self, frame_bgr, t=None):
        """Run MediaPipe on a BGR frame. Updates self.hands in place."""
        h, w = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        frame_rgb.flags.writeable = False
        result = self._hands.process(frame_rgb)

        for hs in self.hands.values():
            hs.present = False

        if result.multi_hand_landmarks and result.multi_handedness:
            for lm_set, handedness in zip(result.multi_hand_landmarks,
                                           result.multi_handedness):
                label = handedness.classification[0].label  # "Left"/"Right"
                pts = np.array(
                    [[p.x * w, p.y * h] for p in lm_set.landmark],
                    dtype=np.float64,
                )
                smoothed = self._smoothers[label].smooth(pts, t=t)
                hs = self.hands[label]
                hs.landmarks_px = smoothed
                hs.present = True

        return result

    # ---------------------- Gesture detection ---------------------------

    def get_frame_gesture(self):
        """
        Triggers as soon as both hands are visible in frame. Builds the floating-plane quad
        from each hand's thumb-tip and index-tip positions.
        """
        left, right = self.hands.get("Left"), self.hands.get("Right")
        if not (left and right and left.present and right.present):
            return None

        l_thumb = left.landmarks_px[THUMB_TIP]
        l_index = left.landmarks_px[INDEX_TIP]
        r_thumb = right.landmarks_px[THUMB_TIP]
        r_index = right.landmarks_px[INDEX_TIP]

        pts = np.array([l_thumb, l_index, r_thumb, r_index])
        return self._order_quad(pts)

    @staticmethod
    def _order_quad(pts):
        """Order 4 points as TL, TR, BR, BL using sum/diff heuristic."""
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).ravel()
        tl = pts[np.argmin(s)]
        br = pts[np.argmax(s)]
        tr = pts[np.argmin(d)]
        bl = pts[np.argmax(d)]
        return np.array([tl, tr, br, bl], dtype=np.float64)

    def get_pinch(self, hand_label="Right", thresh_ratio=0.45):
        """
        Returns True if thumb tip and index tip of the given hand are touching (pinch gesture).
        """
        hs = self.hands.get(hand_label)
        if not hs or not hs.present:
            return False
        lm = hs.landmarks_px
        thumb_tip, index_tip = lm[THUMB_TIP], lm[INDEX_TIP]
        wrist, index_mcp = lm[WRIST], lm[INDEX_MCP]
        hand_scale = np.linalg.norm(index_mcp - wrist) + 1e-6
        dist = np.linalg.norm(thumb_tip - index_tip)
        return (dist / hand_scale) < thresh_ratio