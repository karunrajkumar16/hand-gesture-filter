import argparse
import time
import subprocess
import sys


def _ensure_packages():
    required_core = ["opencv-python", "mediapipe", "numpy", "Pillow"]

    import importlib

    def _missing(pkgs):
        name_map = {
            "opencv-python": "cv2",
            "Pillow": "PIL",
        }
        missing = []
        for pkg in pkgs:
            mod_name = name_map.get(pkg, pkg)
            try:
                importlib.import_module(mod_name)
            except ImportError:
                missing.append(pkg)
        return missing

    missing_core = _missing(required_core)
    if missing_core:
        print(f"[setup] Installing required packages: {missing_core} ...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing_core],
            check=True,
        )


_ensure_packages()

import cv2
import numpy as np

from hand_tracker import HandTracker
from perspective import FloatingPlane, QuadSmoother, quad_to_capture_rect
from inference import LocalStyleEngine
from styles import get_style, style_count
import ui_overlay


def parse_args():
    p = argparse.ArgumentParser(description="GestureFrame AI - Real-time AI Hand Gesture Style Transfer")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--live_size", type=int, default=320,
                    help="square resolution of the region re-stylized every frame for live AR effect")
    p.add_argument("--cycle_cooldown", type=float, default=0.35,
                    help="minimum seconds between quick-pinch style cycles")
    p.add_argument("--mirror", action="store_true", default=True,
                    help="mirror the webcam feed (selfie view)")
    return p.parse_args()


class FPSMeter:
    def __init__(self, smoothing=0.9):
        self._t_prev = time.time()
        self._fps = 0.0
        self._smoothing = smoothing

    def tick(self):
        t = time.time()
        dt = max(t - self._t_prev, 1e-6)
        inst_fps = 1.0 / dt
        self._fps = self._smoothing * self._fps + (1 - self._smoothing) * inst_fps
        self._t_prev = t
        return self._fps


class AppState:
    """Tracks state of the floating plane and current style preset."""

    IDLE = "idle"
    LIVE = "live"

    def __init__(self):
        self.mode = self.IDLE
        self.style_idx = 0
        self.pinch_active = False
        self.last_style_cycle_time = 0.0


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check --camera index.")

    tracker = HandTracker(max_hands=2)
    plane = FloatingPlane()
    quad_smoother = QuadSmoother(min_cutoff=1.0, beta=0.35)

    state = AppState()
    fps_meter = FPSMeter()

    window_name = "GestureFrame AI - Real-Time Style Transfer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            now = time.time()
            tracker.process(frame, t=now)
            quad = tracker.get_frame_gesture()

            status_text = "Show both hands as an L-frame to begin"

            if quad is not None:
                smoothed_quad = quad_smoother.smooth(quad, t=now)

                if state.mode == AppState.IDLE:
                    state.mode = AppState.LIVE

                # ---------------- Pinch gesture style cycle ----------------
                pinched_now = tracker.get_pinch("Right")

                if pinched_now and not state.pinch_active:
                    state.pinch_active = True
                    can_cycle = (now - state.last_style_cycle_time) > args.cycle_cooldown
                    if can_cycle:
                        state.style_idx = (state.style_idx + 1) % style_count()
                        state.last_style_cycle_time = now

                elif not pinched_now and state.pinch_active:
                    state.pinch_active = False

                # ---------------- Render plane content ------------------------
                if state.mode == AppState.LIVE:
                    live_crop = quad_to_capture_rect(
                        frame, smoothed_quad, out_size=(args.live_size, args.live_size)
                    )
                    style = get_style(state.style_idx)
                    stylized = LocalStyleEngine.apply_style(live_crop, style)
                    plane.set_image(stylized)
                    plane.render(frame, smoothed_quad)
                    status_text = "Pinch (right hand) or [ ] keys = next style filter"

            else:
                state.mode = AppState.IDLE
                state.pinch_active = False

            fps = fps_meter.tick()
            style_name = get_style(state.style_idx)["name"]
            ui_overlay.draw_hud(frame, state.style_idx, style_name, status_text, fps)
            ui_overlay.draw_instructions(frame)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord(']'):
                state.style_idx = (state.style_idx + 1) % style_count()
            elif key == ord('['):
                state.style_idx = (state.style_idx - 1) % style_count()
            elif key == ord('r'):
                state.mode = AppState.LIVE if quad is not None else AppState.IDLE

    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()