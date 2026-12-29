"""
Hand Gesture Steering Wheel
============================
Turns your webcam + two hands into a virtual steering wheel for racing games.

HOW IT WORKS
------------
- Hold both hands up in front of the webcam like you're gripping an
  invisible steering wheel.
- Tilt your hands (one up, one down) to steer left/right.
- Pinch your RIGHT hand (thumb + index touching) to accelerate.
- Pinch your LEFT hand (thumb + index touching) to brake / reverse.
- Press 'c' any time to re-calibrate "center" to your current hand position.
- Press SPACE to pause/resume sending key presses (handy for adjusting
  your seating position without your car spinning out).
- Press 'q' or ESC to quit safely (releases all keys first).

WHY THIS DESIGN
----------------
Depth (z-axis) from a single webcam is unreliable, so this avoids
"push hands toward camera = accelerate" style gestures. Instead it uses:
  1) The 2D angle between your two hands -> steering (very stable, and it's
     exactly how you'd tilt a real wheel).
  2) A pinch gesture (distance between thumb tip and index tip, normalized
     by hand size so it works at any distance from the camera) -> throttle
     and brake. Pinch is a big, unambiguous, low-jitter signal.

REQUIREMENTS
------------
pip install -r requirements.txt

Then just run:  python hand_steering.py

Tune the CONFIG block below to match your game's key bindings and your
own comfortable steering range.
"""

import argparse
import math
import os
import time
import urllib.request

import cv2
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# 21-landmark hand skeleton connections, for our own lightweight drawing
# (avoids depending on mediapipe's internal/legacy drawing_utils, whose
# location has moved between versions).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]


def ensure_model_downloaded(path=MODEL_PATH, url=MODEL_URL):
    """Download the hand landmark model bundle on first run."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    print(f"Downloading hand landmark model to {path} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:
        raise RuntimeError(
            "Failed to download the MediaPipe hand landmark model. "
            f"Check your internet connection, or manually download it from:\n{url}\n"
            f"and save it as: {path}\nOriginal error: {exc}"
        )
    print("Model downloaded.")
    return path


def draw_hand_skeleton(frame, landmarks_px):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, landmarks_px[a], landmarks_px[b], (0, 255, 180), 2)
    for x, y in landmarks_px:
        cv2.circle(frame, (x, y), 3, (0, 120, 255), -1)

# ---------------------------------------------------------------------------
# CONFIG - tweak these to taste / to match your game
# ---------------------------------------------------------------------------
CONFIG = {
    "camera_index": 0,
    "frame_width": 960,
    "frame_height": 540,

    # Key scheme: "arrows" or "wasd"
    "key_scheme": "arrows",

    # MediaPipe's handedness label assumes the RAW (non-mirrored) camera
    # feed. Since we mirror the display for a natural "look in a mirror"
    # feel, the Left/Right labels come out swapped for most webcams —
    # this default corrects that. If it's ever backwards for your camera,
    # press 'x' while the app is running to flip it live (no restart
    # needed), or just change this value.
    "swap_hands": True,

    # Steering sensitivity. Angle is in degrees, measured from horizontal,
    # between your left hand and right hand.
    "steer_enter_deg": 12.0,   # angle needed to START a turn
    "steer_exit_deg": 6.0,     # angle needed to STOP a turn (hysteresis, must be < enter)
    "max_useful_deg": 45.0,    # angles beyond this don't add anything (just for the HUD gauge)

    # Smoothing: higher = smoother but laggier. 0 < alpha <= 1.
    "smoothing_alpha": 0.35,

    # Pinch thresholds (normalized by hand size, roughly 0.0 - 1.0 scale).
    # Lower value = fingers must be closer together to count as a pinch.
    "pinch_enter": 0.35,
    "pinch_exit": 0.45,

    # MediaPipe confidence thresholds. These are NOT an "accuracy dial" —
    # they're the minimum confidence the model needs before it will even
    # report a hand. Setting this to 1.0 does not make tracking better;
    # it means the model must be *perfectly* certain, which real-world
    # webcam frames essentially never are, so hands would stop being
    # detected most of the time. These defaults (0.9 / 0.85) are already
    # near the practical ceiling for stable, low-false-positive tracking.
    # Press ']' / '[' while running to nudge these up/down live and see
    # the effect on detection immediately, without editing this file.
    "min_detection_confidence": 0.9,
    "min_tracking_confidence": 0.85,
    "confidence_step": 0.02,
    "max_confidence_ceiling": 0.98,  # hard cap; 1.0 would make tracking unusable
    "min_confidence_floor": 0.3,

    "show_hud": True,
    "mirror_display": True,  # flip the camera image like a real mirror
}

KEY_SCHEMES = {
    "arrows": {"left": "left", "right": "right", "gas": "up", "brake": "down"},
    "wasd": {"left": "a", "right": "d", "gas": "w", "brake": "s"},
}

# ---------------------------------------------------------------------------
# Key manager - press/release safely, never double-press, always cleans up
# ---------------------------------------------------------------------------
class KeyManager:
    def __init__(self, controller=None):
        self.controller = controller
        self.held = set()

    def hold(self, key):
        if key not in self.held:
            if self.controller is not None:
                self.controller.press(key)
            self.held.add(key)

    def release(self, key):
        if key in self.held:
            if self.controller is not None:
                self.controller.release(key)
            self.held.discard(key)

    def release_all(self):
        for key in list(self.held):
            self.release(key)


# ---------------------------------------------------------------------------
# Small helper: exponential moving average smoother
# ---------------------------------------------------------------------------
class EMA:
    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None

    def update(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * self.value + (1 - self.alpha) * new_value
        return self.value


def hand_center(landmarks, frame_w, frame_h):
    """Average of wrist + middle-finger MCP for a stable hand center point."""
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    x = (wrist.x + middle_mcp.x) / 2.0 * frame_w
    y = (wrist.y + middle_mcp.y) / 2.0 * frame_h
    return x, y


def hand_size(landmarks, frame_w, frame_h):
    """Rough scale reference (wrist to middle-finger MCP distance) so pinch
    detection works whether your hand is close to or far from the camera."""
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    dx = (wrist.x - middle_mcp.x) * frame_w
    dy = (wrist.y - middle_mcp.y) * frame_h
    return max(math.hypot(dx, dy), 1e-6)


def pinch_ratio(landmarks, frame_w, frame_h):
    """Distance between thumb tip and index tip, normalized by hand size.
    Smaller value = fingers closer together (pinching)."""
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    dx = (thumb_tip.x - index_tip.x) * frame_w
    dy = (thumb_tip.y - index_tip.y) * frame_h
    dist = math.hypot(dx, dy)
    return dist / hand_size(landmarks, frame_w, frame_h)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
class HandSteeringApp:
    def __init__(self, config):
        self.cfg = config
        self.preview = self.cfg.get("preview", False)
        scheme = KEY_SCHEMES[self.cfg["key_scheme"]]
        self.keys = KeyManager()
        if not self.preview:
            from pynput.keyboard import Controller, Key
            if self.cfg["key_scheme"] == "arrows":
                scheme = {action: getattr(Key, name) for action, name in scheme.items()}
            self.keys = KeyManager(Controller())
        self.key_left = scheme["left"]
        self.key_right = scheme["right"]
        self.key_gas = scheme["gas"]
        self.key_brake = scheme["brake"]

        self.model_path = ensure_model_downloaded()
        self.det_conf = self.cfg["min_detection_confidence"]
        self.track_conf = self.cfg["min_tracking_confidence"]
        self.swap_hands = self.cfg["swap_hands"]
        self.landmarker = None
        self._video_start_time = time.time()
        self._last_timestamp_ms = -1
        self._rebuild_landmarker()

        self.angle_smoother = EMA(self.cfg["smoothing_alpha"])
        self.calibration_offset = 0.0

        self.steering_state = "CENTER"  # CENTER, LEFT, RIGHT
        self.gas_on = False
        self.brake_on = False
        self.paused = False

        self._last_time = time.time()
        self._fps = 0.0

    def _rebuild_landmarker(self):
        """(Re)create the HandLandmarker with the current confidence
        settings. Called at startup and whenever the live '[' / ']'
        hotkeys change the confidence thresholds."""
        import mediapipe as mp
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        if self.landmarker is not None:
            self.landmarker.close()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=self.det_conf,
            min_hand_presence_confidence=self.det_conf,
            min_tracking_confidence=self.track_conf,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        # Recreating the task resets its internal timestamp expectations.
        self._last_timestamp_ms = -1
        self._video_start_time = time.time()

    def adjust_confidence(self, delta):
        step = self.cfg["confidence_step"]
        lo = self.cfg["min_confidence_floor"]
        hi = self.cfg["max_confidence_ceiling"]
        self.det_conf = round(max(lo, min(hi, self.det_conf + delta * step)), 3)
        self.track_conf = round(max(lo, min(hi, self.track_conf + delta * step)), 3)
        self._rebuild_landmarker()

    # -- gesture -> game logic -------------------------------------------------
    def update_steering(self, raw_angle_deg):
        angle = raw_angle_deg - self.calibration_offset
        smoothed = self.angle_smoother.update(angle)

        enter = self.cfg["steer_enter_deg"]
        exit_ = self.cfg["steer_exit_deg"]

        # Hysteresis so the car doesn't flicker between left/right/center.
        if self.steering_state == "CENTER":
            if smoothed >= enter:
                self.steering_state = "RIGHT"
            elif smoothed <= -enter:
                self.steering_state = "LEFT"
        elif self.steering_state == "RIGHT":
            if smoothed < exit_:
                self.steering_state = "CENTER"
        elif self.steering_state == "LEFT":
            if smoothed > -exit_:
                self.steering_state = "CENTER"

        if not self.paused:
            if self.steering_state == "LEFT":
                self.keys.hold(self.key_left)
                self.keys.release(self.key_right)
            elif self.steering_state == "RIGHT":
                self.keys.hold(self.key_right)
                self.keys.release(self.key_left)
            else:
                self.keys.release(self.key_left)
                self.keys.release(self.key_right)

        return smoothed

    def update_pedals(self, right_pinch, left_pinch):
        enter = self.cfg["pinch_enter"]
        exit_ = self.cfg["pinch_exit"]

        if right_pinch is not None:
            if not self.gas_on and right_pinch < enter:
                self.gas_on = True
            elif self.gas_on and right_pinch > exit_:
                self.gas_on = False
        else:
            self.gas_on = False

        if left_pinch is not None:
            if not self.brake_on and left_pinch < enter:
                self.brake_on = True
            elif self.brake_on and left_pinch > exit_:
                self.brake_on = False
        else:
            self.brake_on = False

        if not self.paused:
            (self.keys.hold if self.gas_on else self.keys.release)(self.key_gas)
            (self.keys.hold if self.brake_on else self.keys.release)(self.key_brake)

    # -- drawing ----------------------------------------------------------
    def draw_hud(self, frame, angle_deg, left_pinch, right_pinch, hands_seen):
        h, w = frame.shape[:2]

        now = time.time()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)

        # --- semi-transparent top status panel ---------------------------
        panel_h = 112
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.line(frame, (0, panel_h), (w, panel_h), (0, 200, 255), 1)

        status_color = (100, 220, 100) if not self.paused else (60, 60, 230)
        header = "PAUSED" if self.paused else ("PREVIEW" if self.preview else "LIVE")
        cv2.putText(frame, header, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    status_color, 2, cv2.LINE_AA)

        col2_x = 150
        line1 = f"FPS {self._fps:4.1f}   Hands {hands_seen}/2   Steer {self.steering_state}"
        line2 = (f"Gas {'ON' if self.gas_on else '--'}   "
                 f"Brake {'ON' if self.brake_on else '--'}   "
                 f"Angle {angle_deg:+5.1f}deg")
        line3 = (f"Confidence: detect {self.det_conf:.2f} / track {self.track_conf:.2f}"
                 f"   Hand-swap: {'ON' if self.swap_hands else 'off'} (x)")
        for i, line in enumerate((line1, line2, line3)):
            cv2.putText(frame, line, (col2_x, 24 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (235, 235, 235), 1, cv2.LINE_AA)

        hints = "[c] calibrate  [space] pause  [x] fix mirrored hands  [ [ / ] ] confidence  [q] quit"
        cv2.putText(frame, hints, (16, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (170, 170, 170), 1, cv2.LINE_AA)

        # --- steering wheel gauge, bottom-center --------------------------
        cx, cy, r = w // 2, h - 78, 46
        max_deg = self.cfg["max_useful_deg"]
        clamped = max(-max_deg, min(max_deg, angle_deg))
        active = self.steering_state != "CENTER"
        color = (0, 210, 255) if active else (120, 220, 120)

        cv2.circle(frame, (cx, cy), r + 6, (40, 40, 40), -1)
        cv2.circle(frame, (cx, cy), r, color, 2)
        for spoke_deg in (0, 120, 240):
            a = math.radians(90 - clamped + spoke_deg)
            sx = int(cx + r * math.cos(a))
            sy = int(cy - r * math.sin(a))
            cv2.line(frame, (cx, cy), (sx, sy), color, 2)
        cv2.circle(frame, (cx, cy), 6, color, -1)
        cv2.putText(frame, "STEER", (cx - 26, cy + r + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (200, 200, 200), 1, cv2.LINE_AA)

        # --- pedal bars, bottom-left / bottom-right -----------------------
        self._draw_pedal_bar(frame, (28, h - 148), "BRAKE", "L", left_pinch, self.brake_on)
        self._draw_pedal_bar(frame, (w - 62, h - 148), "GAS", "R", right_pinch, self.gas_on)

    def _draw_pedal_bar(self, frame, top_left, label, hand_letter, pinch_value, active):
        x, y = top_left
        bar_w, bar_h = 34, 110
        bg = (60, 60, 60) if not active else (30, 60, 30)
        cv2.rectangle(frame, (x - 2, y - 2), (x + bar_w + 2, y + bar_h + 2), bg, -1)
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (150, 150, 150), 1)

        if pinch_value is not None:
            enter = self.cfg["pinch_enter"]
            fill_ratio = max(0.0, min(1.0, 1.0 - (pinch_value / (enter * 2))))
            fill_h = int(bar_h * fill_ratio)
            color = (0, 220, 0) if active else (0, 130, 230)
            cv2.rectangle(frame, (x, y + bar_h - fill_h), (x + bar_w, y + bar_h), color, -1)
        else:
            cv2.line(frame, (x, y + bar_h // 2), (x + bar_w, y + bar_h // 2), (90, 90, 90), 1)

        cv2.putText(frame, f"{label} ({hand_letter})", (x - 14, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        state_text = "ON" if active else ""
        if state_text:
            cv2.putText(frame, state_text, (x + 4, y + bar_h + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)

    # -- main loop ----------------------------------------------------------
    def run(self):
        cap = cv2.VideoCapture(self.cfg["camera_index"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["frame_width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["frame_height"])

        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera {self.cfg['camera_index']}. Check --camera and permissions.")
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera stream stopped. Controls released. Reconnect and restart.")
                import mediapipe as mp

                if self.cfg["mirror_display"]:
                    frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # VIDEO mode requires strictly increasing timestamps (ms).
                timestamp_ms = int((time.time() - self._video_start_time) * 1000)
                if timestamp_ms <= self._last_timestamp_ms:
                    timestamp_ms = self._last_timestamp_ms + 1
                self._last_timestamp_ms = timestamp_ms

                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

                left_landmarks = None
                right_landmarks = None
                hands_seen = 0

                if result.hand_landmarks and result.handedness:
                    hands_seen = len(result.hand_landmarks)
                    for landmarks, handedness in zip(result.hand_landmarks,
                                                       result.handedness):
                        label = handedness[0].category_name  # "Left"/"Right"
                        if self.swap_hands:
                            label = "Left" if label == "Right" else "Right"

                        if label == "Left":
                            left_landmarks = landmarks
                        else:
                            right_landmarks = landmarks

                        pts_px = [(int(p.x * w), int(p.y * h)) for p in landmarks]
                        draw_hand_skeleton(frame, pts_px)
                        label_pos = (pts_px[0][0] - 12, pts_px[0][1] + 30)
                        label_color = (255, 200, 0) if label == "Left" else (0, 200, 255)
                        cv2.putText(frame, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.putText(frame, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, label_color, 2, cv2.LINE_AA)

                angle_deg = 0.0
                left_pinch = None
                right_pinch = None

                if left_landmarks is not None:
                    left_pinch = pinch_ratio(left_landmarks, w, h)
                if right_landmarks is not None:
                    right_pinch = pinch_ratio(right_landmarks, w, h)

                if left_landmarks is not None and right_landmarks is not None:
                    lx, ly = hand_center(left_landmarks, w, h)
                    rx, ry = hand_center(right_landmarks, w, h)
                    # Angle of the line from left hand to right hand, relative
                    # to horizontal. Right hand lower than left => turning
                    # right (positive), mimicking a real wheel tilt.
                    raw_angle = math.degrees(math.atan2(ry - ly, rx - lx))
                    angle_deg = self.update_steering(raw_angle)
                else:
                    # Can't see both hands: don't steer, but keep smoother
                    # primed at 0 so we don't jerk on reacquisition.
                    self.angle_smoother.value = 0.0
                    angle_deg = 0.0
                    if not self.paused:
                        self.steering_state = "CENTER"
                        self.keys.release(self.key_left)
                        self.keys.release(self.key_right)

                self.update_pedals(right_pinch, left_pinch)

                if self.cfg["show_hud"]:
                    self.draw_hud(frame, angle_deg, left_pinch, right_pinch, hands_seen)

                cv2.imshow("Hand Steering Wheel (q to quit)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or ESC
                    break
                elif key == ord("c"):
                    # Calibrate: whatever angle you're holding right now
                    # becomes the new "center".
                    if hands_seen == 2:
                        self.calibration_offset += self.angle_smoother.value or 0.0
                        self.angle_smoother.value = 0.0
                        self.steering_state = "CENTER"
                        self.keys.release_all()
                elif key == ord(" "):
                    self.paused = not self.paused
                    if self.paused:
                        self.keys.release_all()
                elif key == ord("x"):
                    # Live toggle for the left/right mirroring fix, no
                    # restart needed. Watch the L/R labels on your hands
                    # to confirm which state is correct for your camera.
                    self.swap_hands = not self.swap_hands
                elif key == ord("]"):
                    self.adjust_confidence(+1)
                elif key == ord("["):
                    self.adjust_confidence(-1)

        finally:
            self.keys.release_all()
            cap.release()
            cv2.destroyAllWindows()
            self.landmarker.close()


def parse_settings(argv=None):
    parser = argparse.ArgumentParser(description="Configure camera and keyboard output")
    parser.add_argument("--preview", action="store_true", help="Display gestures without sending keys")
    parser.add_argument("--camera", type=int, default=CONFIG["camera_index"], help="Camera index")
    parser.add_argument("--keys", choices=KEY_SCHEMES, default=CONFIG["key_scheme"])
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("Camera index must be nonnegative")
    return {**CONFIG, "preview": args.preview, "camera_index": args.camera, "key_scheme": args.keys}


def main():
    try:
        HandSteeringApp(parse_settings()).run()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
