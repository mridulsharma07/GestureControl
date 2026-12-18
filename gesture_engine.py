"""Reusable hand-gesture recognition and control engine."""

from collections import deque
import math
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

from system_controls import control_music, set_volume


class GestureEngine:
    """Processes webcam frames with MediaPipe Hands to control volume and media."""

    def __init__(self, camera_index=0, open_camera=True):
        """Initialize MediaPipe Hands, thresholds, state, and optional webcam."""
        self.camera_index = camera_index

        # Thread-safe feature flags
        self._flag_lock = threading.RLock()
        self._cap_lock = threading.Lock()
        self._tracking_enabled = True
        self._camera_enabled = True
        self._volume_enabled = True
        self._track_nav_enabled = True
        self._play_pause_enabled = True

        # Mode & gesture confirmation thresholds
        self.active_mode = None
        self.gesture_confirmation = 5
        self.open_palm_frames = 0
        self.peace_sign_frames = 0
        self.closed_fist_frames = 0

        # Volume control thresholds & state
        self.min_distance = 30
        self.max_distance = 90
        self.volume_smoothing = 0.25
        self.volume_update_interval = 0.08
        self.smooth_distance = None
        self.current_volume = None
        self.display_volume = None
        self.last_volume_update = 0.0

        # Music & swipe thresholds & state
        self.music_cooldown = 1.5
        self.last_music_action = 0.0
        self.swipe_threshold = 0.12
        self.swipe_window = 0.60
        self.swipe_min_samples = 4
        self.swipe_history = deque()
        self.swipe_armed = True

        # Engine status tracking
        self.last_action = None

        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

        self.cap = None
        if open_camera:
            self.open_camera()

    # ------------------------------------------------------------------
    # Thread-safe boolean flags
    # ------------------------------------------------------------------

    @property
    def tracking_enabled(self):
        with self._flag_lock:
            return self._tracking_enabled

    @tracking_enabled.setter
    def tracking_enabled(self, value):
        with self._flag_lock:
            self._tracking_enabled = bool(value)

    @property
    def camera_enabled(self):
        with self._flag_lock:
            return self._camera_enabled

    @camera_enabled.setter
    def camera_enabled(self, value):
        with self._flag_lock:
            self._camera_enabled = bool(value)

    @property
    def volume_enabled(self):
        with self._flag_lock:
            return self._volume_enabled

    @volume_enabled.setter
    def volume_enabled(self, value):
        with self._flag_lock:
            self._volume_enabled = bool(value)

    @property
    def track_nav_enabled(self):
        with self._flag_lock:
            return self._track_nav_enabled

    @track_nav_enabled.setter
    def track_nav_enabled(self, value):
        with self._flag_lock:
            self._track_nav_enabled = bool(value)

    @property
    def play_pause_enabled(self):
        with self._flag_lock:
            return self._play_pause_enabled

    @play_pause_enabled.setter
    def play_pause_enabled(self, value):
        with self._flag_lock:
            self._play_pause_enabled = bool(value)

    # ------------------------------------------------------------------
    # Camera & lifecycle management
    # ------------------------------------------------------------------

    def open_camera(self):
        """Open the configured webcam capture device if not already open."""
        with self._cap_lock:
            if self.cap is None or not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.camera_index)
            return self.cap.isOpened()

    def is_camera_opened(self):
        """Return True when the webcam capture device is currently opened."""
        with self._cap_lock:
            return self.cap is not None and self.cap.isOpened()

    def release_camera(self):
        """Release the webcam capture device without closing MediaPipe."""
        with self._cap_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def release(self):
        """Release webcam and MediaPipe resources."""
        self.release_camera()
        if self.hands is not None:
            self.hands.close()
            self.hands = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    # ------------------------------------------------------------------
    # Internal state helpers
    # ------------------------------------------------------------------

    def _reset_swipe(self):
        """Clear swipe history and re-arm swipe detection."""
        self.swipe_history.clear()
        self.swipe_armed = True

    def _reset_confirmation_counters(self):
        """Reset multi-frame gesture confirmation counters."""
        self.open_palm_frames = 0
        self.peace_sign_frames = 0
        self.closed_fist_frames = 0

    def _reset_volume_state(self):
        """Reset volume smoothing and cached volume values."""
        self.smooth_distance = None
        self.current_volume = None
        self.display_volume = None

    def _deactivate_mode(self):
        """Return to idle mode and clear transient mode state."""
        if self.active_mode is not None:
            print(f"{self.active_mode.upper()} MODE DEACTIVATED")
            self.last_action = f"{self.active_mode.capitalize()} mode deactivated"
        self.active_mode = None
        self._reset_volume_state()
        self._reset_swipe()

    def _build_state(self, status, hand_detected):
        """Build the state dictionary returned by ``process_frame``."""
        return {
            "mode": self.active_mode,
            "status": status,
            "volume": self.display_volume,
            "last_action": self.last_action,
            "hand_detected": hand_detected,
        }

    def _trigger_music(self, action):
        """Apply music cooldown and invoke system media control."""
        current_time = time.time()
        if current_time - self.last_music_action < self.music_cooldown:
            print("Music action rejected: cooldown active.")
            return False

        if control_music(action):
            print(f"Music action: {action.upper()}")
            self.last_music_action = current_time
            self.last_action = action.capitalize()
            return True

        print("No suitable active music player found.")
        return False

    def _detect_swipe(self, current_x):
        """Track wrist horizontal motion and detect left/right swipe gestures."""
        current_time = time.time()

        while (
            self.swipe_history
            and current_time - self.swipe_history[0][0] > self.swipe_window
        ):
            self.swipe_history.popleft()

        self.swipe_history.append((current_time, current_x))

        if len(self.swipe_history) < self.swipe_min_samples:
            return None

        if not self.swipe_armed:
            return None

        start_x = self.swipe_history[0][1]
        movement = current_x - start_x

        if movement >= self.swipe_threshold:
            self.swipe_armed = False
            self.swipe_history.clear()
            return "next"

        if movement <= -self.swipe_threshold:
            self.swipe_armed = False
            self.swipe_history.clear()
            return "previous"

        return None

    def _apply_volume(self, distance):
        """Smooth pinch distance, map to 0-100%, and throttle OS volume updates."""
        if self.smooth_distance is None:
            self.smooth_distance = distance
        else:
            self.smooth_distance = (
                self.volume_smoothing * distance
                + (1 - self.volume_smoothing) * self.smooth_distance
            )

        volume = np.interp(
            self.smooth_distance,
            [self.min_distance, self.max_distance],
            [0, 100],
        )
        volume = int(np.clip(volume, 0, 100))
        self.display_volume = volume

        current_time = time.time()
        if (
            self.current_volume is None
            or abs(volume - self.current_volume) >= 2
        ) and (
            current_time - self.last_volume_update >= self.volume_update_interval
        ):
            if set_volume(volume):
                self.current_volume = volume
                self.last_volume_update = current_time
                self.last_action = f"Volume: {volume}%"
            else:
                print("Volume command failed.")

        return volume

    def _extract_signals(self, landmarks, width, height):
        """Compute finger extension and posture booleans from MediaPipe landmarks."""
        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        index_tip = landmarks[8]
        index_pip = landmarks[6]
        index_mcp = landmarks[5]
        middle_tip = landmarks[12]
        middle_pip = landmarks[10]
        ring_tip = landmarks[16]
        ring_pip = landmarks[14]
        pinky_tip = landmarks[20]
        pinky_pip = landmarks[18]

        index_extended = index_tip.y < index_pip.y
        middle_extended = middle_tip.y < middle_pip.y
        ring_extended = ring_tip.y < ring_pip.y
        pinky_extended = pinky_tip.y < pinky_pip.y

        fingers_extended = [
            index_extended,
            middle_extended,
            ring_extended,
            pinky_extended,
        ]

        open_palm = all(fingers_extended)
        peace_sign = (
            index_extended
            and middle_extended
            and not ring_extended
            and not pinky_extended
        )
        fingers_curled = not any(fingers_extended)

        palm_scale = math.hypot(
            (landmarks[9].x - wrist.x) * width,
            (landmarks[9].y - wrist.y) * height,
        )
        thumb_palm_distance = math.hypot(
            (thumb_tip.x - index_mcp.x) * width,
            (thumb_tip.y - index_mcp.y) * height,
        )
        thumb_tucked = thumb_palm_distance < palm_scale * 0.55

        closed_fist = fingers_curled and thumb_tucked
        thumb_up = (
            fingers_curled
            and thumb_tip.y < thumb_ip.y - 0.02
            and not thumb_tucked
        )
        thumb_down = (
            fingers_curled
            and thumb_tip.y > thumb_ip.y + 0.02
            and not thumb_tucked
        )
        pointing = (
            index_extended
            and not middle_extended
            and not ring_extended
            and not pinky_extended
        )

        return {
            "wrist": wrist,
            "thumb_tip": thumb_tip,
            "index_tip": index_tip,
            "open_palm": open_palm,
            "peace_sign": peace_sign,
            "closed_fist": closed_fist,
            "thumb_up": thumb_up,
            "thumb_down": thumb_down,
            "pointing": pointing,
        }

    def _update_mode(self, signals, volume_enabled, music_enabled):
        """Update confirmation counters and transition between idle, volume, and music modes."""
        self.open_palm_frames = (
            self.open_palm_frames + 1 if signals["open_palm"] else 0
        )
        self.peace_sign_frames = (
            self.peace_sign_frames + 1 if signals["peace_sign"] else 0
        )
        self.closed_fist_frames = (
            self.closed_fist_frames + 1 if signals["closed_fist"] else 0
        )

        if (
            self.active_mode is None
            and volume_enabled
            and self.open_palm_frames >= self.gesture_confirmation
        ):
            self.active_mode = "volume"
            self._reset_volume_state()
            self._reset_swipe()
            self.last_action = "Volume mode activated"
            print("VOLUME MODE ACTIVATED")

        elif (
            self.active_mode is None
            and music_enabled
            and self.peace_sign_frames >= self.gesture_confirmation
        ):
            self.active_mode = "music"
            self._reset_swipe()
            self.last_action = "Music mode activated"
            print("MUSIC MODE ACTIVATED")

        if (
            self.active_mode is not None
            and self.closed_fist_frames >= self.gesture_confirmation
        ):
            self._deactivate_mode()
        elif self.active_mode == "volume" and not volume_enabled:
            self._deactivate_mode()
        elif self.active_mode == "music" and not music_enabled:
            self._deactivate_mode()

    def _handle_volume_mode(self, frame, signals, width, height):
        """Process thumb-index pinch distance and annotate volume feedback."""
        self._reset_swipe()

        if not signals["open_palm"] and not signals["closed_fist"]:
            thumb_tip = signals["thumb_tip"]
            index_tip = signals["index_tip"]

            x1 = int(thumb_tip.x * width)
            y1 = int(thumb_tip.y * height)
            x2 = int(index_tip.x * width)
            y2 = int(index_tip.y * height)

            distance = math.hypot(x2 - x1, y2 - y1)
            volume = self._apply_volume(distance)

            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.circle(frame, (x1, y1), 8, (255, 0, 255), cv2.FILLED)
            cv2.circle(frame, (x2, y2), 8, (255, 0, 255), cv2.FILLED)
            cv2.putText(
                frame,
                f"Volume: {volume}%",
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        return "VOLUME MODE: ACTIVE", (0, 255, 0)

    def _handle_music_mode(
        self, frame, signals, track_nav_enabled, play_pause_enabled
    ):
        """Process play/pause and swipe gestures and annotate music feedback."""
        status = "MUSIC MODE: ACTIVE"
        status_color = (255, 200, 0)

        if signals["thumb_up"] and play_pause_enabled:
            self._reset_swipe()
            if self._trigger_music("play"):
                status = "PLAYING MUSIC"
                status_color = (0, 255, 0)

        elif signals["thumb_down"] and play_pause_enabled:
            self._reset_swipe()
            if self._trigger_music("pause"):
                status = "PAUSING MUSIC"
                status_color = (0, 255, 0)

        elif signals["pointing"] and track_nav_enabled:
            swipe_action = self._detect_swipe(signals["wrist"].x)

            if swipe_action == "next":
                if self._trigger_music("next"):
                    print("RIGHT SWIPE: NEXT TRACK")
                    status = "NEXT TRACK"
                    status_color = (0, 255, 0)
                else:
                    status = "NEXT TRACK BLOCKED"
                    status_color = (0, 165, 255)

            elif swipe_action == "previous":
                if self._trigger_music("previous"):
                    print("LEFT SWIPE: PREVIOUS TRACK")
                    status = "PREVIOUS TRACK"
                    status_color = (0, 255, 0)
                else:
                    status = "PREVIOUS TRACK BLOCKED"
                    status_color = (0, 165, 255)

            cv2.putText(
                frame,
                "Swipe: Tracking"
                if self.swipe_armed
                else "Swipe: Release to re-arm",
                (30, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )

        else:
            self._reset_swipe()

        return status, status_color

    # ------------------------------------------------------------------
    # Public frame processing entry point
    # ------------------------------------------------------------------

    def process_frame(self, frame=None):
        """Capture (or accept) one BGR frame, run gesture logic, and return state.

        Returns ``(annotated_frame, state_dict)`` where ``state_dict`` contains
        ``mode``, ``status``, ``volume``, ``last_action``, and ``hand_detected``.
        """
        with self._flag_lock:
            camera_enabled = self._camera_enabled
            tracking_enabled = self._tracking_enabled
            volume_enabled = self._volume_enabled
            track_nav_enabled = self._track_nav_enabled
            play_pause_enabled = self._play_pause_enabled

        if not camera_enabled:
            self.release_camera()
            self._reset_confirmation_counters()
            self._reset_swipe()
            if self.active_mode is not None:
                self._deactivate_mode()
            return None, self._build_state(
                status="CAMERA PAUSED",
                hand_detected=False,
            )

        if frame is None:
            with self._cap_lock:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.camera_index)
                if not self.cap.isOpened():
                    return None, self._build_state(
                        status="CAMERA UNAVAILABLE",
                        hand_detected=False,
                    )
                success, captured = self.cap.read()
            if not success or captured is None:
                return None, self._build_state(
                    status="CAMERA READ FAILED",
                    hand_detected=False,
                )
            frame = cv2.flip(captured, 1)
        else:
            frame = frame.copy()

        if not tracking_enabled:
            self._reset_confirmation_counters()
            self._reset_swipe()
            if self.active_mode is not None:
                self._deactivate_mode()
            cv2.putText(
                frame,
                "TRACKING PAUSED",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 200, 255),
                2,
            )
            return frame, self._build_state(
                status="TRACKING PAUSED",
                hand_detected=False,
            )

        height, width, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            self.mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
            )

            signals = self._extract_signals(
                hand_landmarks.landmark,
                width,
                height,
            )
            music_enabled = track_nav_enabled or play_pause_enabled
            self._update_mode(signals, volume_enabled, music_enabled)

            if self.active_mode == "volume":
                status, status_color = self._handle_volume_mode(
                    frame, signals, width, height
                )
            elif self.active_mode == "music":
                status, status_color = self._handle_music_mode(
                    frame, signals, track_nav_enabled, play_pause_enabled
                )
            else:
                self._reset_swipe()
                status = "WAITING FOR GESTURE"
                status_color = (0, 200, 255)

            cv2.putText(
                frame,
                status,
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2,
            )
            return frame, self._build_state(
                status=status,
                hand_detected=True,
            )

        self._reset_confirmation_counters()
        self._reset_swipe()
        status = "No hand detected"
        cv2.putText(
            frame,
            status,
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        return frame, self._build_state(
            status=status,
            hand_detected=False,
        )
