"""
predict.py - Real-time prediction from the webcam
Uses the MediaPipe Tasks API (v1.0+) to detect the hand → crop → CNN predict → return gesture + confidence
"""
import time
import unicodedata
import cv2
import torch
import numpy as np
import mediapipe as mp
from PIL import Image
from .model import load_model
from .dataset import get_inference_transform
from .config import (
    MODEL_SAVE_PATH, GESTURES, NONE_GESTURE, CAMERA_INDEX, CONFIDENCE_THRESHOLD, IMG_SIZE,
    SWIPE_MIN_RATIO, SWIPE_MIN_FRAMES, SWIPE_TIME_WINDOW,
    PINCH_CLOSE_RATIO, PINCH_RELEASE_RATIO, PINCH_FREEZE_RATIO,
    MONITOR_WINDOW_WIDTH
)
from .landmarks import (
    create_hand_landmarker, draw_landmarks, crop_hand, get_pinch_metrics,
    WRIST_IDX, INDEX_FINGER_MCP_IDX, MIDDLE_FINGER_MCP_IDX
)


class HandGesturePredictor:
    """Predict hand gestures in real time from the webcam."""

    def __init__(self, model_path=MODEL_SAVE_PATH):
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load CNN model
        self.model = load_model(model_path, device=self.device)
        self.transform = get_inference_transform()

        # MediaPipe HandLandmarker (Tasks API v1.0+)
        self.hand_landmarker = create_hand_landmarker()

        # Swipe tracking
        self._wrist_history = []  # list of (norm_x, norm_y, timestamp)
        self._pointer_frames = 0  # consecutive frames in point/pinch (suppresses swipe only when stable)
        # Hysteresis state for geometric pinch detection
        self._pinch_active = False

        print(f"✓ Model loaded on {self.device}")

    def _detect_swipe(self, landmarks):
        """
        Detect left/right swipes from palm center motion over a sliding time window.
        Uses normalized coordinates so it behaves identically on any camera resolution,
        and requires horizontal dominance so vertical motion does not trigger a swipe.

        Returns:
            "swipe_left", "swipe_right", or None
        """
        wrist = landmarks[WRIST_IDX]
        mid_mcp = landmarks[MIDDLE_FINGER_MCP_IDX]
        current_x = 0.5 * (wrist.x + mid_mcp.x)
        current_y = 0.5 * (wrist.y + mid_mcp.y)
        current_time = time.time()

        self._wrist_history.append((current_x, current_y, current_time))

        # Drop old history outside the time window
        self._wrist_history = [
            (x, y, t) for x, y, t in self._wrist_history
            if current_time - t <= SWIPE_TIME_WINDOW
        ]

        if len(self._wrist_history) >= SWIPE_MIN_FRAMES:
            start_x, start_y, _ = self._wrist_history[0]
            delta_x = current_x - start_x
            delta_y = current_y - start_y

            if abs(delta_x) >= SWIPE_MIN_RATIO and abs(delta_x) > abs(delta_y) * 1.4:
                self._wrist_history.clear()
                return "swipe_right" if delta_x > 0 else "swipe_left"

        return None

    def _classify(self, frame, landmarks):
        # CREATE A SKELETON IMAGE ON A BLACK BACKGROUND
        black_canvas = np.zeros_like(frame)
        draw_landmarks(black_canvas, landmarks)
        # Crop the skeleton region for the CNN
        # Resize with cv2 exactly like collect_data.py, so the CNN sees the same
        # pixels it was trained on (see the note at the top of landmarks.py)
        hand_crop = crop_hand(black_canvas, landmarks, size=IMG_SIZE)

        if hand_crop is None:
            return None, 0.0

        pil_image = Image.fromarray(cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB))
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            conf, predicted = torch.max(probabilities, 1)

        confidence = conf.item()
        if confidence < CONFIDENCE_THRESHOLD:
            return None, confidence
        # GESTURES holds only static poses; swipes come from _detect_swipe
        pred_name = GESTURES[predicted.item()]
        if pred_name == NONE_GESTURE:
            return None, confidence   # A hand, but not a gesture: no action
        return pred_name, confidence

    def predict_frame(self, frame):
        """
        Predict the gesture from a single frame.

        Args:
            frame: BGR frame from OpenCV

        Returns:
            (gesture_name, confidence, extra_data, annotated_frame)
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = self.hand_landmarker.detect(mp_image)

        gesture_name = None
        confidence = 0.0
        extra_data = None

        if detection_result.hand_landmarks:
            for landmarks in detection_result.hand_landmarks:
                # Draw landmarks
                draw_landmarks(frame, landmarks)

                # Track cursor with index MCP (base knuckle) instead of fingertip so
                # bending the index finger down to pinch does not drag the cursor down.
                frame_h, frame_w = frame.shape[:2]
                pinch_ratio, index_extended = get_pinch_metrics(landmarks, frame_w, frame_h)
                cursor_anchor = landmarks[INDEX_FINGER_MCP_IDX]
                extra_data = {
                    "x": cursor_anchor.x,
                    "y": cursor_anchor.y,
                    "freeze_cursor": pinch_ratio < PINCH_FREEZE_RATIO,
                }

                gesture_name, confidence = self._classify(frame, landmarks)

                # Hybrid pinch detection: combine CNN prediction with scale-invariant
                # thumb-index distance (with hysteresis) for responsive clicking,
                # while avoiding false triggers on clear non-pointer poses like fist/peace.
                non_pointer_pose = gesture_name in (
                    "fist", "thumbs_up", "thumbs_down", "open_palm", "peace"
                )
                if non_pointer_pose:
                    self._pinch_active = False
                elif self._pinch_active:
                    if pinch_ratio < PINCH_RELEASE_RATIO or gesture_name == "pinch":
                        gesture_name = "pinch"
                        confidence = max(confidence, 0.95)
                    else:
                        self._pinch_active = False
                else:
                    if gesture_name == "pinch" or (
                        pinch_ratio <= PINCH_CLOSE_RATIO and index_extended
                    ):
                        self._pinch_active = True
                        gesture_name = "pinch"
                        confidence = max(confidence, 0.95)

                if gesture_name in ("point", "pinch"):
                    self._pointer_frames += 1
                    # Only clear swipe history once stably pointing/pinching (2+ frames)
                    # so a 1-frame CNN flicker during a fast swipe never breaks swipe detection.
                    if self._pointer_frames >= 2:
                        self._wrist_history.clear()
                        break
                else:
                    self._pointer_frames = 0

                swipe = self._detect_swipe(landmarks)
                if swipe:
                    gesture_name = swipe
                    confidence = 1.0
                    break
        else:
            # Do not wipe _wrist_history on a 1-frame motion-blur drop; old entries
            # naturally expire via SWIPE_TIME_WINDOW.
            self._pointer_frames = 0
            self._pinch_active = False

        # Draw the result on the frame
        if gesture_name:
            color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
            text = f"{gesture_name} ({confidence:.0%})"
            cv2.putText(frame, text, (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        else:
            cv2.putText(frame, "No gesture detected", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)

        return gesture_name, confidence, extra_data, frame

    def close(self):
        """Release resources."""
        self.hand_landmarker.close()


def _setup_monitor_window(window_name, cap):
    """Create a large, resizable OpenCV monitor window preserving camera aspect ratio."""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cam_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cam_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if cam_w > 0 and cam_h > 0:
        win_h = int(MONITOR_WINDOW_WIDTH * (cam_h / cam_w))
    else:
        win_h = int(MONITOR_WINDOW_WIDTH * 3 / 4)
    cv2.resizeWindow(window_name, MONITOR_WINDOW_WIDTH, win_h)


def run_prediction_demo():
    """Run the real-time recognition demo (prediction only, no control)."""
    predictor = HandGesturePredictor()
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("✗ Could not open webcam!")
        return

    window_name = "Hand Gesture Prediction"
    _setup_monitor_window(window_name, cap)

    print("\n  Gesture recognition demo - Press [Q] to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gesture, confidence, extra, annotated = predictor.predict_frame(frame)

        if gesture:
            print(f"  → {gesture} ({confidence:.0%})")

        cv2.imshow(window_name, annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    predictor.close()


def _to_ascii_overlay(text):
    """Convert Unicode/emoji text to ASCII so cv2.putText doesn't render '???'."""
    text = text.replace("→", "->").replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in normalized if ord(ch) < 128)
    return " ".join(ascii_text.split())


def run_realtime_controller():
    """Run the actual computer control mode."""
    from .gesture_controller import GestureController

    predictor = HandGesturePredictor()
    controller = GestureController()
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("✗ Could not open webcam!")
        return

    window_name = "Hand Gesture Controller"
    _setup_monitor_window(window_name, cap)

    print("\n  Controller running - Press [Q] to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gesture, confidence, extra_data, annotated = predictor.predict_frame(frame)

        # Always call execute (even when gesture is None) so the controller resets its hand state
        action_result = controller.execute(gesture, extra_data)

        if gesture:
            if action_result:
                # Avoid spamming the GUI console at 20-30 FPS while moving the cursor
                if gesture != "point":
                    print(f"  → {gesture} ({confidence:.0%}) | Action: {action_result}")
                # Show the action on screen (ASCII-safe for cv2.putText)
                overlay_text = _to_ascii_overlay(action_result)
                cv2.putText(annotated, overlay_text, (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

        cv2.imshow(window_name, annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    predictor.close()


if __name__ == "__main__":
    # Demo
    run_prediction_demo()
