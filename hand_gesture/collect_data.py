"""
collect_data.py - Collect hand gesture data from the webcam
Uses the MediaPipe Tasks API (v1.0+) to detect the hand, crop the hand region, and save images into per-label folders.
"""
import os
import cv2
import time
import numpy as np
import mediapipe as mp
from .config import (
    DATASET_DIR, GESTURES, NONE_GESTURE, CAMERA_INDEX, COLLECT_NUM_SAMPLES,
    IMG_SIZE, MONITOR_WINDOW_WIDTH
)
from .landmarks import create_hand_landmarker, draw_landmarks, crop_hand


def safe_imwrite(filepath, img):
    """
    Write an image to file, supporting Unicode paths on Windows.
    cv2.imwrite() fails silently on paths containing non-ASCII characters,
    so use cv2.imencode() + write the bytes with Python instead.
    """
    success, encoded = cv2.imencode('.jpg', img)
    if success:
        with open(filepath, 'wb') as f:
            f.write(encoded.tobytes())
        return True
    return False


def next_file_index(gesture_dir, gesture):
    """
    Return the index after the highest existing <gesture>_NNNN image,
    so new captures never overwrite old ones even if numbering has gaps.
    """
    prefix = f"{gesture}_"
    indices = []
    for f in os.listdir(gesture_dir):
        stem, ext = os.path.splitext(f)
        if ext in ('.jpg', '.png') and stem.startswith(prefix):
            number = stem[len(prefix):]
            if number.isdigit():
                indices.append(int(number))
    return max(indices) + 1 if indices else 0


def create_dataset_dirs():
    """Create a directory for each gesture."""
    for gesture in GESTURES:
        gesture_dir = os.path.join(DATASET_DIR, gesture)
        os.makedirs(gesture_dir, exist_ok=True)
    print(f"✓ Created {len(GESTURES)} directories in {DATASET_DIR}")


def collect_gesture_data():
    """
    Run the data collection loop.

    Controls:
        - Press 's' to start/pause auto capture
        - Press 'c' to capture a single image
        - Press 'n' to move to the next gesture (auto capture turns off)
        - Press 'q' to quit
    """
    create_dataset_dirs()

    hand_landmarker = create_hand_landmarker()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("✗ Could not open webcam!")
        return

    window_name = "Collect Data - Hand Gesture"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cam_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cam_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    win_h = int(MONITOR_WINDOW_WIDTH * (cam_h / cam_w)) if (cam_w > 0 and cam_h > 0) else int(MONITOR_WINDOW_WIDTH * 3 / 4)
    cv2.resizeWindow(window_name, MONITOR_WINDOW_WIDTH, win_h)

    current_gesture_idx = 0
    total_count = 0     # All images for the current gesture (existing + new)
    session_count = 0   # Images captured in this session for the current gesture
    auto_capture = False
    last_capture_time = 0
    capture_interval = 0.15  # Auto capture every 0.15s

    print("\n" + "=" * 60)
    print("  HAND GESTURE DATA COLLECTION")
    print("=" * 60)
    print("  [S] Toggle auto capture")
    print("  [C] Capture one image")
    print("  [N] Next gesture")
    print("  [Q] Quit")
    print("=" * 60)

    while current_gesture_idx < len(GESTURES):
        gesture = GESTURES[current_gesture_idx]
        gesture_dir = os.path.join(DATASET_DIR, gesture)

        # Keep existing images and capture COLLECT_NUM_SAMPLES more on top
        total_count = len([f for f in os.listdir(gesture_dir)
                           if f.endswith(('.jpg', '.png'))])
        session_count = 0
        file_index = next_file_index(gesture_dir, gesture)
        auto_capture = False   # Wait for S again so the user can change their hand pose first

        print(f"\n→ Collecting: [{gesture}] "
              f"({total_count} existing, capturing {COLLECT_NUM_SAMPLES} more) - press S to start")
        if gesture == NONE_GESTURE:
            print("  Show hands that are NOT one of the gestures: move between gestures,")
            print("  half-formed gestures, a relaxed or tilted hand, a hand partly out of view.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Mirror

            # Convert to RGB and create a MediaPipe Image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Detect hand
            detection_result = hand_landmarker.detect(mp_image)

            hand_crop = None

            if detection_result.hand_landmarks:
                for landmarks in detection_result.hand_landmarks:
                    # Draw landmarks on the real frame (for the user to see)
                    draw_landmarks(frame, landmarks)

                    # CREATE A SKELETON IMAGE ON A BLACK BACKGROUND (for the AI to learn)
                    black_canvas = np.zeros_like(frame)
                    draw_landmarks(black_canvas, landmarks)

                    # Crop the hand region from the skeleton image instead of the real frame
                    hand_crop = crop_hand(black_canvas, landmarks, size=IMG_SIZE)

            # Display info
            status_text = (f"Gesture: {gesture} | Session: {session_count}/{COLLECT_NUM_SAMPLES}"
                           f" | Total: {total_count}")
            mode_text = "AUTO CAPTURE" if auto_capture else "MANUAL"

            cv2.putText(frame, status_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, mode_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       (0, 0, 255) if auto_capture else (200, 200, 200), 2)

            if hand_crop is not None:
                # Show crop preview
                preview = cv2.resize(hand_crop, (128, 128))
                frame[10:138, frame.shape[1]-138:frame.shape[1]-10] = preview

            # Auto capture
            if auto_capture and hand_crop is not None:
                current_time = time.time()
                if current_time - last_capture_time >= capture_interval:
                    filename = f"{gesture}_{file_index:04d}.jpg"
                    filepath = os.path.join(gesture_dir, filename)
                    if safe_imwrite(filepath, hand_crop):
                        file_index += 1
                        total_count += 1
                        session_count += 1
                    last_capture_time = current_time

                    if session_count >= COLLECT_NUM_SAMPLES:
                        print(f"  ✓ Collected {COLLECT_NUM_SAMPLES} new images for [{gesture}]"
                              f" (total: {total_count})!")
                        auto_capture = False
                        break

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                hand_landmarker.close()
                print("\n✓ Exited data collection.")
                return
            elif key == ord('s'):
                auto_capture = not auto_capture
                print(f"  {'▶ Started' if auto_capture else '⏸ Paused'} auto capture")
            elif key == ord('c') and hand_crop is not None:
                filename = f"{gesture}_{file_index:04d}.jpg"
                filepath = os.path.join(gesture_dir, filename)
                if safe_imwrite(filepath, hand_crop):
                    file_index += 1
                    total_count += 1
                    session_count += 1
                    print(f"  📷 Captured: {filename} "
                          f"(session {session_count}/{COLLECT_NUM_SAMPLES}, total {total_count})")
            elif key == ord('n'):
                break

        current_gesture_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    hand_landmarker.close()
    print("\n✓ Data collection complete!")


if __name__ == "__main__":
    collect_gesture_data()

