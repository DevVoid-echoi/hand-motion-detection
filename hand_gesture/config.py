"""
config.py - Shared configuration for the Hand Gesture Recognition project
"""
import os

# ==================== Paths ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Project root
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
HAND_LANDMARKER_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

# ==================== Gestures ====================
# Static hand poses: these are the CNN's classes, collected and trained on.
GESTURES = [
    "fist",           # Closed fist
    "open_palm",      # Open palm
    "thumbs_up",      # Thumb up
    "thumbs_down",    # Thumb down
    "peace",          # Two fingers (V sign)
    "point",          # Pointing (index finger)
    "pinch",          # Pinch fingers (mouse click)
    "none",           # Not a gesture: transitions, half-formed or relaxed hands → no action
]
# Keep "none" LAST: a model trained before it existed (7 outputs) still maps its
# outputs to the right names, so it keeps working until you retrain.
NONE_GESTURE = "none"

# Motion gestures: detected from wrist movement in predict.py, not by the CNN
# (a single still image cannot show the direction of a swipe).
MOTION_GESTURES = ["swipe_left", "swipe_right"]

NUM_CLASSES = len(GESTURES)

# ==================== Image ====================
IMG_SIZE = 64           # Input image size (64x64)
IMG_CHANNELS = 3        # RGB

# ==================== Training Hyperparameters ====================
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
# Split each gesture's images in capture order (by file number): the oldest go to
# train, then val, and the newest to test. Frames 0.15s apart are near-duplicates,
# so a random split would leak them into val/test and inflate accuracy.
VAL_SPLIT = 0.15        # Picks the best epoch (early stopping)
TEST_SPLIT = 0.15       # Held out, evaluated once after training
SPLIT_GAP = 5           # Frames dropped at each block boundary (no near-duplicates across sets)
EARLY_STOP_PATIENCE = 7 # Stop early if val_loss doesn't improve for N epochs

# ==================== Data Augmentation ====================
AUGMENTATION = {
    "random_horizontal_flip": 0.5,
    "random_rotation": 15,        # Rotate up to 15 degrees
    "color_jitter_brightness": 0.2,
    "color_jitter_contrast": 0.2,
}

# ==================== Data Collection ====================
COLLECT_NUM_SAMPLES = 300       # New images to capture per gesture in each session
MIN_SAMPLES_PER_GESTURE = 200   # Minimum images per gesture before training (Check Dataset)
CAMERA_INDEX = 0                # Camera index (0 = default webcam)

# ==================== Prediction ====================
CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence required to execute an action
COOLDOWN_SECONDS = 1.0      # Wait time between two executions of an action
GESTURE_STABLE_FRAMES = 3   # Frames a gesture must last before it counts (filters CNN flicker)
# fist / open_palm / peace / pinch fire only after being held this long, so a swipe
# made with that pose is detected first. Keep it >= SWIPE_TIME_WINDOW.
ONE_SHOT_HOLD_SECONDS = 0.5

# ==================== Swipe Detection ====================
SWIPE_DISTANCE_THRESHOLD = 80   # Minimum pixels to count as a swipe
SWIPE_TIME_WINDOW = 0.5         # Seconds - maximum time to complete a swipe
