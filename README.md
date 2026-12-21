# 🖐 Hand Motion Detection

Control your computer with hand gestures through a webcam. **MediaPipe** detects 21 hand landmarks, which are redrawn as a skeleton image on a black background; a **CNN** (PyTorch) then classifies that image into one of 7 static gestures or `none` (not a gesture), swipes are detected from wrist motion, and each gesture maps to an action (play/pause, volume, mouse movement, slide navigation…).

The project also includes a from-scratch re-implementation of the CNN in **pure NumPy** (forward + backward) to illustrate how the network works internally.

## Pipeline

```
Webcam → MediaPipe HandLandmarker → Draw skeleton (black background) → Crop 64×64
       → CNN → Softmax → Gesture (+ swipe detection from wrist motion)
       → GestureController → Hotkeys / mouse / volume
```

Using skeleton images instead of raw camera frames makes the model independent of skin color, lighting and background.

## Gestures and actions

| Gesture       | Action                            |
|---------------|-----------------------------------|
| `fist`        | Play / Pause media                |
| `open_palm`   | Mute / Unmute                     |
| `thumbs_up`   | Volume up 5%                      |
| `thumbs_down` | Volume down 5%                    |
| `peace`       | Screenshot (`Win+Shift+S`)        |
| `point`       | Move cursor with index fingertip  |
| `pinch`       | Left click                        |
| `none`        | No action (hand is not a gesture) |
| `swipe_left`  | Previous slide (← key)            |
| `swipe_right` | Next slide (→ key)                |

`swipe_left` / `swipe_right` are detected from wrist movement within 0.5s, not by the CNN: a single still image cannot show the direction of a swipe, so they are not CNN classes and need no training images.

`none` is a CNN class trained on hands that are not one of the gestures (transitions, half-formed or relaxed hands). Without it, softmax always spreads probability over the real gestures, so an unfamiliar pose can still pass the confidence threshold. Collect it like any other gesture; it comes last in data collection.

`fist`, `open_palm`, `peace` and `pinch` fire once per hold, after the pose has been held for 0.5s (`ONE_SHOT_HOLD_SECONDS`), so a swipe made with an open palm is not taken as mute first. Lower or change your hand to fire the same gesture again.

## Project structure

```
Hand_motion_detection/
├── main.py                    # Entry point (CLI)
├── requirements.txt
├── hand_gesture/
│   ├── config.py              # Paths, gesture list, hyperparameters
│   ├── landmarks.py           # MediaPipe: setup, skeleton drawing, hand cropping
│   ├── collect_data.py        # Collect images from the webcam
│   ├── dataset.py             # Dataset + augmentation + DataLoader
│   ├── model.py               # HandGestureCNN architecture
│   ├── train.py               # Training + early stopping
│   ├── predict.py             # Real-time recognition
│   ├── gesture_controller.py  # Gesture → action mapping
│   └── gui.py                 # Tkinter GUI
├── implement/
│   └── cnn_numpy_implement.py # CNN implemented in NumPy (forward + backward)
├── dataset/                   # One folder of 64×64 skeleton images per static gesture
└── models/
    ├── best_model.pth         # Trained CNN weights
    └── hand_landmarker.task   # MediaPipe Hand Landmarker model
```

## Installation

Requires Python 3.10+ and a webcam.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> GUI mode requires Tkinter. On macOS with Homebrew Python: `brew install python-tk`.

## Usage

```bash
python main.py                  # Open the GUI (default)
python main.py --mode collect   # Collect data
python main.py --mode train     # Train the model
python main.py --mode predict   # Recognition demo (no computer control)
python main.py --mode control   # Control the computer with gestures
```

The repo already ships with the dataset and `models/best_model.pth`, so you can run `predict` / `control` right away.

### 1. Data collection

| Key  | Function                     |
|------|------------------------------|
| `S`  | Toggle auto capture          |
| `C`  | Capture a single image       |
| `N`  | Move to the next gesture (auto capture turns off; press `S` again) |
| `Q`  | Quit                         |

Images are saved to `dataset/<gesture>/`. Each session keeps the existing images and captures `COLLECT_NUM_SAMPLES` more per gesture (default 300); new files continue the numbering, so nothing is overwritten. Keep changing your hand angle while capturing.

Training needs at least `MIN_SAMPLES_PER_GESTURE` images per gesture (default 200). The GUI's **Check Dataset** button shows which gestures are below it.

### 2. Training

Each gesture's images are split **in capture order** (by file number): the oldest 70% go to train, the next 15% to validation and the newest 15% to test, with 5 frames dropped at each boundary. Frames captured 0.15s apart are near-duplicates, so a random split would put copies of the same moment in both train and val, and accuracy would look much better than it is on a new session.

Adam + `ReduceLROnPlateau`, early stopping after 7 epochs without `val_loss` improvement. The best model (by validation) is saved to `models/best_model.pth`, then evaluated once on the test set, which is the number to trust.

### 3. Control

Press `Q` in the camera window to quit. `pyautogui` has a failsafe: move the mouse into a screen corner for an emergency stop.

## CNN architecture

```
Input 3×64×64
├─ Conv3×3(32)  → BatchNorm → ReLU → MaxPool2   → 32×32×32
├─ Conv3×3(64)  → BatchNorm → ReLU → MaxPool2   → 64×16×16
├─ Conv3×3(128) → BatchNorm → ReLU → MaxPool2   → 128×8×8
└─ Flatten → FC 512 → ReLU → Dropout(0.5)
           → FC 128 → ReLU → Dropout(0.3) → FC 8 (7 gestures + none)
```

About 4.36 million parameters. All hyperparameters live in [hand_gesture/config.py](hand_gesture/config.py).

## NumPy CNN

[implement/cnn_numpy_implement.py](implement/cnn_numpy_implement.py) re-implements the exact architecture above in NumPy:

- `forward_with_cache`: forward pass for a `(N, C, H, W)` batch, with BatchNorm (train/eval, running stats) and inverted dropout
- `backward`: backpropagation through the whole network, returning gradients with the same keys as `params`

Verified results: the forward pass matches `best_model.pth` (error ~1e-14), and gradients match PyTorch autograd and finite differences.

## OS notes

- **Windows:** fully supported. Volume is controlled directly via `pycaw`.
- **macOS / Linux:** volume uses media keys via `pyautogui`. The `Win+Shift+S` screenshot shortcut only exists on Windows. On macOS, grant Camera and Accessibility permissions to your Terminal / IDE.
