"""
gesture_controller.py - Map hand gestures to computer control actions
"""
import math
import time
import pyautogui
from .config import (
    COOLDOWN_SECONDS, GESTURE_STABLE_FRAMES, ONE_SHOT_HOLD_SECONDS,
    PINCH_STABLE_FRAMES, PINCH_HOLD_SECONDS, PINCH_COOLDOWN_SECONDS,
    SWIPE_COOLDOWN_SECONDS,
    POINTER_X_MIN, POINTER_X_MAX, POINTER_Y_MIN, POINTER_Y_MAX,
    POINTER_SMOOTH_MIN, POINTER_SMOOTH_MAX, POINTER_DEADZONE_PX, POINTER_FAST_PX
)

# Keep pyautogui failsafe on (move the mouse to a screen corner to abort).
# Gesture-driven cursor moves are kept 1px away from the edges (see _move_cursor)
# so they never trigger it by themselves.
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0  # Set to 0 to remove the default 50ms delay entirely

# Gestures that fire once per hold; the hand must change pose before they fire again
ONE_SHOT_GESTURES = ("fist", "open_palm", "peace", "pinch")


class GestureController:
    """
    Control the computer based on hand gestures.

    Mapping:
        fist        → Play/Pause media
        open_palm   → Mute/Unmute
        thumbs_up   → Volume up
        thumbs_down → Volume down
        peace       → Take a screenshot
        point       → (Mouse movement - handled separately)
        swipe_left  → Previous slide (Left key)
        swipe_right → Next slide (Right key)
    """

    def __init__(self):
        self._last_action_time = {}  # gesture → last_executed_time
        self.last_gesture = None     # Current stable gesture, for edge-triggering
        self._stable_since = 0.0     # When last_gesture became the stable gesture
        self._fired = False          # Whether last_gesture's one-shot action already ran
        # Debounce: a new gesture (or no gesture) must last GESTURE_STABLE_FRAMES
        # frames in a row before it replaces last_gesture
        self._candidate = None
        self._candidate_frames = 0
        self._volume_controller = None
        self._init_volume_control()

        # State for adaptive cursor smoothing (speed-adaptive EMA + deadzone)
        self.prev_x = None
        self.prev_y = None
        self._screen_size = pyautogui.size()

    def _init_volume_control(self):
        """Initialize pycaw for Windows volume control (safe in worker threads)."""
        try:
            from ctypes import cast, POINTER
            import comtypes
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            # Required when GestureController runs inside GUI's background thread
            comtypes.CoInitialize()

            devices = AudioUtilities.GetSpeakers()
            if hasattr(devices, "EndpointVolume"):
                # Newer pycaw returns an AudioDevice with an EndpointVolume property
                self._volume_controller = devices.EndpointVolume
            else:
                # Older pycaw uses Activate()
                interface = devices.Activate(
                    IAudioEndpointVolume._iid_, CLSCTX_ALL, None
                )
                self._volume_controller = cast(
                    interface, POINTER(IAudioEndpointVolume)
                )
            print("✓ Volume controller initialized")
        except Exception as e:
            print(f"⚠ Could not initialize volume controller: {e}")
            print("  Falling back to media keys.")
            self._volume_controller = None

    def _is_cooldown(self, gesture):
        """Check whether the gesture is still in its cooldown period."""
        # Cursor movement ('point') needs continuous updates (60 FPS), so NO cooldown
        if gesture == "point":
            return False

        now = time.time()
        # Share one cooldown key across swipe_left and swipe_right so bringing
        # your hand back to rest after swiping does not fire the opposite swipe.
        key = "_swipe" if gesture in ("swipe_left", "swipe_right") else gesture
        last_time = self._last_action_time.get(key, 0)

        # Volume repeats faster (0.3s); pinch clicks (0.35s); swipes (0.8s)
        if gesture in ["thumbs_up", "thumbs_down"]:
            cooldown_limit = 0.3
        elif gesture == "pinch":
            cooldown_limit = PINCH_COOLDOWN_SECONDS
        elif gesture in ("swipe_left", "swipe_right"):
            cooldown_limit = SWIPE_COOLDOWN_SECONDS
        else:
            cooldown_limit = COOLDOWN_SECONDS

        if now - last_time < cooldown_limit:
            return True
        self._last_action_time[key] = now
        return False

    def execute(self, gesture, extra_data=None):
        """
        Execute the action for the given gesture.

        Args:
            gesture: Gesture name (string)
            extra_data: Additional data (e.g. fingertip coordinates for 'point')

        Returns:
            Description of the action performed, or None if on cooldown
        """
        now = time.time()

        # Swipes are one-frame motion events from the predictor: act on them
        # right away (cooldown still applies). The swipe was made with the
        # current pose, so mark that pose as used: keeping the palm up after
        # a swipe must not mute.
        if gesture in ("swipe_left", "swipe_right"):
            self._fired = True
            if self._is_cooldown(gesture):
                return None
            return self._run_action(gesture, extra_data)

        # Debounce the CNN output: one or two frames of low confidence (None) or
        # a misread gesture must not reset the state, or a held one-shot gesture
        # would fire again after every flicker
        if gesture == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate = gesture
            self._candidate_frames = 1

        required_frames = (
            PINCH_STABLE_FRAMES
            if (self._candidate == "pinch" or self.last_gesture == "pinch")
            else GESTURE_STABLE_FRAMES
        )
        if self._candidate_frames < required_frames:
            # While transitioning from point → pinch, freeze cursor immediately
            # instead of letting the old 'point' state drag the cursor.
            if self.last_gesture == "point" and self._candidate == "pinch":
                return None
            gesture = self.last_gesture   # Not stable yet: keep the current state

        # A new stable gesture (or no gesture) starts a new hold
        if gesture != self.last_gesture:
            if gesture == "point":
                # Start smoothly from the actual current OS cursor position
                cur_x, cur_y = pyautogui.position()
                self.prev_x, self.prev_y = float(cur_x), float(cur_y)
            self.last_gesture = gesture
            self._stable_since = now
            self._fired = False

        # Hand lost or no gesture (stable)
        if not gesture:
            return None

        if gesture in ONE_SHOT_GESTURES:
            if self._fired:
                return None  # Already ran during this hold
            # Pinch clicks nearly immediately; other one-shot poses wait until
            # held long enough that they are not the start of a swipe.
            hold_seconds = PINCH_HOLD_SECONDS if gesture == "pinch" else ONE_SHOT_HOLD_SECONDS
            if now - self._stable_since < hold_seconds:
                return None
            # On cooldown: not marked as fired, so it runs as soon as the
            # cooldown ends if the pose is still held
            if self._is_cooldown(gesture):
                return None
            self._fired = True
            return self._run_action(gesture, extra_data)

        # Continuous gestures (point, thumbs_up, thumbs_down) repeat while held
        if self._is_cooldown(gesture):
            return None
        return self._run_action(gesture, extra_data)

    def _run_action(self, gesture, extra_data=None):
        """Call the action mapped to the gesture and return its description."""
        action_map = {
            "fist": self._play_pause,
            "open_palm": self._mute_unmute,
            "thumbs_up": self._volume_up,
            "thumbs_down": self._volume_down,
            "peace": self._screenshot,
            "point": self._move_cursor,
            "swipe_left": self._slide_previous,
            "swipe_right": self._slide_next,
            "pinch": self._left_click,
        }

        action_func = action_map.get(gesture)
        if action_func:
            return action_func(extra_data)
        return None

    # ==================== Actions ====================

    def _play_pause(self, _=None):
        """Play/Pause media."""
        pyautogui.press("playpause")
        return "▶⏸ Play/Pause"

    def _mute_unmute(self, _=None):
        """Mute/Unmute."""
        if self._volume_controller:
            try:
                muted = self._volume_controller.GetMute()
                self._volume_controller.SetMute(not muted, None)
                return "🔇 Mute" if not muted else "🔊 Unmute"
            except Exception:
                self._init_volume_control()
        pyautogui.press("volumemute")
        return "🔇 Toggle Mute"

    def _volume_up(self, _=None):
        """Increase volume by 5% (and unmute if currently muted)."""
        if self._volume_controller:
            try:
                if self._volume_controller.GetMute():
                    self._volume_controller.SetMute(0, None)
                current = self._volume_controller.GetMasterVolumeLevelScalar()
                new_vol = min(1.0, current + 0.05)
                self._volume_controller.SetMasterVolumeLevelScalar(new_vol, None)
                return f"🔊 Volume: {new_vol:.0%}"
            except Exception:
                self._init_volume_control()
        pyautogui.press("volumeup")
        return "🔊 Volume Up"

    def _volume_down(self, _=None):
        """Decrease volume by 5%."""
        if self._volume_controller:
            try:
                current = self._volume_controller.GetMasterVolumeLevelScalar()
                new_vol = max(0.0, current - 0.05)
                self._volume_controller.SetMasterVolumeLevelScalar(new_vol, None)
                return f"🔉 Volume: {new_vol:.0%}"
            except Exception:
                self._init_volume_control()
        pyautogui.press("volumedown")
        return "🔉 Volume Down"

    def _screenshot(self, _=None):
        """Take a screenshot."""
        pyautogui.hotkey("win", "shift", "s")  # Windows Snipping Tool
        return "📸 Screenshot"

    def _move_cursor(self, extra_data=None):
        """Move the cursor with speed-adaptive EMA smoothing and micro-jitter deadzone."""
        if extra_data and extra_data.get("freeze_cursor"):
            return None
        if extra_data and "x" in extra_data and "y" in extra_data:
            screen_w, screen_h = self._screen_size
            # Map the ergonomic pointer region inside the camera view to the full screen.
            active_w = max(1e-6, POINTER_X_MAX - POINTER_X_MIN)
            active_h = max(1e-6, POINTER_Y_MAX - POINTER_Y_MIN)

            # Compute the hand's relative position within the active region
            norm_x = (extra_data["x"] - POINTER_X_MIN) / active_w
            norm_y = (extra_data["y"] - POINTER_Y_MIN) / active_h

            # Clamp to [0, 1] so the cursor doesn't fly past the screen edges
            norm_x = max(0.0, min(1.0, norm_x))
            norm_y = max(0.0, min(1.0, norm_y))

            # Raw (amplified) coordinates
            raw_x = norm_x * screen_w
            raw_y = norm_y * screen_h

            # Initialize on the first movement
            if self.prev_x is None or self.prev_y is None:
                self.prev_x, self.prev_y = raw_x, raw_y

            dx = raw_x - self.prev_x
            dy = raw_y - self.prev_y
            dist = math.hypot(dx, dy)

            # Deadzone: ignore tiny landmark jitter so the cursor stays rock-steady when aiming
            if dist < POINTER_DEADZONE_PX:
                target_x = max(1, min(screen_w - 2, int(round(self.prev_x))))
                target_y = max(1, min(screen_h - 2, int(round(self.prev_y))))
                return f"🖱 Cursor → ({target_x}, {target_y})"

            # Adaptive EMA: smooth heavily on small/slow moves, respond fast on big moves
            speed_t = min(1.0, (dist - POINTER_DEADZONE_PX) / max(1.0, POINTER_FAST_PX - POINTER_DEADZONE_PX))
            alpha = POINTER_SMOOTH_MIN + (POINTER_SMOOTH_MAX - POINTER_SMOOTH_MIN) * speed_t

            smooth_x = self.prev_x + alpha * dx
            smooth_y = self.prev_y + alpha * dy

            # Update history
            self.prev_x, self.prev_y = smooth_x, smooth_y

            # Stay 1px inside the screen edges so gesture moves never land on a
            # failsafe corner; a real mouse moved into a corner still aborts.
            target_x = max(1, min(screen_w - 2, int(round(smooth_x))))
            target_y = max(1, min(screen_h - 2, int(round(smooth_y))))

            # Actually move the cursor (duration=0 to avoid pyautogui delay)
            pyautogui.moveTo(target_x, target_y, duration=0)
            return f"🖱 Cursor → ({target_x}, {target_y})"
        return None

    def _slide_previous(self, _=None):
        """Go to the previous slide (Left Arrow key)."""
        pyautogui.press("left")
        return "⬅ Previous slide"

    def _slide_next(self, _=None):
        """Go to the next slide (Right Arrow key)."""
        pyautogui.press("right")
        return "➡ Next slide"

    def _left_click(self, _=None):
        """Left mouse click."""
        pyautogui.click()
        return "🖱 Left Click"


if __name__ == "__main__":
    print("Test GestureController:")
    controller = GestureController()

    # Test each gesture
    for gesture in ["fist", "thumbs_up", "thumbs_down", "swipe_left", "swipe_right"]:
        result = controller.execute(gesture)
        print(f"  {gesture}: {result}")
        time.sleep(0.2)
