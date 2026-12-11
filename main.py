
import os
import sys
import time
import math
import glob
from collections import deque

import cv2
import mediapipe as mp
import psutil

import win32gui
import win32con
import win32process

from mediapipe.tasks import python
from mediapipe.tasks.python import vision









# =========================
# MODEL STORAGE + DOWNLOAD
# =========================

import threading
import tkinter as tk
from tkinter import messagebox
from urllib.request import urlretrieve


# Models are stored permanently in:
# %APPDATA%\\GestureLauncher\\models
appdata_dir = os.environ.get("APPDATA")
if not appdata_dir:
    appdata_dir = os.path.join(
        os.path.expanduser("~"),
        "AppData",
        "Roaming"
    )

app_folder = os.path.join(appdata_dir, "GestureLauncher")
models_dir = os.path.join(app_folder, "models")
os.makedirs(models_dir, exist_ok=True)

hand_model_path = os.path.join(
    models_dir,
    "hand_landmarker.task"
)

pose_model_path = os.path.join(
    models_dir,
    "pose_landmarker_lite.task"
)


hand_url = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

pose_url = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


class LoadingWindow:
    """Small animated loading window shown only when models are missing."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Gesture Launcher")
        self.root.geometry("320x190")
        self.root.resizable(False, False)
        self.root.configure(bg="#202124")

        # Center the window.
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() - 320) // 2
        y = (self.root.winfo_screenheight() - 190) // 2
        self.root.geometry(f"320x190+{x}+{y}")

        self.label = tk.Label(
            self.root,
            text="Завантаження",
            font=("Segoe UI", 17, "bold"),
            fg="white",
            bg="#202124"
        )
        self.label.pack(pady=(22, 8))

        self.canvas = tk.Canvas(
            self.root,
            width=48,
            height=48,
            bg="#202124",
            highlightthickness=0
        )
        self.canvas.pack()

        self.angle = 0
        self.arc = self.canvas.create_arc(
            7, 7, 41, 41,
            start=0,
            extent=270,
            style="arc",
            outline="#4da3ff",
            width=4
        )

        self.detail = tk.Label(
            self.root,
            text="Підготовка моделей...",
            font=("Segoe UI", 9),
            fg="#c7c7c7",
            bg="#202124"
        )
        self.detail.pack(pady=(8, 0))

        self.animate()

    def animate(self):
        self.angle = (self.angle + 12) % 360
        self.canvas.itemconfigure(
            self.arc,
            start=self.angle
        )
        self.root.after(25, self.animate)

    def set_status(self, text):
        self.root.after(
            0,
            lambda: self.detail.config(text=text)
        )

    def close(self):
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def download_model(path, url, display_name, loading_window):
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return

    loading_window.set_status(
        f"Завантаження: {display_name}"
    )

    temporary_path = path + ".download"

    try:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

        urlretrieve(url, temporary_path)

        if not os.path.isfile(temporary_path) or os.path.getsize(temporary_path) == 0:
            raise RuntimeError("Downloaded model is empty.")

        os.replace(temporary_path, path)

    except Exception:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
        raise


def ensure_models():
    missing_models = []

    if not os.path.isfile(hand_model_path) or os.path.getsize(hand_model_path) == 0:
        missing_models.append(
            (hand_model_path, hand_url, "Hand model")
        )

    if not os.path.isfile(pose_model_path) or os.path.getsize(pose_model_path) == 0:
        missing_models.append(
            (pose_model_path, pose_url, "Pose model")
        )

    # No loading window if both models are already present.
    if not missing_models:
        return

    loading_window = LoadingWindow()
    result = {"error": None}

    def worker():
        try:
            for path, url, name in missing_models:
                download_model(
                    path,
                    url,
                    name,
                    loading_window
                )
        except Exception as error:
            result["error"] = str(error)
        finally:
            loading_window.root.after(0, loading_window.close)

    threading.Thread(
        target=worker,
        daemon=True
    ).start()

    loading_window.run()

    if result["error"]:
        error_root = tk.Tk()
        error_root.withdraw()
        messagebox.showerror(
            "Помилка завантаження",
            "Не вдалося завантажити моделі.\n"
            "Перевір підключення до Інтернету та спробуй ще раз.\n\n"
            f"Деталі: {result['error']}"
        )
        error_root.destroy()
        raise SystemExit(1)


ensure_models()


# =========================
# MEDIAPIPE
# =========================

hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=hand_model_path
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=pose_model_path
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

hand_detector = vision.HandLandmarker.create_from_options(
    hand_options
)

pose_detector = vision.PoseLandmarker.create_from_options(
    pose_options
)


# =========================
# SETTINGS
# =========================

GESTURE_DELAY = 1.0

y_history = deque(maxlen=18)

last_gesture = None
last_activation_time = 0

timestamp_ms = 0


# =========================
# HAND CONNECTIONS
# =========================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# =========================
# MATH FUNCTIONS
# =========================

def dist(a, b):
    return math.hypot(
        a.x - b.x,
        a.y - b.y
    )


def get_angle(a, b, c):
    def vector(p1, p2):
        return (
            p2.x - p1.x,
            p2.y - p1.y,
            p2.z - p1.z
        )

    v1 = vector(b, a)
    v2 = vector(b, c)

    dot = sum(
        x * y for x, y in zip(v1, v2)
    )

    len1 = math.sqrt(
        sum(x * x for x in v1)
    )

    len2 = math.sqrt(
        sum(x * x for x in v2)
    )

    if len1 == 0 or len2 == 0:
        return 0

    cosine = dot / (len1 * len2)
    cosine = max(-1, min(1, cosine))

    return math.degrees(
        math.acos(cosine)
    )


# =========================
# GESTURE DETECTION
# =========================

def is_middle_finger(lm):
    middle_pip = get_angle(
        lm[9], lm[10], lm[11]
    )

    middle_dip = get_angle(
        lm[10], lm[11], lm[12]
    )

    index_pip = get_angle(
        lm[5], lm[6], lm[7]
    )

    ring_pip = get_angle(
        lm[13], lm[14], lm[15]
    )

    pinky_pip = get_angle(
        lm[17], lm[18], lm[19]
    )

    middle_straight = (
        middle_pip > 160 and
        middle_dip > 145
    )

    index_curled = index_pip < 145
    ring_curled = ring_pip < 145
    pinky_curled = pinky_pip < 145

    return (
        middle_straight and
        index_curled and
        ring_curled and
        pinky_curled
    )


def is_well_gesture(lm):
    palm_size = dist(lm[0], lm[9])

    if palm_size == 0:
        return False

    thumb_to_index = (
        dist(lm[4], lm[8]) / palm_size
    )

    thumb_to_middle = (
        dist(lm[4], lm[12]) / palm_size
    )

    index_curl = (
        dist(lm[8], lm[0]) / palm_size
    )

    middle_curl = (
        dist(lm[12], lm[0]) / palm_size
    )

    ring_formed = (
        thumb_to_index < 0.45 or
        thumb_to_middle < 0.45
    )

    fingers_rounded = (
        0.75 < index_curl < 1.55 and
        0.75 < middle_curl < 1.55
    )

    return ring_formed and fingers_rounded


def is_hand_raised(pose, w, h):
    if not pose:
        return False

    def get_point(index):
        p = pose[index]
        return (
            p.x * w,
            p.y * h
        )

    def distance(a, b):
        return math.hypot(
            a[0] - b[0],
            a[1] - b[1]
        )

    def check_arm(shoulder_id, elbow_id, wrist_id):
        shoulder = pose[shoulder_id]
        elbow = pose[elbow_id]
        wrist = pose[wrist_id]

        if min(
            shoulder.visibility,
            elbow.visibility,
            wrist.visibility
        ) < 0.5:
            return False

        s = get_point(shoulder_id)
        e = get_point(elbow_id)
        r = get_point(wrist_id)

        raised = (
            r[1] < e[1] - 10 and
            e[1] < s[1] - 5
        )

        vertical = (
            abs(r[0] - s[0]) <
            abs(r[1] - s[1]) * 0.55
        )

        a = (
            s[0] - e[0],
            s[1] - e[1]
        )

        b = (
            r[0] - e[0],
            r[1] - e[1]
        )

        denominator = (
            distance(s, e) *
            distance(r, e)
        )

        if denominator == 0:
            return False

        cosine = (
            a[0] * b[0] +
            a[1] * b[1]
        ) / denominator

        cosine = max(-1, min(1, cosine))

        angle = math.degrees(
            math.acos(cosine)
        )

        straight = angle > 145

        return raised and vertical and straight

    return (
        check_arm(11, 13, 15) or
        check_arm(12, 14, 16)
    )


# =========================
# WINDOW FOCUS
# =========================

def focus_app(process_names):
    found_windows = []

    process_names = [
        name.lower()
        for name in process_names
    ]

    def callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return

        _, pid = win32process.GetWindowThreadProcessId(hwnd)

        try:
            process = psutil.Process(pid)
            process_name = process.name().lower()

            if process_name in process_names:
                title = win32gui.GetWindowText(hwnd)

                if title.strip():
                    found_windows.append(hwnd)

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):
            pass

    win32gui.EnumWindows(callback, None)

    if not found_windows:
        return False

    hwnd = found_windows[0]

    try:
        win32gui.ShowWindow(
            hwnd,
            win32con.SW_RESTORE
        )

        win32gui.BringWindowToTop(hwnd)
        win32gui.SetForegroundWindow(hwnd)

        print("Application window focused!")

    except Exception as e:
        print(f"Could not focus window: {e}")

    # Окно найдено — второй экземпляр не запускаем
    return True


# =========================
# APPLICATION LAUNCHERS
# =========================

def launch_cs2():
    if focus_app(["cs2.exe"]):
        print("CS2 is already running. Focusing window...")
        return

    print("Launching CS2...")
    os.startfile("steam://rungameid/730")


def launch_discord():
    if focus_app(["Discord.exe"]):
        print("Discord is already running. Focusing window...")
        return

    print("Opening Discord...")
    os.startfile("discord://")


def launch_modrinth():
    if focus_app(["Modrinth App.exe"]):
        print("Modrinth is already running. Focusing window...")
        return True

    possible_paths = [
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Modrinth App",
            "Modrinth App.exe"
        ),

        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Programs",
            "Modrinth App",
            "Modrinth App.exe"
        ),

        os.path.join(
            os.environ.get("PROGRAMFILES", ""),
            "Modrinth App",
            "Modrinth App.exe"
        ),

        os.path.join(
            os.environ.get("PROGRAMFILES(X86)", ""),
            "Modrinth App",
            "Modrinth App.exe"
        )
    ]

    for path in possible_paths:
        if path and os.path.isfile(path):
            print("Opening Modrinth App...")
            os.startfile(path)
            return True

    start_menu_paths = [
        os.path.join(
            os.environ.get("APPDATA", ""),
            "Microsoft",
            "Windows",
            "Start Menu",
            "Programs"
        ),

        os.path.join(
            os.environ.get("PROGRAMDATA", ""),
            "Microsoft",
            "Windows",
            "Start Menu",
            "Programs"
        )
    ]

    for folder in start_menu_paths:
        if not folder or not os.path.isdir(folder):
            continue

        shortcuts = glob.glob(
            os.path.join(
                folder,
                "**",
                "*Modrinth*.lnk"
            ),
            recursive=True
        )

        if shortcuts:
            print("Opening Modrinth App shortcut...")
            os.startfile(shortcuts[0])
            return True

    print("ERROR: Modrinth App was not found!")
    return False


# =========================
# GESTURE ACTIVATION
# =========================

def can_activate(gesture_name):
    global last_gesture
    global last_activation_time

    current_time = time.monotonic()

    if gesture_name == last_gesture:
        return False

    if current_time - last_activation_time < GESTURE_DELAY:
        return False

    return True


def activate_gesture(gesture_name, launch_function):
    global last_gesture
    global last_activation_time

    if not can_activate(gesture_name):
        return False

    launch_function()

    last_gesture = gesture_name
    last_activation_time = time.monotonic()

    return True


# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera!")
    sys.exit(1)


print("Gesture recognition started!")
print("Press ESC to exit.")


# =========================
# MAIN LOOP
# =========================

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Camera frame error!")
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = max(
            timestamp_ms + 1,
            int(time.monotonic() * 1000)
        )

        hand_result = hand_detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        pose_result = pose_detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        status_text = "No gesture"
        status_color = (200, 200, 200)

        current_gesture = None

        # =========================
        # HAND DETECTION
        # =========================

        if hand_result.hand_landmarks:
            lm = hand_result.hand_landmarks[0]

            # Draw hand landmarks
            for point in lm:
                x = int(point.x * w)
                y = int(point.y * h)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

            for start, end in HAND_CONNECTIONS:
                p1 = (
                    int(lm[start].x * w),
                    int(lm[start].y * h)
                )

                p2 = (
                    int(lm[end].x * w),
                    int(lm[end].y * h)
                )

                cv2.line(
                    frame,
                    p1,
                    p2,
                    (255, 0, 0),
                    2
                )

            # Middle finger -> Modrinth
            if is_middle_finger(lm):
                current_gesture = "modrinth"

                status_text = "MIDDLE FINGER - MODRINTH"
                status_color = (0, 0, 255)

                y_history.clear()

                activate_gesture(
                    "modrinth",
                    launch_modrinth
                )

            # Well gesture -> CS2 after shaking
            elif is_well_gesture(lm):
                current_gesture = "cs2"

                status_text = "WELL - SHAKE!"
                status_color = (0, 255, 255)

                y_history.append(lm[0].y)

                if len(y_history) >= 10:
                    direction_changes = 0
                    previous_direction = 0

                    for i in range(1, len(y_history)):
                        diff = (
                            y_history[i] -
                            y_history[i - 1]
                        )

                        if abs(diff) <= 0.015:
                            continue

                        direction = (
                            1 if diff > 0 else -1
                        )

                        if (
                            previous_direction != 0 and
                            direction != previous_direction
                        ):
                            direction_changes += 1

                        previous_direction = direction

                    if direction_changes >= 4:
                        status_text = "SHAKE DETECTED!"

                        activate_gesture(
                            "cs2",
                            launch_cs2
                        )

            else:
                y_history.clear()

        else:
            y_history.clear()

        # =========================
        # POSE DETECTION
        # =========================

        if pose_result.pose_landmarks:
            pose = pose_result.pose_landmarks[0]

            if is_hand_raised(pose, w, h):
                current_gesture = "discord"

                status_text = "HAND RAISED - DISCORD"
                status_color = (255, 0, 255)

                y_history.clear()

                activate_gesture(
                    "discord",
                    launch_discord
                )

        # =========================
        # RESET
        # =========================

        if current_gesture is None:
            last_gesture = None

        # =========================
        # COOLDOWN DISPLAY
        # =========================

        remaining = (
            GESTURE_DELAY -
            (time.monotonic() - last_activation_time)
        )

        if remaining > 0:
            cooldown_text = f"Cooldown: {remaining:.1f}s"

            cv2.putText(
                frame,
                cooldown_text,
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

        # =========================
        # DISPLAY
        # =========================

        cv2.putText(
            frame,
            status_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        cv2.imshow(
            "Gesture Launcher",
            frame
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    hand_detector.close()
    pose_detector.close()

    print("Gesture recognition stopped!")

