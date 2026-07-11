"""
visual_safety_monitor.py  ─  Real-time visual safety monitor
═══════════════════════════════════════════════════════════════
UI overhaul vs v3:
  • Background changed to pure white / light airy theme.
  • Fonts globally increased by 20-30% for maximum legibility.
  • Color palette updated to highly saturated, vibrant variants.
  • OpenCV on-frame text scaled up with thicker strokes.
  • Translucent video HUD inverted to light mode.

Packages:
    pip install facenet-pytorch ultralytics mediapipe scikit-learn
                opencv-python PyQt5 joblib torch numpy
"""

import sys, os, cv2, joblib, torch, math, time, hashlib
import numpy as np
from datetime import datetime
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QSlider, QVBoxLayout, QHBoxLayout, QGridLayout,
    QScrollArea, QFrame, QSizePolicy,
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui  import QFont, QImage, QPixmap

from ultralytics            import YOLO
from facenet_pytorch        import InceptionResnetV1
from mediapipe.tasks        import python as mp_python
from mediapipe.tasks.python import vision
import mediapipe as mp
import urllib.request

# ── MediaPipe aliases ─────────────────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

# ── Config ────────────────────────────────────────────────────────────────────
# Resolve runtime assets from this file rather than the caller's working
# directory. Models and camera output remain intentionally untracked.
PROJECT_ROOT  = Path(__file__).resolve().parent
MODEL_DIR     = PROJECT_ROOT / 'models'
MODEL_PATH    = MODEL_DIR / 'face_svm.pkl'
YOLO_PATH     = MODEL_DIR / 'yolov8n-face.pt'
GESTURE_PATH  = MODEL_DIR / 'gesture_recognizer.task'
YOLO_URL      = ('https://github.com/akanametov/yolo-face/releases/download/'
                 '1.0.0/yolov8n-face.pt')
YOLO_SHA256   = 'd545bf1add5aa736a4febac4f4f9245a6d596cd0fe70d5d57989fe0cb9e626ca'
GESTURE_URL   = ('https://storage.googleapis.com/mediapipe-models/'
                 'gesture_recognizer/gesture_recognizer/float16/1/'
                 'gesture_recognizer.task')
GESTURE_SHA256 = '97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482'
CAP_W, CAP_H  = 640, 480
DEFAULT_CONF  = 0.55
CAPTURE_DIR   = PROJECT_ROOT / 'output' / 'captures'
RECORDING_DIR = PROJECT_ROOT / 'output' / 'recordings'
DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'


def download_verified(url, destination, expected_sha256):
    """Download a runtime model atomically and reject unexpected content."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.download')
    partial.unlink(missing_ok=True)
    digest = hashlib.sha256()

    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)

        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f'Checksum mismatch for {destination.name}: '
                f'expected {expected_sha256}, received {actual_sha256}'
            )
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

# ── Vibrant Light Palette ─────────────────────────────────────────────────────
C = {
    'bg'      : '#ffffff',       # Pure White background
    'panel'   : '#f8fafc',       # Soft, airy gray for panels
    'border'  : '#e2e8f0',       # Light borders
    'cyan'    : '#00a8e8',       # Vibrant Sky Blue
    'green'   : '#05c46b',       # Vibrant Emerald Green
    'amber'   : '#ff9f1c',       # Vibrant Tangerine
    'violet'  : '#9c88ff',       # Vibrant Amethyst
    'red'     : '#ff3f34',       # Vibrant Coral Red
    'text'    : '#1e272e',       # Dark Slate for high contrast text
    'muted'   : '#808e9b',       # Muted slate for secondary text
}

# ── Geometry helpers ──────────────────────────────────────────────────────────
def finger_angle(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def pt_dist(p1, p2, w, h):
    return math.hypot((p1.x - p2.x) * w, (p1.y - p2.y) * h)


# ══════════════════════════════════════════════════════════════════════════════
#  STYLESHEET (Light Mode & Larger Fonts)
# ══════════════════════════════════════════════════════════════════════════════
STYLE = f"""
/* ── Base ──────────────────────────────────────────────────────── */
QMainWindow, QWidget {{
    background: {C['bg']};
    color: {C['text']};
    font-family: Consolas, 'Courier New', monospace;
    font-size: 16px;
}}

/* ── Generic panel frame ────────────────────────────────────────── */
QFrame#panel {{
    background: {C['panel']};
    border: 2px solid {C['border']};
    border-left: 5px solid {C['cyan']};
    border-radius: 8px;
}}
QFrame#panel_green  {{ background: {C['panel']}; border: 2px solid {C['border']};
                       border-left: 5px solid {C['green']}; border-radius: 8px; }}
QFrame#panel_amber  {{ background: {C['panel']}; border: 2px solid {C['border']};
                       border-left: 5px solid {C['amber']}; border-radius: 8px; }}
QFrame#panel_violet {{ background: {C['panel']}; border: 2px solid {C['border']};
                       border-left: 5px solid {C['violet']}; border-radius: 8px; }}
QFrame#panel_red    {{ background: #fff0f0; border: 2px solid #ffcccc;
                       border-left: 5px solid {C['red']}; border-radius: 8px; }}

/* ── Section header strip ───────────────────────────────────────── */
QLabel#sec_cyan   {{ background: #e0f7fa; color: {C['cyan']};   border: none;
                     font-size: 15px; font-weight: bold; letter-spacing: 3px;
                     padding: 6px 12px; border-radius: 4px; }}
QLabel#sec_green  {{ background: #e6f9ec; color: {C['green']};  border: none;
                     font-size: 15px; font-weight: bold; letter-spacing: 3px;
                     padding: 6px 12px; border-radius: 4px; }}
QLabel#sec_amber  {{ background: #fff8e1; color: {C['amber']};  border: none;
                     font-size: 15px; font-weight: bold; letter-spacing: 3px;
                     padding: 6px 12px; border-radius: 4px; }}
QLabel#sec_violet {{ background: #f3e5f5; color: {C['violet']}; border: none;
                     font-size: 15px; font-weight: bold; letter-spacing: 3px;
                     padding: 6px 12px; border-radius: 4px; }}
QLabel#sec_log    {{ background: #f1f5f9; color: {C['muted']}; border: none;
                     font-size: 15px; font-weight: bold; letter-spacing: 3px;
                     padding: 6px 12px; border-radius: 4px; }}

/* ── Stat-card value & label ────────────────────────────────────── */
QLabel#val_cyan   {{ color: {C['cyan']};   font-size: 46px; font-weight: bold; }}
QLabel#val_green  {{ color: {C['green']};  font-size: 46px; font-weight: bold; }}
QLabel#val_amber  {{ color: {C['amber']};  font-size: 46px; font-weight: bold; }}
QLabel#card_label {{ color: {C['muted']};  font-size: 13px; letter-spacing: 2px; font-weight: bold; }}

/* ── Body labels ────────────────────────────────────────────────── */
QLabel#row_key    {{ color: {C['muted']}; font-size: 15px; font-weight: bold; }}
QLabel#row_val    {{ color: {C['text']};  font-size: 16px; font-weight: bold; }}
QLabel#led_label  {{ font-size: 16px; font-weight: bold; }}
QLabel#shortcut   {{ color: {C['amber']}; font-size: 14px; font-style: italic; font-weight: bold; }}
QLabel#conf_lbl   {{ color: {C['muted']}; font-size: 14px; font-weight: bold; }}

/* ── Title bar ──────────────────────────────────────────────────── */
QLabel#title      {{ color: {C['cyan']};  font-size: 22px; font-weight: bold;
                     letter-spacing: 6px; }}
QLabel#session    {{ color: {C['muted']}; font-size: 16px; font-weight: bold; }}
QLabel#dev_cpu    {{ color: {C['amber']}; font-size: 16px; font-weight: bold; }}
QLabel#dev_gpu    {{ color: {C['green']}; font-size: 16px; font-weight: bold; }}

/* ── Buttons ────────────────────────────────────────────────────── */
QPushButton {{
    background: #ffffff;
    color: {C['text']};
    border: 2px solid {C['border']};
    border-radius: 6px;
    padding: 10px 16px;
    font-family: Consolas;
    font-size: 15px;
    font-weight: bold;
    letter-spacing: 1px;
    min-height: 42px;
}}
QPushButton:hover   {{ background: #f1f5f9; border-color: #cbd5e1; }}
QPushButton:pressed {{ background: #e2e8f0; }}
QPushButton:disabled {{ color: #94a3b8; border-color: #e2e8f0; background: #f8fafc; }}

QPushButton#btn_start {{ color: {C['green']}; border-color: {C['green']}; background: #e6f9ec; }}
QPushButton#btn_start:hover {{ background: #c1f0d0; }}

QPushButton#btn_stop {{ color: {C['red']}; border-color: {C['red']}; background: #ffeded; }}
QPushButton#btn_stop:hover {{ background: #ffd6d6; }}

QPushButton#btn_capture  {{ color: {C['cyan']};   border-color: {C['cyan']}; background: #e0f7fa; }}
QPushButton#btn_capture:hover  {{ background: #b2ebf2; }}

QPushButton#btn_rec      {{ color: {C['text']}; }}
QPushButton#btn_rec_on   {{ color: white; border-color: {C['red']}; background: {C['red']}; }}

QPushButton#btn_reset    {{ color: {C['amber']}; border-color: {C['amber']}; background: #fff8e1; }}
QPushButton#btn_reset:hover {{ background: #ffecb3; }}

QPushButton#btn_full     {{ color: {C['violet']}; border-color: {C['violet']}; background: #f3e5f5; }}
QPushButton#btn_full:hover   {{ background: #e1bee7; }}

/* ── Confidence slider ──────────────────────────────────────────── */
QSlider::groove:horizontal {{
    height: 8px; background: #e2e8f0; border-radius: 4px;
}}
QSlider::sub-page:horizontal {{
    background: {C['cyan']};
    border-radius: 4px;
}}
QSlider::handle:horizontal {{
    background: #ffffff; border: 2px solid {C['cyan']}; border-radius: 9px;
    width: 18px; height: 18px; margin: -6px 0;
}}

/* ── Scroll / log area ──────────────────────────────────────────── */
QScrollArea          {{ border: none; background: transparent; }}
QScrollBar:vertical  {{
    background: #f1f5f9; width: 10px; border-radius: 5px;
}}
QScrollBar::handle:vertical {{
    background: #cbd5e1; border-radius: 5px; min-height: 30px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

/* ── Status bar ─────────────────────────────────────────────────── */
QStatusBar {{ background: #ffffff; color: {C['muted']}; font-size: 14px; font-weight: bold; border-top: 1px solid #e2e8f0; }}
"""


# ══════════════════════════════════════════════════════════════════════════════
#  Custom Widgets
# ══════════════════════════════════════════════════════════════════════════════
class StatCard(QFrame):
    def __init__(self, label: str, value: str = "—",
                 val_obj="val_cyan", parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(4)
        self._val = QLabel(value, objectName=val_obj)
        self._lbl = QLabel(label.upper(), objectName="card_label")
        lay.addWidget(self._val)
        lay.addWidget(self._lbl)

    def set_value(self, v):
        self._val.setText(str(v))


class LedLabel(QLabel):
    _COLS = {
        'ok'  : C['green'],
        'warn': C['amber'],
        'crit': C['red'],
        'info': C['cyan'],
        'off' : C['muted'],
    }

    def __init__(self, text="", state='off', parent=None):
        super().__init__(parent)
        self.setObjectName("led_label")
        self.setWordWrap(True)
        self.set(text, state)

    def set(self, text, state='ok'):
        c = self._COLS.get(state, '#888')
        self.setText(
            f"<font color='{c}' style='font-size:22px;'>●</font>"
            f"&nbsp;&nbsp;{text}"
        )
        self.setTextFormat(Qt.RichText)


class HSep(QFrame):
    def __init__(self, color=C['cyan'], opacity=0.3, parent=None):
        super().__init__(parent)
        self.setFixedHeight(2)
        r = int(int(color[1:3], 16))
        g = int(int(color[3:5], 16))
        b = int(int(color[5:7], 16))
        a = int(opacity * 255)
        self.setStyleSheet(f"background: rgba({r},{g},{b},{a});")


# ══════════════════════════════════════════════════════════════════════════════
#  Main Application
# ══════════════════════════════════════════════════════════════════════════════
class VisualSafetyMonitor(QMainWindow):

    # ─── Init ─────────────────────────────────────────────────────────────
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Visual Safety Monitor")
        self.setMinimumSize(1400, 850) # Increased min size for larger fonts

        # Runtime
        self.device        = torch.device(DEVICE)
        self.cap           = None
        self.timer         = QTimer(self)
        self.session_timer = QTimer(self)
        self.session_start = None
        self.frame_counter = 0
        self.cached_faces  = []
        self.conf_threshold= DEFAULT_CONF
        self._last_frame   = None

        # Safety metrics
        self.total_blinks       = 0
        self.eyes_closed        = False
        self.closed_frames      = 0
        self.DROWSY_THRESHOLD   = 60
        self.distracted_frames  = 0
        self.DISTRACT_THRESHOLD = 45
        self.smile_pct          = 0.0

        # Recording
        self.writer       = None
        self.is_recording = False

        # FPS
        self._fps_buf   = []
        self._last_tick = time.perf_counter()

        # Gesture debounce
        self._last_gesture     = ""
        self._gesture_cooldown = 0

        # Log dedup: name → last log time (seconds)
        self._last_log_time: dict = {}
        self.LOG_COOLDOWN = 30

        os.makedirs(MODEL_DIR,     exist_ok=True)
        os.makedirs(CAPTURE_DIR,   exist_ok=True)
        os.makedirs(RECORDING_DIR, exist_ok=True)

        self._setup_ui()
        self._load_models()

        self.timer.timeout.connect(self._update_frame)
        self.session_timer.timeout.connect(self._tick_session)

    # ─── UI Construction ──────────────────────────────────────────────────
    def _setup_ui(self):
        self.setStyleSheet(STYLE)
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(12)

        # ── Title bar ──────────────────────────────────────────────────
        hdr = QHBoxLayout()
        title = QLabel("◈  VIBRANT RECOGNITION HUD  ◈", objectName="title")
        self._session_lbl = QLabel("SESSION  00:00:00", objectName="session")
        dev_obj = 'dev_gpu' if DEVICE == 'cuda' else 'dev_cpu'
        dev_lbl = QLabel(f"[ {DEVICE.upper()} ]", objectName=dev_obj)
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self._session_lbl)
        hdr.addSpacing(30)
        hdr.addWidget(dev_lbl)
        root.addLayout(hdr)
        root.addWidget(HSep(C['border'], 1.0))

        # ── Content ────────────────────────────────────────────────────
        content = QHBoxLayout()
        content.setSpacing(16)
        root.addLayout(content, stretch=1)

        # ── VIDEO COLUMN ───────────────────────────────────────────────
        vcol = QVBoxLayout()
        vcol.setSpacing(12)
        content.addLayout(vcol, stretch=1)

        self._video_lbl = QLabel(alignment=Qt.AlignCenter)
        self._video_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._video_lbl.setStyleSheet(
            f"background:#e2e8f0;"
            f"border:4px solid {C['border']};"
            f"border-radius:8px;"
        )
        self._video_lbl.setText(
            f"<span style='color:#94a3b8;font-size:24px;letter-spacing:6px; font-weight:bold;'>"
            f"◈  FEED OFFLINE  ◈</span>"
        )
        self._video_lbl.setTextFormat(Qt.RichText)
        vcol.addWidget(self._video_lbl, stretch=1)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_start = QPushButton("▶  START",      objectName="btn_start")
        self._btn_stop  = QPushButton("■  STOP",       objectName="btn_stop")
        self._btn_shot  = QPushButton("⬤  CAPTURE",    objectName="btn_capture")
        self._btn_rec   = QPushButton("⏺  RECORD",     objectName="btn_rec")
        self._btn_reset = QPushButton("↺  RESET",      objectName="btn_reset")
        self._btn_full  = QPushButton("⛶  FULL",       objectName="btn_full")
        self._btn_stop.setEnabled(False)
        self._btn_shot.setEnabled(False)
        self._btn_rec.setEnabled(False)
        for b in (self._btn_start, self._btn_stop, self._btn_shot,
                  self._btn_rec, self._btn_reset, self._btn_full):
            btn_row.addWidget(b)
        vcol.addLayout(btn_row)

        # Confidence threshold
        thr_row = QHBoxLayout()
        thr_lbl = QLabel("CONF THRESHOLD", objectName="conf_lbl")
        self._thr_val = QLabel(f"{int(DEFAULT_CONF*100)}%")
        self._thr_val.setStyleSheet(
            f"color:{C['cyan']}; font-size:16px; font-weight:bold; min-width:38px;"
        )
        self._thr_slider = QSlider(Qt.Horizontal)
        self._thr_slider.setRange(30, 95)
        self._thr_slider.setValue(int(DEFAULT_CONF * 100))
        self._thr_slider.valueChanged.connect(self._on_thresh)
        thr_row.addWidget(thr_lbl)
        thr_row.addWidget(self._thr_slider)
        thr_row.addWidget(self._thr_val)
        vcol.addLayout(thr_row)

        # ── SIDEBAR ────────────────────────────────────────────────────
        side = QVBoxLayout()
        side.setSpacing(12)
        side.setContentsMargins(0, 0, 0, 0)
        content.addLayout(side)

        # Stat cards
        sc = QHBoxLayout()
        sc.setSpacing(8)
        self._card_fps    = StatCard("FPS",    "—",  val_obj="val_cyan")
        self._card_faces  = StatCard("FACES",  "0",  val_obj="val_green")
        self._card_blinks = StatCard("BLINKS", "0",  val_obj="val_amber")
        for c in (self._card_fps, self._card_faces, self._card_blinks):
            c.setFixedWidth(120)
            sc.addWidget(c)
        side.addLayout(sc)

        # — Identity panel —
        side.addWidget(QLabel("IDENTITY", objectName="sec_cyan"))
        self._id_frame = QFrame(objectName="panel")
        id_lay = QVBoxLayout(self._id_frame)
        id_lay.setContentsMargins(16, 14, 16, 14)
        id_lay.setSpacing(6)
        self._id_led  = LedLabel("NO FACE DETECTED", "off")
        self._id_conf = QLabel("Confidence:  —", objectName="conf_lbl")
        id_lay.addWidget(self._id_led)
        id_lay.addWidget(self._id_conf)
        side.addWidget(self._id_frame)

        # — Safety panel —
        side.addWidget(QLabel("SAFETY  ·  ATTENTION", objectName="sec_green"))
        self._safe_frame = QFrame(objectName="panel_green")
        sg = QGridLayout(self._safe_frame)
        sg.setContentsMargins(16, 14, 16, 14)
        sg.setSpacing(8)
        self._pose_val   = self._grid_row(sg, 0, "POSE",   "—")
        self._smile_val  = self._grid_row(sg, 1, "SMILE",  "0%")
        self._drowsy_val = self._grid_row(sg, 2, "DROWSY", "AWAKE")
        self._alert_led  = LedLabel("SYS: OPTIMAL", "ok")
        sg.addWidget(self._alert_led, 3, 0, 1, 2)
        side.addWidget(self._safe_frame)

        # — Gesture panel —
        side.addWidget(QLabel("GESTURE  ·  CONTROLS", objectName="sec_violet"))
        self._gest_frame = QFrame(objectName="panel_violet")
        gl = QVBoxLayout(self._gest_frame)
        gl.setContentsMargins(16, 14, 16, 14)
        gl.setSpacing(6)
        self._gest_led      = LedLabel("NO HAND DETECTED", "off")
        self._gest_info     = QLabel("Fingers:  —  |  Gesture: —",
                                     objectName="conf_lbl")
        self._gest_shortcut = QLabel("", objectName="shortcut")
        gl.addWidget(self._gest_led)
        gl.addWidget(self._gest_info)
        gl.addWidget(self._gest_shortcut)
        side.addWidget(self._gest_frame)

        # — Event log —
        side.addWidget(QLabel("EVENT LOG", objectName="sec_log"))
        log_outer = QFrame()
        log_outer.setObjectName("panel")
        log_outer.setStyleSheet(
            f"QFrame#panel {{ border-left: 5px solid {C['border']}; }}"
        )
        log_v = QVBoxLayout(log_outer)
        log_v.setContentsMargins(0, 0, 0, 0)
        log_scroll = QScrollArea()
        log_scroll.setWidgetResizable(True)
        log_scroll.setFixedHeight(200)
        log_container = QWidget()
        log_container.setStyleSheet("background:transparent;")
        self._log_lay = QVBoxLayout(log_container)
        self._log_lay.setContentsMargins(12, 10, 12, 10)
        self._log_lay.setSpacing(4)
        self._log_lay.addStretch()
        log_scroll.setWidget(log_container)
        log_v.addWidget(log_scroll)
        self._log_scroll = log_scroll
        side.addWidget(log_outer)
        side.addStretch()

        # Wire up
        self._btn_start.clicked.connect(self._start_camera)
        self._btn_stop.clicked.connect(self._stop_camera)
        self._btn_shot.clicked.connect(self._take_screenshot)
        self._btn_rec.clicked.connect(self._toggle_recording)
        self._btn_reset.clicked.connect(self._reset_stats)
        self._btn_full.clicked.connect(self._toggle_fullscreen)

        self.statusBar().showMessage(
            "  VIBRANT HUD READY  ·  LOADING MODELS…"
        )

    # ─── Widget helpers ───────────────────────────────────────────────────
    @staticmethod
    def _grid_row(grid, row, label, init):
        lbl = QLabel(label, objectName="row_key")
        val = QLabel(init,  objectName="row_val")
        grid.addWidget(lbl, row, 0)
        grid.addWidget(val, row, 1)
        return val

    # ─── Model loading ────────────────────────────────────────────────────
    def _load_models(self):
        self.statusBar().showMessage("  LOADING YOLOv8…")
        QApplication.processEvents()
        if not os.path.exists(YOLO_PATH):
            download_verified(YOLO_URL, YOLO_PATH, YOLO_SHA256)
        self.yolo_model = YOLO(str(YOLO_PATH))

        self.statusBar().showMessage("  LOADING FACENET & SVM…")
        QApplication.processEvents()
        self.resnet    = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        self.svm_model = (joblib.load(MODEL_PATH)
                          if os.path.exists(MODEL_PATH) else None)
        if not self.svm_model:
            self._log("WARN", "SVM not found — recognition disabled")

        self.statusBar().showMessage("  LOADING MEDIAPIPE…")
        QApplication.processEvents()
        if not os.path.exists(GESTURE_PATH):
            download_verified(GESTURE_URL, GESTURE_PATH, GESTURE_SHA256)
        opts = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(GESTURE_PATH)),
            running_mode=vision.RunningMode.IMAGE,
        )
        self.hand_recognizer = vision.GestureRecognizer.create_from_options(opts)
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
        )
        self._log("OK", "All models loaded successfully")
        self.statusBar().showMessage("  ALL MODELS READY  ·  PRESS  ▶ START")

    # ─── Camera lifecycle ─────────────────────────────────────────────────
    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAP_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
        self.session_start = time.time()
        self.timer.start(30)
        self.session_timer.start(1000)
        self._btn_start.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._btn_shot.setEnabled(True)
        self._btn_rec.setEnabled(True)
        self._log("FEED", "Camera started")
        self.statusBar().showMessage("  FEED ACTIVE  ·  ANALYSING…")

    def _stop_camera(self):
        self.timer.stop()
        self.session_timer.stop()
        if self.is_recording:
            self._toggle_recording()
        if self.cap:
            self.cap.release()
            self.cap = None
        self._video_lbl.setPixmap(QPixmap())
        self._video_lbl.setText(
            f"<span style='color:#94a3b8;font-size:24px;letter-spacing:6px; font-weight:bold;'>"
            f"◈  FEED OFFLINE  ◈</span>"
        )
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_shot.setEnabled(False)
        self._btn_rec.setEnabled(False)
        self._log("FEED", "Camera stopped")
        self.statusBar().showMessage("  FEED STOPPED")

    # ─── Slots ────────────────────────────────────────────────────────────
    def _tick_session(self):
        if self.session_start:
            e = int(time.time() - self.session_start)
            self._session_lbl.setText(
                f"SESSION  {e//3600:02d}:{(e%3600)//60:02d}:{e%60:02d}"
            )

    def _on_thresh(self, val):
        self.conf_threshold = val / 100.0
        self._thr_val.setText(f"{val}%")

    def _take_screenshot(self):
        if self._last_frame is None:
            return
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(CAPTURE_DIR, f"capture_{ts}.png")
        cv2.imwrite(str(path), cv2.cvtColor(self._last_frame, cv2.COLOR_RGB2BGR))
        self._log("CAPTURE", os.path.basename(path))
        self.statusBar().showMessage(f"  CAPTURED → {path}")

    def _toggle_recording(self):
        if not self.is_recording:
            ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
            path    = os.path.join(RECORDING_DIR, f"rec_{ts}.mp4")
            fourcc  = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(str(path), fourcc, 30, (CAP_W, CAP_H))
            self.is_recording = True
            self._btn_rec.setText("⏹  STOP REC")
            self._btn_rec.setObjectName("btn_rec_on")
            self._btn_rec.setStyleSheet(STYLE) # Refresh style
            self._log("REC", f"Recording → {os.path.basename(path)}")
        else:
            if self.writer:
                self.writer.release()
                self.writer = None
            self.is_recording = False
            self._btn_rec.setText("⏺  RECORD")
            self._btn_rec.setObjectName("btn_rec")
            self._btn_rec.setStyleSheet(STYLE) # Refresh style
            self._log("REC", "Recording saved")

    def _reset_stats(self):
        self.total_blinks = self.distracted_frames = self.frame_counter = 0
        self.closed_frames = 0
        self.smile_pct    = 0.0
        self._fps_buf     = []
        self._last_log_time.clear()
        self._card_blinks.set_value(0)
        self._card_fps.set_value("—")
        self._card_faces.set_value(0)
        for i in reversed(range(self._log_lay.count() - 1)):
            w = self._log_lay.itemAt(i).widget()
            if w:
                w.deleteLater()
        self._log("SYSTEM", "Stats reset")

    def _toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F11:
            self._toggle_fullscreen()
        elif e.key() == Qt.Key_Escape and self.isFullScreen():
            self.showNormal()

    # ─── Event log ────────────────────────────────────────────────────────
    def _log(self, tag, msg, dedupe_key=None):
        if dedupe_key:
            now = time.time()
            if now - self._last_log_time.get(dedupe_key, 0) < self.LOG_COOLDOWN:
                return
            self._last_log_time[dedupe_key] = now

        ts = datetime.now().strftime("%H:%M:%S")
        tag_col = {
            'OK'     : C['green'],  'WARN': C['amber'],
            'CRIT'   : C['red'],    'ID'  : C['cyan'],
            'CAPTURE': C['violet'], 'REC' : C['red'],
            'FEED'   : C['muted'],  'SYSTEM': C['muted'],
        }.get(tag, C['muted'])

        html = (f"<span style='color:{C['muted']}'>{ts}</span>&nbsp;&nbsp;"
                f"<span style='color:{tag_col};font-weight:bold'>[{tag}]</span>"
                f"&nbsp;&nbsp;"
                f"<span style='color:{C['text']}'>{msg}</span>")
        lbl = QLabel(html)
        lbl.setTextFormat(Qt.RichText)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("font-size:14px; padding:2px 0;")
        self._log_lay.insertWidget(self._log_lay.count() - 1, lbl)
        QApplication.processEvents()
        self._log_scroll.verticalScrollBar().setValue(
            self._log_scroll.verticalScrollBar().maximum()
        )

    # ─── Main frame loop ──────────────────────────────────────────────────
    def _update_frame(self):
        if not self.cap:
            return
        ret, frame = self.cap.read()
        if not ret:
            return

        self.frame_counter += 1
        frame   = cv2.flip(frame, 1)
        display = frame.copy()
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # FPS
        now = time.perf_counter()
        fps = 1.0 / max(now - self._last_tick, 1e-9)
        self._last_tick = now
        self._fps_buf.append(fps)
        if len(self._fps_buf) > 20:
            self._fps_buf.pop(0)
        avg_fps = sum(self._fps_buf) / len(self._fps_buf)
        self._card_fps.set_value(f"{avg_fps:.0f}")

        # Top HUD strip (Bright transparent for light theme)
        ov = display.copy()
        cv2.rectangle(ov, (0, 0), (CAP_W, 65), (255, 255, 255), -1)
        cv2.addWeighted(ov, 0.85, display, 0.15, 0, display)

        # HUD text on frame (Larger and bolder)
        cv2.putText(display, f"FPS {avg_fps:.0f}", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (180, 50, 0), 2, cv2.LINE_AA)
        cv2.putText(display, datetime.now().strftime("%H:%M:%S"),
                    (CAP_W - 110, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (180, 50, 0), 2, cv2.LINE_AA)

        if self.is_recording:
            cv2.circle(display, (CAP_W - 25, 55), 8, (52, 63, 255), -1) # BGR Red
            cv2.putText(display, "REC", (CAP_W - 75, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (52, 63, 255), 2, cv2.LINE_AA)

        # Run AI modules
        self._module_identity(frame, display)
        self._module_safety(rgb, display)
        self._module_gesture(rgb, display)

        self._last_frame = np.ascontiguousarray(rgb)

        if self.is_recording and self.writer:
            self.writer.write(frame)

        # Render
        h, w, ch = display.shape
        out = np.ascontiguousarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
        qimg = QImage(out.data, w, h, ch * w, QImage.Format_RGB888)
        self._video_lbl.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self._video_lbl.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    # ─── Module 1: Identity ───────────────────────────────────────────────
    def _module_identity(self, frame, display):
        if self.frame_counter % 8 == 0:
            new_faces = []
            if self.yolo_model and self.svm_model:
                for r in self.yolo_model(frame, verbose=False):
                    for box in r.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(int, box)
                        crop = frame[max(0,y1):y2, max(0,x1):x2]
                        if crop.size > 0:
                            name, conf = self._recognize_face(crop)
                            if conf >= self.conf_threshold * 100:
                                new_faces.append((x1, y1, x2, y2, name, conf))
                                self._log("ID", f"{name}  {conf:.0f}%",
                                          dedupe_key=f"id_{name}")
            self.cached_faces = new_faces

        self._card_faces.set_value(len(self.cached_faces))

        if not self.cached_faces:
            self._id_led.set("NO FACE DETECTED", "off")
            self._id_conf.setText("Confidence:  —")
        else:
            _, _, _, _, name, conf = self.cached_faces[0]
            self._id_led.set(f"{name}  ({conf:.0f}%)", "ok")
            self._id_conf.setText(f"Confidence:  {conf:.1f}%")

        for (x1, y1, x2, y2, name, conf) in self.cached_faces:
            col = (232, 168, 0) # BGR vibrant Cyan/Sky
            self._draw_hud_box(display, x1, y1, x2, y2, col, length=30, thickness=3)
            label = f"{name.upper()} {conf:.0f}%"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2
            )
            cv2.rectangle(display, (x1, y1 - th - 16), (x1 + tw + 16, y1), col, -1)
            cv2.putText(display, label, (x1 + 8, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 0), 2, cv2.LINE_AA)

    # ─── Module 2: Safety / Attention ─────────────────────────────────────
    def _module_safety(self, rgb, display):
        h, w, _ = display.shape
        mesh = self.face_mesh.process(rgb)
        alert, alert_state = "SYS: OPTIMAL", "ok"
        pose_status = "FORWARD"

        if mesh.multi_face_landmarks:
            pts = mesh.multi_face_landmarks[0].landmark

            # Blink
            le = pt_dist(pts[159], pts[145], w, h)
            re = pt_dist(pts[386], pts[374], w, h)
            if le < 4.5 and re < 4.5:
                if not self.eyes_closed:
                    self.eyes_closed = True
                self.closed_frames += 1
            else:
                if self.eyes_closed:
                    self.total_blinks += 1
                    self.eyes_closed  = False
                self.closed_frames = 0
            self._card_blinks.set_value(self.total_blinks)

            # Head pose
            ratio = ((pts[1].x - pts[234].x) /
                     (pts[454].x - pts[234].x + 1e-6))
            if ratio < 0.35:
                self.distracted_frames += 1
                pose_status = "RIGHT ▶"
            elif ratio > 0.65:
                self.distracted_frames += 1
                pose_status = "◀ LEFT"
            else:
                self.distracted_frames = 0

            # Smile
            mw = pt_dist(pts[61], pts[291], w, h)
            fw = pt_dist(pts[234], pts[454], w, h)
            self.smile_pct = float(
                np.clip(((mw / fw - 0.30) / 0.15) * 100, 0, 100)
            )

            # Alerts
            if self.closed_frames > self.DROWSY_THRESHOLD:
                alert, alert_state = "ALERT: DROWSINESS", "crit"
                ov2 = display.copy()
                cv2.rectangle(ov2, (0, 0), (w, h), (52, 63, 255), -1) # BGR vibrant Red
                cv2.addWeighted(ov2, 0.25, display, 0.75, 0, display)
                cv2.putText(display, "!  DROWSINESS DETECTED  !",
                            (w//2 - 210, h//2),
                            cv2.FONT_HERSHEY_DUPLEX, 1.0,
                            (255, 255, 255), 3, cv2.LINE_AA)
                self._log("CRIT", "Drowsiness alert", dedupe_key="drowsy")
            elif self.distracted_frames > self.DISTRACT_THRESHOLD:
                alert, alert_state = "WARN: DISTRACTION", "warn"

        # On-frame text (Larger)
        cv2.putText(display, f"POSE: {pose_status}", (12, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (46, 39, 30), 2, cv2.LINE_AA)
        cv2.putText(
            display,
            f"BLINKS: {self.total_blinks}   SMILE: {int(self.smile_pct)}%",
            (210, 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (107, 196, 5), 2, cv2.LINE_AA,
        )

        # Sidebar update
        self._pose_val.setText(pose_status)
        self._smile_val.setText(f"{int(self.smile_pct)}%")
        drowsy_col = C['red'] if self.closed_frames > self.DROWSY_THRESHOLD else C['green']
        drowsy_txt = "DROWSY" if self.closed_frames > self.DROWSY_THRESHOLD else "AWAKE"
        self._drowsy_val.setText(
            f"<font color='{drowsy_col}'>{drowsy_txt}</font>"
        )
        self._drowsy_val.setTextFormat(Qt.RichText)
        self._alert_led.set(alert, alert_state)

        # Colour-code the safety panel border by state
        border = {
            'ok'  : C['green'],
            'warn': C['amber'],
            'crit': C['red'],
        }.get(alert_state, C['green'])
        self._safe_frame.setStyleSheet(
            f"QFrame {{ background:{C['panel']}; border:2px solid {C['border']};"
            f"border-left:5px solid {border}; border-radius:8px; }}"
        )

    # ─── Module 3: Gesture ────────────────────────────────────────────────
    def _module_gesture(self, rgb, display):
        h, w, _ = display.shape
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.hand_recognizer.recognize(mp_img)

        gesture_label = ""
        if result.gestures and len(result.gestures[0]) > 0:
            best_gesture = result.gestures[0][0]
            if best_gesture.score > 0.5 and best_gesture.category_name != "None":
                gesture_label = best_gesture.category_name

        self._gesture_cooldown = max(0, self._gesture_cooldown - 1)
        shortcut_msg = ""
        if gesture_label and gesture_label != self._last_gesture:
            self._last_gesture = gesture_label
            if self._gesture_cooldown == 0:
                if gesture_label == "Thumb_Up":
                    self._take_screenshot()
                    shortcut_msg = "👍  →  CAPTURE TRIGGERED"
                    self._gesture_cooldown = 30
                elif gesture_label == "Victory":
                    self._toggle_recording()
                    shortcut_msg = "✌  →  REC TOGGLED"
                    self._gesture_cooldown = 30
        elif not gesture_label:
            self._last_gesture = ""

        finger_count = 0
        if result.hand_landmarks:
            for lm in result.hand_landmarks:
                for c in HAND_CONNECTIONS:
                    p1 = (int(lm[c[0]].x*w), int(lm[c[0]].y*h))
                    p2 = (int(lm[c[1]].x*w), int(lm[c[1]].y*h))
                    cv2.line(display, p1, p2, (255, 136, 156), 2, cv2.LINE_AA) # Vibrant Violet BGR
                tips = {4, 8, 12, 16, 20}
                for i, lmk in enumerate(lm):
                    r = 6 if i in tips else 4
                    cv2.circle(display,
                               (int(lmk.x*w), int(lmk.y*h)),
                               r, (255, 255, 255), -1)

                if finger_angle(lm[0], lm[5],  lm[8])  > 140: finger_count += 1
                if finger_angle(lm[0], lm[9],  lm[12]) > 140: finger_count += 1
                if finger_angle(lm[0], lm[13], lm[16]) > 140: finger_count += 1
                if finger_angle(lm[0], lm[17], lm[20]) > 140: finger_count += 1

                thumb_tip_dist = pt_dist(lm[4], lm[17], w, h)
                thumb_base_dist = pt_dist(lm[2], lm[17], w, h)
                if thumb_tip_dist > (thumb_base_dist * 1.3):
                    finger_count += 1

                wx = int(lm[0].x * w)
                wy = max(int(lm[0].y * h) - 25, 25)

                # Finger Count Text (Larger)
                cv2.putText(display, f"FINGERS: {finger_count}",
                            (wx, wy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.70, (255, 136, 156), 2, cv2.LINE_AA)
                if gesture_label:
                    cv2.putText(display, gesture_label.upper(),
                                (wx, max(wy - 26, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                (28, 159, 255), 2, cv2.LINE_AA) # Amber BGR

            self._gest_led.set("HAND DETECTED", "ok")
            self._gest_info.setText(
                f"Fingers: {finger_count}  |  {gesture_label or '—'}"
            )
            self._gest_shortcut.setText(shortcut_msg)
        else:
            self._gest_led.set("NO HAND DETECTED", "off")
            self._gest_info.setText("Fingers:  —  |  Gesture: —")
            self._gest_shortcut.setText("")

    # ─── Face recognition ─────────────────────────────────────────────────
    def _recognize_face(self, crop):
        try:
            rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            img  = cv2.resize(rgb, (160, 160)).astype(np.float32)
            img  = (img - 127.5) / 128.0        # FaceNet expects [-1, 1]
            t    = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.no_grad():
                emb = self.resnet(t).squeeze(0).cpu().numpy().reshape(1, -1)
            probs = self.svm_model.predict_proba(emb)[0]
            idx   = int(np.argmax(probs))
            return self.svm_model.classes_[idx], float(probs[idx]) * 100
        except Exception:
            return "ERR", 0.0

    # ─── HUD corner box ───────────────────────────────────────────────────
    @staticmethod
    def _draw_hud_box(frame, x1, y1, x2, y2, color, length=24, thickness=2):
        for sx, sy, dx, dy in (
            (x1, y1, +1, +1), (x2, y1, -1, +1),
            (x1, y2, +1, -1), (x2, y2, -1, -1),
        ):
            cv2.line(frame, (sx, sy), (sx + dx*length, sy),
                     color, thickness, cv2.LINE_AA)
            cv2.line(frame, (sx, sy), (sx, sy + dy*length),
                     color, thickness, cv2.LINE_AA)

    # ─── Close ────────────────────────────────────────────────────────────
    def closeEvent(self, event):
        self._stop_camera()
        try:
            self.hand_recognizer.close()
            self.face_mesh.close()
        except Exception:
            pass
        event.accept()


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    win = VisualSafetyMonitor()
    win.show()
    sys.exit(app.exec_())
