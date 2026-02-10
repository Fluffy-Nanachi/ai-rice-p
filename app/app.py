import sys, cv2, time
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFileDialog,
    QDialog, QProgressBar
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt

from ai_model import predict_from_array
from analyzer import analyze
from history import save
from report import create
from music_player import play_once, play_loop, stop

# ---------------- CONFIG ----------------
ROOT = Path(__file__).parent
CAMERA_INDEX = 0
AI_INTERVAL = 1.5   # Pi optimized

MUSIC_DIR = ROOT / "music"
START_TUNE = MUSIC_DIR / "start.mp3"
SCAN_MUSIC = MUSIC_DIR / "scan.mp3"
FINISH_TUNE = MUSIC_DIR / "finish.mp3"


class App(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("🌾 AgriVision AI")
        self.showFullScreen()

        # Safe QSS loader (Fix Pi encoding crash)
        try:
            self.setStyleSheet(
                (ROOT / "ui/style.qss").read_text(encoding="utf-8")
            )
        except:
            pass

        # ---------- UI ----------
        self.title = QLabel("🌾 AgriVision AI")
        self.title.setObjectName("title")

        self.video = QLabel()
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setStyleSheet("background:black;border-radius:10px;")

        self.live_label = QLabel("Idle")
        self.field_label = QLabel("Farm Health: N/A")

        status_layout = QHBoxLayout()
        status_layout.addWidget(self.live_label)
        status_layout.addStretch()
        status_layout.addWidget(self.field_label)

        status_panel = QWidget()
        status_panel.setLayout(status_layout)

        # Buttons (Touch Friendly)
        self.start_btn = QPushButton("▶ Start Scan")
        self.stop_btn = QPushButton("⏹ Finish Scan")
        self.upload_btn = QPushButton("📁 Upload Media")
        self.exit_btn = QPushButton("❌ Exit")

        self.stop_btn.setEnabled(False)

        layout = QVBoxLayout()
        layout.addWidget(self.title)
        layout.addWidget(self.video, stretch=1)
        layout.addWidget(status_panel)
        layout.addWidget(self.start_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.upload_btn)
        layout.addWidget(self.exit_btn)

        self.setLayout(layout)

        # Signals
        self.start_btn.clicked.connect(self.start_scan)
        self.stop_btn.clicked.connect(self.stop_scan)
        self.upload_btn.clicked.connect(self.upload_files)
        self.exit_btn.clicked.connect(self.close)

        # Camera + timers
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.countdown_timer = QTimer()
        self.countdown_timer.timeout.connect(self.update_countdown)

        # State
        self.results = []
        self.last_ai_time = 0
        self.last_prediction = "—"
        self.countdown = 5
        self.loading = None

    # ===========================
    # START SCAN
    # ===========================
    def start_scan(self):
        self.results.clear()
        self.countdown = 5

        self.start_btn.setEnabled(False)

        play_once(str(START_TUNE))
        self.live_label.setText("Starting scan in 5…")
        self.countdown_timer.start(1000)

    def update_countdown(self):
        self.countdown -= 1
        if self.countdown > 0:
            self.live_label.setText(f"Starting scan in {self.countdown}…")
        else:
            self.countdown_timer.stop()
            self.begin_scan()

    # ===========================
    # BEGIN CAMERA
    # ===========================
    def begin_scan(self):

        self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            self.live_label.setText("Camera not detected!")
            self.start_btn.setEnabled(True)
            return

        # Lower resolution = faster Pi performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.last_ai_time = 0

        play_loop(str(SCAN_MUSIC))
        self.timer.start(40)

        self.live_label.setText("Scanning…")
        self.stop_btn.setEnabled(True)

    # ===========================
    # FRAME UPDATE
    # ===========================
    def update_frame(self):

        if not self.cap:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        now = time.time()

        if now - self.last_ai_time > AI_INTERVAL:
            disease, conf = predict_from_array(frame)
            self.last_prediction = f"{disease} ({conf*100:.1f}%)"
            self.results.append(disease)
            self.last_ai_time = now

        self.live_label.setText(f"Looking at: {self.last_prediction}")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape

        img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)

        pix = QPixmap.fromImage(img).scaled(
            self.video.size(),
            Qt.KeepAspectRatio,
            Qt.FastTransformation
        )

        self.video.setPixmap(pix)

    # ===========================
    # FINISH SCAN
    # ===========================
    def stop_scan(self):

        self.timer.stop()
        stop()
        play_once(str(FINISH_TUNE))

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

        if self.cap:
            self.cap.release()
            self.cap = None

        if not self.results:
            self.field_label.setText("Farm Health: No data")
            return

        summary = analyze(self.results)
        save(summary)
        create(summary)

        self.field_label.setText(
            f"Farm Health: {summary['farm_health']}% ({summary['status']})"
        )

    # ===========================
    # FILE UPLOAD
    # ===========================
    def upload_files(self):

        files, _ = QFileDialog.getOpenFileNames(
            self, "Upload Media", "", "Media (*.jpg *.png *.mp4)"
        )

        if not files:
            return

        self.show_upload_indicator(len(files))

        results = []
        processed = 0

        for f in files:

            QApplication.processEvents()

            if f.lower().endswith(".mp4"):
                cap = cv2.VideoCapture(f)

                i = 0
                while cap.isOpened():
                    r, frame = cap.read()
                    if not r:
                        break

                    if i % 30 == 0:
                        d, _ = predict_from_array(frame)
                        results.append(d)

                    i += 1

                cap.release()

            else:
                img = cv2.imread(f)
                if img is not None:
                    d, _ = predict_from_array(img)
                    results.append(d)

            processed += 1
            self.update_upload_progress(processed)

        self.hide_upload_indicator()

        if not results:
            self.field_label.setText("Farm Health: No valid data")
            return

        summary = analyze(results)
        save(summary)
        create(summary)

        self.field_label.setText(
            f"Farm Health: {summary['farm_health']}% ({summary['status']})"
        )

    # ===========================
    # UPLOAD LOADING SCREEN
    # ===========================
    def show_upload_indicator(self, total):

        self.loading = QDialog(self)
        self.loading.setModal(True)
        self.loading.setWindowFlags(Qt.FramelessWindowHint)
        self.loading.setStyleSheet("background: rgba(0,0,0,0.75);")

        layout = QVBoxLayout()

        label = QLabel("Uploading & Analyzing…")
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("color:white;font-size:20px;font-weight:bold;")

        self.progress_text = QLabel(f"0 / {total}")
        self.progress_text.setAlignment(Qt.AlignCenter)
        self.progress_text.setStyleSheet("color:white;")

        self.progress = QProgressBar()
        self.progress.setMaximum(total)

        layout.addStretch()
        layout.addWidget(label)
        layout.addWidget(self.progress_text)
        layout.addWidget(self.progress)
        layout.addStretch()

        self.loading.setLayout(layout)
        self.loading.setFixedSize(400, 200)
        self.loading.show()

    def update_upload_progress(self, value):
        self.progress.setValue(value)
        self.progress_text.setText(f"{value} processed")
        QApplication.processEvents()

    def hide_upload_indicator(self):
        if self.loading:
            self.loading.close()
            self.loading = None

    # ===========================
    # EXIT
    # ===========================
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()

    def closeEvent(self, event):
        stop()
        if self.cap:
            self.cap.release()
        event.accept()


# ---------------- RUN APP ----------------
app = QApplication(sys.argv)
window = App()
window.show()
sys.exit(app.exec_())
