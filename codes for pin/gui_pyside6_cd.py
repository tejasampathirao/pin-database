# inspection_gui.py
import sys
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QLineEdit, QFileDialog, QSizePolicy, QFrame, QSpacerItem
)
from PySide6.QtCore import Qt, QTimer, QDateTime
from PySide6.QtGui import QImage, QPixmap, QFont


class InspectionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Inspection GUI - Teja")
        self.setMinimumSize(1000, 600)

        # === State ===
        self.cap = None
        self.current_frame = None
        self.media_playing = False
        self.pass_count = 0
        self.fail_count = 0

        # === Central widget + layout ===
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- LEFT column ---
        left_col = QVBoxLayout()
        main_layout.addLayout(left_col, 1)

        # IP camera input & buttons
        ip_row = QHBoxLayout()
        self.ip_input = QLineEdit()
        self.ip_input.setPlaceholderText("rtsp://admin:idt12345@192.168.0.160:554/cam/realmonitor?channel=1&subtype=0")

        self.connect_btn = QPushButton("Connect Stream")
        self.connect_btn.clicked.connect(self.connect_stream)

        self.stop_btn = QPushButton("Stop Stream")  # NEW
        self.stop_btn.clicked.connect(self.stop_capture)  # NEW

        self.upload_btn = QPushButton("Upload Image/Video")
        self.upload_btn.clicked.connect(self.upload_media)

        ip_row.addWidget(self.ip_input)
        ip_row.addWidget(self.connect_btn)
        ip_row.addWidget(self.stop_btn)  # NEW
        ip_row.addWidget(self.upload_btn)
        left_col.addLayout(ip_row)

        # Original feed label
        self.orig_label = QLabel("Original\n(no feed)")
        self.orig_label.setFrameStyle(QFrame.Panel | QFrame.Sunken)
        self.orig_label.setAlignment(Qt.AlignCenter)
        self.orig_label.setFixedSize(550, 400)  # FIXED size
        left_col.addWidget(self.orig_label)

        # Bottom-left pass/fail row
        bottom_left_row = QHBoxLayout()
        self.pass_btn = QPushButton("Pass")
        self.pass_btn.clicked.connect(self.on_pass)
        self.fail_btn = QPushButton("Fail")
        self.fail_btn.clicked.connect(self.on_fail)

        self.pass_label = QLabel("Pass: 0")
        self.fail_label = QLabel("Fail: 0")

        bottom_left_row.addWidget(self.pass_btn)
        bottom_left_row.addWidget(self.fail_btn)
        bottom_left_row.addWidget(self.pass_label)
        bottom_left_row.addWidget(self.fail_label)
        left_col.addLayout(bottom_left_row)

        # --- RIGHT column ---
        right_col = QVBoxLayout()
        main_layout.addLayout(right_col, 1)

        # Top-right: date/time + detect button
        top_right = QHBoxLayout()
        top_right.addItem(QSpacerItem(10, 10, QSizePolicy.Expanding, QSizePolicy.Minimum))

        top_right_v = QVBoxLayout()
        self.datetime_label = QLabel()
        font = QFont()
        font.setPointSize(9)
        self.datetime_label.setFont(font)
        self.datetime_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.datetime_label.setFixedHeight(20)

        self.detect_btn = QPushButton("Detect")
        self.detect_btn.setFixedWidth(100)
        self.detect_btn.clicked.connect(self.on_detect)

        top_right_v.addWidget(self.datetime_label)
        top_right_v.addWidget(self.detect_btn)
        top_right.addLayout(top_right_v)
        right_col.addLayout(top_right)

        # Detected feed label
        self.detected_label = QLabel("Detected\n(no result)")
        self.detected_label.setFrameStyle(QFrame.Panel | QFrame.Raised)
        self.detected_label.setAlignment(Qt.AlignCenter)
        self.detected_label.setFixedSize(550, 400)  # FIXED size
        right_col.addWidget(self.detected_label, 8)

        # Right-bottom placeholder
        top_right = QLabel("")
        top_right.setFixedHeight(40)
        right_col.addWidget(top_right)

        # === Timers ===
        self.frame_timer = QTimer()
        self.frame_timer.setInterval(30)
        self.frame_timer.timeout.connect(self.grab_frame)

        self.clock_timer = QTimer()
        self.clock_timer.setInterval(1000)
        self.clock_timer.timeout.connect(self.update_datetime)
        self.clock_timer.start()
        self.update_datetime()

        self.playing_video_file = False

    # === Date & time updater ===
    def update_datetime(self):
        now = QDateTime.currentDateTime()
        self.datetime_label.setText(now.toString("yyyy-MM-dd  hh:mm:ss"))

    # === Connect to IP camera or webcam ===
    def connect_stream(self):
        url = self.ip_input.text().strip()
        source = 0 if url == "" else url

        if self.cap is not None:
            self.stop_capture()

        self.cap = cv2.VideoCapture(source)
        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            self.cap = None
            self.orig_label.setText("Failed to open stream.\nTry webcam or upload a file.")
            return

        self.current_frame = frame
        self.playing_video_file = False
        self.frame_timer.start()
        self.media_playing = True

    # === Upload image or video ===
    def upload_media(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image or video", "",
            "Images (*.png *.jpg *.jpeg);;Videos (*.mp4 *.avi *.mov);;All Files (*)"
        )
        if not path:
            return

        ext = path.split('.')[-1].lower()
        if ext in ("png", "jpg", "jpeg", "bmp"):
            img = cv2.imread(path)
            if img is None:
                self.orig_label.setText("Failed to load image.")
                return
            self.stop_capture()
            self.current_frame = img
            self.show_frame_on_label(img, self.orig_label)
            self.media_playing = False
            self.playing_video_file = False
        else:
            self.stop_capture()
            self.cap = cv2.VideoCapture(path)
            ok, frame = self.cap.read()
            if not ok:
                self.cap.release()
                self.cap = None
                self.orig_label.setText("Failed to open video file.")
                return
            self.current_frame = frame
            self.playing_video_file = True
            self.frame_timer.start()
            self.media_playing = True

    # === Stop capture ===
    def stop_capture(self):
        if self.frame_timer.isActive():
            self.frame_timer.stop()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.media_playing = False
        self.playing_video_file = False
        self.orig_label.setText("Stream stopped.")

    # === Grab frame ===
    def grab_frame(self):
        if self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            if self.playing_video_file:
                try:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                except Exception:
                    pass
                return
            self.frame_timer.stop()
            self.cap.release()
            self.cap = None
            self.orig_label.setText("Stream ended.")
            return

        self.current_frame = frame
        self.show_frame_on_label(frame, self.orig_label)

    # === Show frame ===
    def show_frame_on_label(self, bgr_frame, label_widget):
        try:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        except Exception:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_GRAY2RGB)

        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qt_image)
        scaled = pix.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label_widget.setPixmap(scaled)

    # === Detect ===
    def on_detect(self):
        if self.current_frame is None:
            self.detected_label.setText("No frame to detect.")
            return

    # Copy original color frame
        out = self.current_frame.copy()

    # Example detection: simple Canny edges just to get contours
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

    # find contours and draw bounding boxes on the color copy
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 200:  # ignore small noise
                continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)  # green box

    # Display in QLabel — now it keeps original colors!
        h, w, ch = out.shape
        bytes_per_line = ch * w
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.detected_label.setPixmap(QPixmap.fromImage(qimg).scaled(
        self.detected_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))





    # === Pass/Fail ===
    def on_pass(self):
        self.pass_count += 1
        self.pass_label.setText(f"Pass: {self.pass_count}")

    def on_fail(self):
        self.fail_count += 1
        self.fail_label.setText(f"Fail: {self.fail_count}")

    # === Clean up on close ===
    def closeEvent(self, event):
        self.stop_capture()
        return super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = InspectionGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
