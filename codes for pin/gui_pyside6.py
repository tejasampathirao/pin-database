# inspection_gui.py
import sys
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QLineEdit, QFileDialog, QSizePolicy, QFrame, QSpacerItem
)
from PySide6.QtCore import Qt, QTimer, QSize, QDateTime
from PySide6.QtGui import QImage, QPixmap, QFont


class InspectionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Inspection GUI - Teja")
        self.setMinimumSize(1000, 600)

        # === State ===
        self.cap = None                    # cv2.VideoCapture for camera/stream
        self.current_frame = None          # latest BGR frame (numpy)
        self.media_playing = False         # True if camera/video running
        self.pass_count = 0
        self.fail_count = 0

        # === Central widget + layout ===
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- LEFT column (controls + original display) ---
        left_col = QVBoxLayout()
        main_layout.addLayout(left_col, 1)

        # IP camera input & Upload button row
        ip_row = QHBoxLayout()
        self.ip_input = QLineEdit()
        self.ip_input.setPlaceholderText("Enter IP camera URL (rtsp/http) or leave empty for webcam")
        self.connect_btn = QPushButton("Connect Stream")
        self.connect_btn.clicked.connect(self.connect_stream)
        self.upload_btn = QPushButton("Upload Image/Video")
        self.upload_btn.clicked.connect(self.upload_media)

        ip_row.addWidget(self.ip_input)
        ip_row.addWidget(self.connect_btn)
        ip_row.addWidget(self.upload_btn)
        left_col.addLayout(ip_row)

        # Original feed label (left-middle)
        self.orig_label = QLabel("Original\n(no feed)")
        self.orig_label.setFrameStyle(QFrame.Panel | QFrame.Sunken)
        self.orig_label.setAlignment(Qt.AlignCenter)
        self.orig_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_col.addWidget(self.orig_label, 7)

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

        # --- RIGHT column (top date/time + detect + detected display) ---
        right_col = QVBoxLayout()
        main_layout.addLayout(right_col, 1)

        # Top-right: small date/time and detect button
        top_right = QHBoxLayout()
        # spacer to push date/time to the right
        top_right.addItem(QSpacerItem(5, 5, QSizePolicy.Expanding, QSizePolicy.Minimum))

        top_right_v = QVBoxLayout()
        self.datetime_label = QLabel()
        font = QFont()
        font.setPointSize(9)
        self.datetime_label.setFont(font)
        self.datetime_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # small size
        self.datetime_label.setFixedHeight(20)

        self.detect_btn = QPushButton("Detect")
        self.detect_btn.setFixedWidth(100)
        self.detect_btn.clicked.connect(self.on_detect)

        top_right_v.addWidget(self.datetime_label)
        top_right_v.addWidget(self.detect_btn)
        top_right.addLayout(top_right_v)
        right_col.addLayout(top_right)

        # Detected display (right-middle)
        self.detected_label = QLabel("Detected\n(no result)")
        self.detected_label.setFrameStyle(QFrame.Panel | QFrame.Sunken)
        self.detected_label.setAlignment(Qt.AlignCenter)
        self.detected_label.setFixedSize(480, 360)
        right_col.addWidget(self.detected_label, 8)

        # Right-bottom left intentionally empty (can place logs or controls later)
        bottom_right = QLabel("")  # placeholder to keep spacing
        bottom_right.setFixedHeight(40)
        right_col.addWidget(bottom_right)

        # === Timers ===
        # Frame update timer (for camera/video)
        self.frame_timer = QTimer()
        self.frame_timer.setInterval(30)  # ~33 FPS
        self.frame_timer.timeout.connect(self.grab_frame)

        # Clock timer for date/time label
        self.clock_timer = QTimer()
        self.clock_timer.setInterval(1000)
        self.clock_timer.timeout.connect(self.update_datetime)
        self.clock_timer.start()
        self.update_datetime()

        # Keep track of whether current media is a video file (so we can loop)
        self.playing_video_file = False

    # === Date & time updater ===
    def update_datetime(self):
        now = QDateTime.currentDateTime()
        self.datetime_label.setText(now.toString("yyyy-MM-dd  hh:mm:ss"))

    # === Connect to IP camera or webcam ===
    def connect_stream(self):
        url = self.ip_input.text().strip()
        if url == "":
            # use default webcam (index 0)
            source = 0
        else:
            source = url

        # release previous capture if exists
        if self.cap is not None:
            self.stop_capture()

        self.cap = cv2.VideoCapture(source)
        # small timeout: try to read one frame to know if opened
        ok, frame = self.cap.read()
        if not ok:
            # try releasing and fallback to webcam if IP stream fails
            self.cap.release()
            self.cap = None
            self.orig_label.setText("Failed to open stream.\nTry webcam or upload a file.")
            return

        # got a frame — start timer
        # put the frame back as current_frame for immediate display
        self.current_frame = frame
        self.playing_video_file = False
        self.frame_timer.start()
        self.media_playing = True

    # === Upload image or video file ===
    def upload_media(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image or video", "", 
                                              "Images (*.png *.jpg *.jpeg);;Videos (*.mp4 *.avi *.mov);;All Files (*)")
        if not path:
            return

        # If it's an image, show once. If video, create VideoCapture and play.
        # Simple check by file extension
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
            # treat as video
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

    # === Stop and release any capture ===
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

    # === Periodic grab frame from capture ===
    def grab_frame(self):
        if self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            # If file ended and it's a video file, try to loop
            if self.playing_video_file:
                try:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                except Exception:
                    pass
                return
            # otherwise stop timer
            self.frame_timer.stop()
            self.cap.release()
            self.cap = None
            self.orig_label.setText("Stream ended.")
            return

        self.current_frame = frame
        self.show_frame_on_label(frame, self.orig_label)

    # === Show a BGR (cv2) frame in a QLabel ===
    def show_frame_on_label(self, bgr_frame, label_widget):
        # Convert BGR -> RGB
        try:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        except Exception:
            # if grayscale or weird, convert safely
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_GRAY2RGB)

        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qt_image)
        # scale pixmap to label size while keeping aspect ratio
        scaled = pix.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label_widget.setPixmap(scaled)

    # === Detection (placeholder) ===
    def on_detect(self):
        if self.current_frame is None:
            self.detected_label.setText("No frame to detect.")
            return

        # Example detection: simple Canny edges + contour bounding boxes
        bgr = self.current_frame.copy()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        # find contours and draw bounding boxes on a color copy
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = bgr.copy()
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 200:  # ignore small noise
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Display the edges (as overlay) or out image
        # combine edges as red overlay for clarity
        overlay = out.copy()
        red_overlay = np.zeros_like(out)
        red_overlay[:, :, 2] = edges  # put edges into red channel
        alpha = 0.6
        cv2.addWeighted(red_overlay, alpha, overlay, 1 - alpha, 0, overlay)

        self.show_frame_on_label(overlay, self.detected_label)

    # === Pass / Fail handlers ===
    def on_pass(self):
        self.pass_count += 1
        self.pass_label.setText(f"Pass: {self.pass_count}")

    def on_fail(self):
        self.fail_count += 1
        self.fail_label.setText(f"Fail: {self.fail_count}")

    # === Resize event to rescale images so they fit label ===
    def resizeEvent(self, event):
        # If we have a current frame, re-render it to keep scale consistent
        if self.current_frame is not None:
            self.show_frame_on_label(self.current_frame, self.orig_label)
        # If detected image currently shown and we want to rescale it'd be better to keep last detected image;
        # for simplicity we only rescale original frame here.
        return super().resizeEvent(event)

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
