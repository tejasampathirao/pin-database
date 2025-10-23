import sys
import cv2
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog
)
from PySide6.QtCore import Qt, QTimer, QDateTime
from PySide6.QtGui import QImage, QPixmap


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mini Project GUI")

        # Camera placeholders
        self.cap = None  # For IP camera / video
        self.timer = QTimer(self)

        # --- Layout ---
        container = QWidget()
        self.setCentralWidget(container)
        layout = QVBoxLayout(container)

        # Top: DateTime + Detect Button
        top_layout = QHBoxLayout()
        self.datetime_label = QLabel()
        self.datetime_label.setStyleSheet("font-size: 12px; color: gray;")
        detect_btn = QPushButton("Detect")
        top_layout.addWidget(self.datetime_label, alignment=Qt.AlignLeft)
        top_layout.addWidget(detect_btn, alignment=Qt.AlignRight)
        layout.addLayout(top_layout)

        # Middle: Upload + Camera View
        middle_layout = QGridLayout()
        self.upload_btn = QPushButton("Upload Image/Video")
        self.upload_btn.clicked.connect(self.upload_file)

        self.original_label = QLabel("Original Camera/Upload")
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setStyleSheet("background: lightgray;")

        self.detected_label = QLabel("Detected Image/Video")
        self.detected_label.setAlignment(Qt.AlignCenter)
        self.detected_label.setStyleSheet("background: lightyellow;")

        # Left side layout
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.upload_btn)
        left_layout.addWidget(self.original_label)

        middle_layout.addLayout(left_layout, 0, 0)
        middle_layout.addWidget(self.detected_label, 0, 1)

        layout.addLayout(middle_layout)

        # Bottom Row: Pass/Fail
        bottom_layout = QHBoxLayout()
        self.result_label = QLabel("Pass / Fail")
        self.result_label.setAlignment(Qt.AlignLeft)
        bottom_layout.addWidget(self.result_label)
        layout.addLayout(bottom_layout)

        # Timer for datetime
        timer_dt = QTimer(self)
        timer_dt.timeout.connect(self.update_datetime)
        timer_dt.start(1000)
        self.update_datetime()

    def update_datetime(self):
        current = QDateTime.currentDateTime().toString("dd-MM-yyyy hh:mm:ss")
        self.datetime_label.setText(current)

    def upload_file(self):
        """Open file dialog and show image/video."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Upload Image/Video", "", "Images/Video (*.png *.jpg *.jpeg *.bmp *.mp4 *.avi)")
        if file_path:
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                self.show_image(file_path)
            elif file_path.lower().endswith(('.mp4', '.avi')):
                self.start_video(file_path)

    def show_image(self, path):
        """Display uploaded image on Original side."""
        image = cv2.imread(path)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, ch = image.shape
            qimg = QImage(image.data, w, h, ch * w, QImage.Format_RGB888)
            self.original_label.setPixmap(QPixmap.fromImage(qimg).scaled(
                self.original_label.width(), self.original_label.height(),
                Qt.KeepAspectRatio))

    def start_video(self, source):
        """Start video/IP camera stream."""
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(source)  # file path OR IP camera URL
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def update_frame(self):
        """Read video frame and show on Original side."""
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = frame.shape
            qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
            self.original_label.setPixmap(QPixmap.fromImage(qimg).scaled(
                self.original_label.width(), self.original_label.height(),
                Qt.KeepAspectRatio))
            
    def detect_objects(self):
        if self.cap:  # if video running
            ret, frame = self.cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            self.show_detected(frame)

    def show_detected(self, frame):
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = frame.shape
            qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
            self.detected_label.setPixmap(QPixmap.fromImage(qimg).scaled(
                self.detected_label.width(), self.detected_label.height(),
                Qt.KeepAspectRatio))




app = QApplication(sys.argv)
window = MainWindow()
window.show()
app.exec()
