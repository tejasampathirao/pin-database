# measure_height_gui_debug.py
# pip install PySide6 opencv-python numpy

import sys
import os
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QHBoxLayout, QVBoxLayout, QFileDialog, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt

SAMPLE_PATH = "/mnt/data/rubber2.jpeg"

def cv_to_qpixmap(cv_img):
    """Convert OpenCV image (BGR or grayscale) to QPixmap for display."""
    if cv_img is None:
        return QPixmap()
    if len(cv_img.shape) == 2:
        h, w = cv_img.shape
        bytes_per_line = w
        qimg = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        return QPixmap.fromImage(qimg)
    else:
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg)

def detect_object_height_pixels(img_bgr):
    """
    Detect black object on white background.
    Steps:
      - Convert to grayscale
      - Apply histogram equalization
      - Gaussian blur
      - Otsu threshold (inverted so black object → white region)
      - Morph open/close to clean
      - Find largest contour
      - Return thresholded image, processed overlay, and height (px)
    """
    if img_bgr is None:
        return None, None, None

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Equalize histogram to handle uneven lighting
    gray_eq = cv2.equalizeHist(gray)
    blur = cv2.GaussianBlur(gray_eq, (7, 7), 0)

    # Otsu threshold (invert since object is darker)
    # _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)

    # Morphological cleaning
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return morph, cv2.cvtColor(np.dstack([morph]*3), cv2.COLOR_RGB2BGR), None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 50:
        return morph, cv2.cvtColor(np.dstack([morph]*3), cv2.COLOR_RGB2BGR), None

    # Axis-aligned bounding box (object not tilted)
    x, y, w, h = cv2.boundingRect(largest)
    height_pixels = int(h)

    # Overlay on image
    display = img_bgr.copy()
    cv2.drawContours(display, [largest], -1, (0, 255, 0), 2)
    cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.putText(display, f"Height: {height_pixels}px", (10, img_bgr.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    return morph, display, height_pixels


class HeightMeasureApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Height Measurement (with Debug View)")
        self.setMinimumSize(1200, 500)

        # UI elements
        self.open_btn = QPushButton("Open Image")
        self.sample_btn = QPushButton("Use Sample (/mnt/data/rubber2.jpeg)")
        self.height_label = QLabel("Height: N/A")

        self.orig_label = QLabel("Original")
        self.th_label = QLabel("Thresholded (Debug)")
        self.proc_label = QLabel("Processed Result")

        for lbl in (self.orig_label, self.th_label, self.proc_label):
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("border: 1px solid #888;")
            lbl.setMinimumSize(350, 300)
            lbl.setScaledContents(True)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.open_btn)
        btn_layout.addWidget(self.sample_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.height_label)

        img_layout = QHBoxLayout()
        img_layout.addWidget(self.orig_label)
        img_layout.addWidget(self.th_label)
        img_layout.addWidget(self.proc_label)

        main_layout = QVBoxLayout()
        main_layout.addLayout(btn_layout)
        main_layout.addLayout(img_layout)
        self.setLayout(main_layout)

        self.open_btn.clicked.connect(self.open_image)
        self.sample_btn.clicked.connect(self.use_sample)

        if os.path.exists(SAMPLE_PATH):
            self.load_and_process(SAMPLE_PATH)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        self.load_and_process(path)

    def use_sample(self):
        if not os.path.exists(SAMPLE_PATH):
            QMessageBox.warning(self, "Missing", f"Sample not found at {SAMPLE_PATH}")
            return
        self.load_and_process(SAMPLE_PATH)

    def load_and_process(self, path):
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self, "Error", f"Could not open image: {path}")
            return

        # Resize for display only
        h, w = img.shape[:2]
        max_dim = 1000
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        th_img, processed, height_px = detect_object_height_pixels(img)

        # Show all 3 views
        self.orig_label.setPixmap(cv_to_qpixmap(img))
        if th_img is not None:
            self.th_label.setPixmap(cv_to_qpixmap(th_img))
        if processed is not None:
            self.proc_label.setPixmap(cv_to_qpixmap(processed))

        if height_px is None:
            self.height_label.setText("Height: not detected")
        else:
            self.height_label.setText(f"Height: {height_px} px")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = HeightMeasureApp()
    win.show()
    sys.exit(app.exec())
