# pin_height_gui_v2.py
# Detect vertical pin heights from image using PySide6 and OpenCV

import sys, os
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QFileDialog, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt

SAMPLE_PATH = "/mnt/data/IMG_9489.jpg"

def cv_to_qpixmap(cv_img):
    if cv_img is None:
        return QPixmap()
    if len(cv_img.shape) == 2:
        h, w = cv_img.shape
        bytes_per_line = w
        qimg = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        return QPixmap.fromImage(qimg)
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)

def process_image_find_pins(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # --- Illumination correction ---
    # Smooth background estimation
    bg = cv2.GaussianBlur(gray, (101, 101), 0)
    norm = cv2.subtract(gray, bg)
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)

    # Contrast enhance
    norm = cv2.equalizeHist(norm)

    # Optional median / bilateral smoothing
    norm = cv2.medianBlur(norm, 5)
    norm = cv2.bilateralFilter(norm, 7, 75, 75)

    # --- Adaptive threshold (after normalization) ---
    thresh = cv2.adaptiveThreshold(
        norm, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35, 5
    )

    # --- Morphological cleaning ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    # top-hat to remove slow background residue
    top_hat = cv2.morphologyEx(clean, cv2.MORPH_TOPHAT, kernel)

    # Merge cleaned and tophat
    clean = cv2.bitwise_or(clean, top_hat)

    # Strengthen vertical structures
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    vertical = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, vert_kernel, iterations=2)

    # --- Find contours ---
    contours, _ = cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape
    overlay = img_bgr.copy()

    # --- Filter pin-like contours ---
    pins = []
    min_area = max(80, (h_img * w_img) // 20000)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if area < min_area or w == 0:
            continue
        ar = h / float(w)
        if ar >= 2.0 and h >= h_img * 0.05:
            pins.append((x, y, w, h))

    pins.sort(key=lambda b: b[0])  # left to right
    heights = []

    for i, (x, y, w, h) in enumerate(pins[:3]):
        heights.append(h)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(overlay, f"Pin {i+1}: {h}px", (x, max(10, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return norm, thresh, overlay, heights

class PinHeightApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pin Height Measurement (v2, normalized)")
        self.setMinimumSize(1200, 600)

        self.open_btn = QPushButton("Open Image")
        self.sample_btn = QPushButton("Use Sample")
        self.height_label = QLabel("Detected heights: N/A")

        self.orig_label = QLabel()
        self.norm_label = QLabel()
        self.proc_label = QLabel()
        for lbl in (self.orig_label, self.norm_label, self.proc_label):
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("border: 1px solid #555; background: #111;")
            lbl.setScaledContents(True)
            lbl.setMinimumSize(350, 400)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.open_btn)
        btn_layout.addWidget(self.sample_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.height_label)

        img_layout = QHBoxLayout()
        img_layout.addWidget(self.orig_label)
        img_layout.addWidget(self.norm_label)
        img_layout.addWidget(self.proc_label)

        layout = QVBoxLayout()
        layout.addLayout(btn_layout)
        layout.addLayout(img_layout)
        self.setLayout(layout)

        self.open_btn.clicked.connect(self.open_image)
        self.sample_btn.clicked.connect(self.load_sample)

        if os.path.exists(SAMPLE_PATH):
            self.load_and_process(SAMPLE_PATH)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self.load_and_process(path)

    def load_sample(self):
        if os.path.exists(SAMPLE_PATH):
            self.load_and_process(SAMPLE_PATH)
        else:
            QMessageBox.warning(self, "Error", "Sample not found.")

    def load_and_process(self, path):
        data = np.fromfile(path, np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self, "Error", f"Cannot load {path}")
            return

        max_dim = 1200
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        norm, thresh, overlay, heights = process_image_find_pins(img)
        self.orig_label.setPixmap(cv_to_qpixmap(img))
        self.norm_label.setPixmap(cv_to_qpixmap(thresh))
        self.proc_label.setPixmap(cv_to_qpixmap(overlay))
        if heights:
            self.height_label.setText(f"Heights: {', '.join(map(str, heights))} px")
        else:
            self.height_label.setText("No pins detected")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = PinHeightApp()
    win.show()
    sys.exit(app.exec())
