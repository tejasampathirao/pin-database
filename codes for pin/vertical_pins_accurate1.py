# pin_height_gui_v5.py
# Detect exactly three tall vertical pin heights; filters out short lines and merges by x.

import sys, os, math
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QFileDialog, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt

# Default sample image path (replace if needed)
SAMPLE_PATH = "/mnt/data/IMG_9489.jpg"

# --- Image to QPixmap helper ---
def cv_to_qpixmap(cv_img):
    if cv_img is None:
        return QPixmap()
    if len(cv_img.shape) == 2:
        h, w = cv_img.shape
        qimg = QImage(cv_img.data, w, h, w, QImage.Format_Grayscale8)
        return QPixmap.fromImage(qimg)
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)

# ---------------- Accuracy helpers ----------------
def compute_distance_cv(distances):
    if not distances:
        return 999.0
    arr = np.array(distances, dtype=float)
    mean = arr.mean()
    if mean == 0:
        return 999.0
    return float(np.std(arr) / mean * 100.0)

def compute_accuracy_from_cv(cv_percent, detected_count, expected_count):
    if expected_count <= 0:
        return 0.0
    match_factor = 1.0 if detected_count == expected_count else min(1.0, detected_count / expected_count)
    acc = max(0.0, 100.0 * match_factor * (1.0 - min(1.0, cv_percent / 100.0)))
    return round(acc, 2)

# ---------------- Vertical pin detection core ----------------
def detect_vertical_pins(
    frame,
    blur_type='gaussian',
    blur_k=5,
    canny_th1=80,
    canny_th2=160,
    hough_threshold=60,
    minLineLength=60,
    maxLineGap=13,
    angle_tol_deg=5,
    min_height_px=400,          # << reject anything shorter than this
    expected_count=3,
    draw=True
):
    out = frame.copy()
    h_img, w_img = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur_type == 'median':
        gray = cv2.medianBlur(gray, blur_k)
    else:
        k = blur_k if blur_k % 2 == 1 else blur_k + 1
        gray = cv2.GaussianBlur(gray, (k, k), 1.5)

    # light cleanup
    noise_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, noise_kernel, iterations=2)

    edges = cv2.Canny(gray, canny_th1, canny_th2)

    raw_lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=minLineLength, maxLineGap=maxLineGap
    )
    if raw_lines is None:
        return out, [], 0.0

    # --- collect near-vertical segments ---
    vert_segs = []
    x_border_margin = max(6, int(w_img * 0.01))  # ignore detections hugging the image border
    for l in raw_lines:
        x1, y1, x2, y2 = l[0]
        # skip lines too close to left/right edges
        if (x1 < x_border_margin and x2 < x_border_margin) or \
           (x1 > w_img - x_border_margin and x2 > w_img - x_border_margin):
            continue

        dx = x2 - x1
        dy = y2 - y1
        angle = 90.0 if dx == 0 else abs(math.degrees(math.atan2(dy, dx)))
        if angle > 90:
            angle = 180 - angle

        if abs(90 - angle) <= angle_tol_deg:  # near-vertical
            top = max(0, min(y1, y2))
            bottom = min(h_img - 1, max(y1, y2))
            xm = 0.5 * (x1 + x2)
            if bottom > top:
                vert_segs.append((xm, top, bottom))

    if not vert_segs:
        return out, [], 0.0

    # --- cluster segments by x and keep the longest per cluster ---
    vert_segs.sort(key=lambda v: v[0])
    min_gap = max(6, int(w_img * 0.012))  # a little tighter grouping than before

    clusters = []
    curr = [vert_segs[0]]
    for xm, top, bottom in vert_segs[1:]:
        if abs(xm - curr[-1][0]) <= min_gap:
            curr.append((xm, top, bottom))
        else:
            clusters.append(curr)
            curr = [(xm, top, bottom)]
    clusters.append(curr)

    # summarize each cluster; compute merged height
    cluster_infos = []
    for cl in clusters:
        xs = [c[0] for c in cl]
        tops = [c[1] for c in cl]
        bottoms = [c[2] for c in cl]
        center_x = int(round(sum(xs) / len(xs)))
        top_y = int(min(tops))
        bottom_y = int(max(bottoms))
        height = max(0, bottom_y - top_y)
        cluster_infos.append({'x': center_x, 'top': top_y, 'bottom': bottom_y, 'height': height})

    # --- filter out short clusters ---
    cluster_infos = [c for c in cluster_infos if c['height'] >= min_height_px]
    if not cluster_infos:
        return out, [], 0.0

    # --- choose ONLY the tallest expected_count clusters, then sort by x for stable display ---
    cluster_infos.sort(key=lambda c: c['height'], reverse=True)
    kept = cluster_infos[:max(1, expected_count)]
    kept.sort(key=lambda c: c['x'])

    # draw & report
    heights = [c['height'] for c in kept]
    if draw:
        for c in kept:
            cx, t, b = c['x'], c['top'], c['bottom']
            cv2.line(out, (cx, t), (cx, b), (255, 0, 0), 2)
            cv2.line(out, (cx - 6, t), (cx + 6, t), (255, 0, 0), 2)
            cv2.line(out, (cx - 6, b), (cx + 6, b), (255, 0, 0), 2)
            mid_y = (t + b) // 2
            cv2.putText(out, f"{c['height']}px", (cx + 8, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    cv_percent = compute_distance_cv(heights)
    accuracy = compute_accuracy_from_cv(cv_percent, len(heights), expected_count)
    return out, heights, accuracy

# ---------------- Full processing pipeline ----------------
def process_image_find_pins(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Illumination correction
    bg = cv2.GaussianBlur(gray, (101, 101), 0)
    norm = cv2.subtract(gray, bg)
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    norm = clahe.apply(norm)

    # Cleanup
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean = cv2.morphologyEx(norm, cv2.MORPH_OPEN, morph_kernel, iterations=2)

    overlay, heights, accuracy = detect_vertical_pins(
        cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR),
        blur_type='gaussian', blur_k=5,
        canny_th1=60, canny_th2=120,
        hough_threshold=50,
        minLineLength=40, maxLineGap=12,
        angle_tol_deg=6,
        min_height_px=300,        # << key filter
        expected_count=3,
        draw=True
    )
    return norm, clean, overlay, heights, accuracy

# ---------------- PySide6 GUI ----------------
class PinHeightApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pin Height Measurement (v5 - Three Tall Verticals)")
        self.setMinimumSize(1200, 600)

        self.open_btn = QPushButton("Open Image")
        self.sample_btn = QPushButton("Use Sample")
        self.height_label = QLabel("Detected heights: N/A | Accuracy: N/A")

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

        norm, clean, overlay, heights, accuracy = process_image_find_pins(img)
        self.orig_label.setPixmap(cv_to_qpixmap(img))
        self.norm_label.setPixmap(cv_to_qpixmap(clean))
        self.proc_label.setPixmap(cv_to_qpixmap(overlay))

        self.height_label.setText(
            f"Heights: {', '.join(map(str, heights))} px | Accuracy: {accuracy}%" if heights
            else "No vertical pins detected"
        )

# ---------------- Main ----------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = PinHeightApp()
    win.show()
    sys.exit(app.exec())
