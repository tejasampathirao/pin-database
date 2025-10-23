# pin_height_gui_v6.py
# Pin height detection (v6)
# - Illumination correction + morphological cleaning
# - Vertical pin detection (HoughLinesP clustering)
# - HoughCircles to find pin tops (heads)
# - Canny -> contour analysis in ROI under each pin to find trapezoidal cone bottom
# - Height measured from circle center (top) to trapezoid bottom (not full pin bottom)
# - Accuracy computed from coefficient-of-variation of measured heights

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

# ---------------- Helper: find circle near x ----------------
def find_circle_near_x(gray_img, center_x, search_top, search_bottom, max_radius=40):
    """
    Run HoughCircles in a vertical ROI and return the circle (x,y,r) nearest to center_x (or None).
    Uses a small ROI around the expected area for speed and robustness.
    """
    h_img, w_img = gray_img.shape[:2]
    left = max(0, int(center_x - max_radius * 1.8))
    right = min(w_img, int(center_x + max_radius * 1.8))
    top = max(0, int(search_top))
    bottom = min(h_img, int(search_bottom))
    if bottom - top < 8 or right - left < 8:
        return None

    roi = gray_img[top:bottom, left:right]
    # Slight blur for Hough stability
    roi_blur = cv2.medianBlur(roi, 5)

    # HoughCircles parameters tuned for small circular heads — adjust if needed
    # dp=1.2, minDist small since we restrict ROI
    try:
        circles = cv2.HoughCircles(
            roi_blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=10,
            param1=80, param2=14, minRadius=3, maxRadius=max_radius
        )
    except Exception:
        circles = None

    if circles is None:
        return None

    circles = np.round(circles[0, :]).astype(int)
    # Convert back to full-image coordinates and pick nearest by x distance
    best = None
    best_dx = 1e9
    for (cx, cy, r) in circles:
        full_x = left + cx
        full_y = top + cy
        dx = abs(full_x - center_x)
        if dx < best_dx:
            best_dx = dx
            best = (full_x, full_y, r)

    # require reasonable proximity
    if best is None or best_dx > max_radius * 2.5:
        return None
    return best

# ---------------- Helper: find trapezoidal bottom under circle ----------------
def find_trapezoid_bottom(gray_img, center_x, circle_y, roi_bottom, search_half_width=40):
    """
    Using Canny edges in an ROI beneath the circle, attempt to find the bottom y of the trapezoidal cone edge.
    Strategy:
      - Extract ROI from circle_y to roi_bottom, around center_x +/- search_half_width.
      - Run Canny -> find contours.
      - Choose contour(s) that are reasonably wide across center_x (i.e., left and right points around the center)
      - For the chosen contour(s) take the maximum y (lowest point) -> that's trapezoid bottom.
    Returns absolute image y coordinate or None if not found.
    """
    h_img, w_img = gray_img.shape[:2]
    left = max(0, int(center_x - search_half_width))
    right = min(w_img, int(center_x + search_half_width))
    top = max(0, int(circle_y))
    bottom = min(h_img - 1, int(roi_bottom))
    if bottom - top < 8 or right - left < 8:
        return None

    roi = gray_img[top:bottom, left:right]
    # enhance contrast locally
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    roi_eq = clahe.apply(roi)
    # blur a little for stable edges
    roi_blur = cv2.GaussianBlur(roi_eq, (5,5), 1.0)

    # edges
    edges = cv2.Canny(roi_blur, 40, 120)

    # find contours on edges
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    candidate_bottoms = []
    cx_local = center_x - left  # center in local ROI coords
    for cnt in contours:
        xs = cnt[:,0,0]
        ys = cnt[:,0,1]
        min_x = xs.min()
        max_x = xs.max()
        width = max_x - min_x
        # ignore tiny contours
        if width < 8 or len(cnt) < 10:
            continue
        # check whether contour spans across the local center (so it's likely a crosswise trapezoid edge)
        if (min_x <= cx_local <= max_x) or (cx_local - 6 <= max_x and cx_local + 6 >= min_x):
            # bottom-most y of this contour (in roi coords)
            bottom_y_roi = int(np.max(ys))
            # map to full image coordinates:
            candidate_bottoms.append(top + bottom_y_roi)

    if not candidate_bottoms:
        # fallback: assume the highest dense edge region's lowest point
        # find edge points columns and look for broad maxima
        ys, xs = np.where(edges > 0)
        if ys.size == 0:
            return None
        # map xs to full coords and filter near center_x
        xs_full = xs + left
        mask_col = np.abs(xs_full - center_x) <= search_half_width
        if np.any(mask_col):
            candidate_ys = ys[mask_col]
            if candidate_ys.size:
                return top + int(np.max(candidate_ys))
        return None

    # select the candidate with minimal y (closest to top) ??? -> but we want bottom of trapezoid -> choose maximal absolute y
    # Choose the one with largest y (lowest in image) because trapezoid bottom is lower
    chosen = max(candidate_bottoms)
    return int(chosen)

# ---------------- Vertical pin detection core (modified to use circles+trapezoid) ----------------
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
    min_height_px=300,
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
    gray_clean = cv2.morphologyEx(gray, cv2.MORPH_OPEN, noise_kernel, iterations=2)

    # edges for line detection
    edges = cv2.Canny(gray_clean, canny_th1, canny_th2)

    raw_lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=minLineLength, maxLineGap=maxLineGap
    )
    if raw_lines is None:
        return out, [], 0.0

    # --- collect near-vertical segments ---
    vert_segs = []
    x_border_margin = max(6, int(w_img * 0.01))
    for l in raw_lines:
        x1, y1, x2, y2 = l[0]
        if (x1 < x_border_margin and x2 < x_border_margin) or \
           (x1 > w_img - x_border_margin and x2 > w_img - x_border_margin):
            continue
        dx = x2 - x1
        dy = y2 - y1
        angle = 90.0 if dx == 0 else abs(math.degrees(math.atan2(dy, dx)))
        if angle > 90:
            angle = 180 - angle
        if abs(90 - angle) <= angle_tol_deg:
            top = max(0, min(y1, y2))
            bottom = min(h_img - 1, max(y1, y2))
            xm = 0.5 * (x1 + x2)
            if bottom > top:
                vert_segs.append((xm, top, bottom))

    if not vert_segs:
        return out, [], 0.0

    # cluster segments by x
    vert_segs.sort(key=lambda v: v[0])
    min_gap = max(6, int(w_img * 0.012))
    clusters = []
    curr = [vert_segs[0]]
    for xm, top, bottom in vert_segs[1:]:
        if abs(xm - curr[-1][0]) <= min_gap:
            curr.append((xm, top, bottom))
        else:
            clusters.append(curr)
            curr = [(xm, top, bottom)]
    clusters.append(curr)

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

    # filter by minimum height
    cluster_infos = [c for c in cluster_infos if c['height'] >= min_height_px]
    if not cluster_infos:
        return out, [], 0.0

    # keep only the tallest expected_count clusters
    cluster_infos.sort(key=lambda c: c['height'], reverse=True)
    kept = cluster_infos[:max(1, expected_count)]
    kept.sort(key=lambda c: c['x'])

    final_heights = []
    # For circle detection we will use the original (non-opened) gray to preserve circle intensity,
    # but use the cleaned grayscale for edges to find trapezoid bottom
    gray_for_circles = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for c in kept:
        cx = c['x']
        # search region: from a bit above cluster top to cluster top + some proportion
        circle_search_top = max(0, c['top'] - int(0.15 * c['height']))
        circle_search_bottom = max(circle_search_top + 8, c['top'] + int(0.15 * c['height']))

        circle = find_circle_near_x(gray_for_circles, cx, circle_search_top, circle_search_bottom, max_radius=round(c['height'] * 0.08) + 12)
        circle_y = None
        circle_x = None
        circle_r = None
        if circle is not None:
            circle_x, circle_y, circle_r = circle
            # draw detected circle
            if draw:
                cv2.circle(out, (circle_x, circle_y), int(circle_r), (0, 255, 0), 2)
                cv2.circle(out, (circle_x, circle_y), 2, (0, 255, 0), -1)

        # find trapezoid bottom using cleaned gray image
        roi_bottom = c['bottom']  # limit ROI bottom to cluster bottom
        # If circle found, start from circle_y, else start from cluster top
        start_y_for_edge = circle_y if circle_y is not None else c['top']
        trapezoid_bottom_y = find_trapezoid_bottom(gray_clean, cx, start_y_for_edge, roi_bottom, search_half_width=max(40, int(c['height']*0.12)))

        measured_height = None
        if circle_y is not None and trapezoid_bottom_y is not None and trapezoid_bottom_y > circle_y:
            measured_height = int(trapezoid_bottom_y - circle_y)
            # draw measurement line
            if draw:
                cv2.line(out, (circle_x, circle_y), (circle_x, trapezoid_bottom_y), (255, 255, 0), 2)
                cv2.putText(out, f"{measured_height}px", (circle_x + 8, (circle_y + trapezoid_bottom_y)//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            # fallback: use cluster height (top->bottom) but mark as fallback
            measured_height = c['height']
            if draw:
                cv2.line(out, (cx, c['top']), (cx, c['bottom']), (0, 0, 255), 2)
                cv2.putText(out, f"{measured_height}px (fb)", (cx + 8, (c['top'] + c['bottom'])//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 2)

        final_heights.append(measured_height)

    # compute accuracy from final heights
    cv_percent = compute_distance_cv(final_heights)
    accuracy = compute_accuracy_from_cv(cv_percent, len(final_heights), expected_count)
    return out, final_heights, accuracy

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
        min_height_px=300,
        expected_count=3,
        draw=True
    )
    return norm, clean, overlay, heights, accuracy

# ---------------- PySide6 GUI ----------------
class PinHeightApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pin Height Measurement (v6 - Circle + Trapezoid Edge)")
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
