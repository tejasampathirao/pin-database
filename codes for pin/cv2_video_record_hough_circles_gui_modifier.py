"""
PySide6 + OpenCV Pin-Cap Detection GUI (Updated)

Changes in this update:
- Removed automatic/manual snapshot saving (no file writes on detection).
- Added Bottom View mode as a separate detection option.
- Improved Side View detection to look specifically for VERTICAL lines (3 vertical pins) and compute their horizontal distances.
- Improved Top/Bottom view detection: find the best group of N circles (expected count) and compute distances between their centres; show distances on the processed image and log.
- Pass/Fail is determined by Expected Count matching and distance consistency (coefficient of variation tolerance controllable in UI).
- Kept Template Matching and Auto modes; Auto will try Template -> Top -> Side -> Bottom.
- GUI keeps upload, RTSP, templates, zoom, blur, grayscale, expected count, and distance tolerance controls.

Note: distances are in pixels (no physical scale provided). If you have a known mm-per-pixel scale, you can convert pixel distances to mm.
"""

import sys
import os
import time
import math
import glob
import cv2 as cv
import numpy as np

from PySide6.QtCore import QThread, Signal, Slot, Qt, QSize
from PySide6.QtGui import QImage, QPixmap, QAction
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog, QVBoxLayout,
    QHBoxLayout, QRadioButton, QButtonGroup, QSlider, QComboBox, QCheckBox,
    QTextEdit, QLineEdit, QSpinBox, QGroupBox, QMessageBox, QMainWindow, QDoubleSpinBox)

# ---------------- DEFAULTS ----------------
DEFAULT_RTSP = "rtsp://admin:idt12345@192.168.0.160:554/cam/realmonitor?channel=1&subtype=1"
FRAME_PROCESS_SKIP = 2  # process every N-th frame to reduce CPU
TEMPLATE_MATCH_THRESHOLD = 0.82
# ------------------------------------------


class VideoThread(QThread):
    """Thread that captures frames from a video source and emits them as numpy arrays."""
    frame_signal = Signal(object)
    error_signal = Signal(str)

    def __init__(self, source=0, ffmpeg=True, parent=None):
        super().__init__(parent)
        self.source = source
        self._running = False
        self.ffmpeg = ffmpeg
        self.cap = None

    def run(self):
        try:
            if isinstance(self.source, str) and self.source.startswith("rtsp") and self.ffmpeg:
                self.cap = cv.VideoCapture(self.source, cv.CAP_FFMPEG)
            else:
                self.cap = cv.VideoCapture(self.source)

            if not self.cap.isOpened():
                self.error_signal.emit("Could not open video source")
                return

            self._running = True
            while self._running:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    # small sleep to avoid busy loop on failure
                    time.sleep(0.05)
                    continue
                # emit the frame (BGR numpy array)
                self.frame_signal.emit(frame)
                # small sleep to make GUI responsive
                time.sleep(0.01)

        except Exception as e:
            self.error_signal.emit(str(e))
        finally:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass

    def stop(self):
        self._running = False
        self.wait(2000)


# ---------- Helper utilities ----------


def cv2_to_qpixmap(frame, keep_aspect=True, zoom=1.0):
    """Convert BGR OpenCV image to QPixmap"""
    if frame is None:
        return QPixmap()
    # Convert BGR to RGB
    if len(frame.shape) == 2:
        rgb = cv.cvtColor(frame, cv.COLOR_GRAY2RGB)
    else:
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    if zoom != 1.0:
        qpix = QPixmap.fromImage(qimg).scaled(int(w * zoom), int(h * zoom), Qt.KeepAspectRatio)
    else:
        qpix = QPixmap.fromImage(qimg)
    return qpix


def ensure_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def select_best_group_1d(sorted_coords, expected):
    """Select contiguous group of `expected` coordinates with minimal span."""
    coords = sorted_coords
    n = len(coords)
    if n <= expected:
        return coords
    best_span = float('inf')
    best_group = coords[:expected]
    for i in range(0, n - expected + 1):
        window = coords[i:i + expected]
        span = window[-1] - window[0]
        if span < best_span:
            best_span = span
            best_group = window
    return best_group


# ---------- Detection functions ----------


def detect_top_circles(frame, use_grayscale=True, blur_type='median', blur_ksize=5,
                       dp=1.2, minDist=40, param1=120, param2=40, minRadius=10, maxRadius=80,
                       draw=True):
    """
    Detect circular pins in top view using HoughCircles.
    Returns: processed_frame, circle_centers_list ([(x,y,r),...])
    """
    orig = frame.copy()
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if use_grayscale else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    if blur_type == 'median':
        gray = cv.medianBlur(gray, blur_ksize)
    elif blur_type == 'gaussian':
        gray = cv.GaussianBlur(gray, (blur_ksize, blur_ksize), 1.5)

    circles = cv.HoughCircles(gray, cv.HOUGH_GRADIENT, dp=dp, minDist=minDist,
                              param1=param1, param2=param2, minRadius=minRadius, maxRadius=maxRadius)

    circle_list = []
    drawn = orig.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            x, y, r = int(i[0]), int(i[1]), int(i[2])
            circle_list.append((x, y, r))

        if draw:
            for (x, y, r) in circle_list:
                cv.circle(drawn, (x, y), r, (0, 255, 0), 2)
                cv.circle(drawn, (x, y), 2, (0, 0, 255), 3)

    return drawn, circle_list


def detect_bottom_circles(frame, use_grayscale=True, blur_type='median', blur_ksize=5,
                          dp=1.2, minDist=30, param1=100, param2=45, minRadius=6, maxRadius=70,
                          draw=True):
    """
    Bottom view detection: similar to top but with slightly different defaults.
    """
    return detect_top_circles(frame, use_grayscale=use_grayscale, blur_type=blur_type, blur_ksize=blur_ksize,
                              dp=dp, minDist=minDist, param1=param1, param2=param2, minRadius=minRadius, maxRadius=maxRadius,
                              draw=draw)


def detect_side_lines_vertical(frame, use_grayscale=True, blur_type='gaussian', blur_ksize=5,
                               canny_th1=50, canny_th2=150, hough_rho=1, hough_theta=np.pi/180,
                               hough_threshold=50, minLineLength=60, maxLineGap=15,
                               angle_tol_deg=12, draw=True):
    """
    Detect vertical lines (side view pins seen as vertical lines). Returns processed frame and list of unique x-centers for vertical lines.
    """
    orig = frame.copy()
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if use_grayscale else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    if blur_type == 'median':
        gray = cv.medianBlur(gray, blur_ksize)
    elif blur_type == 'gaussian':
        gray = cv.GaussianBlur(gray, (blur_ksize, blur_ksize), 1.5)

    edges = cv.Canny(gray, canny_th1, canny_th2)

    lines = cv.HoughLinesP(edges, rho=hough_rho, theta=hough_theta, threshold=hough_threshold,
                           minLineLength=minLineLength, maxLineGap=maxLineGap)

    if lines is None:
        return orig.copy(), []

    # collect x-midpoints for lines that are roughly vertical
    x_mids = []
    vertical_lines = []
    h_img, w_img = frame.shape[:2]
    min_gap = max(8, int(w_img * 0.01))  # cluster min gap

    for l in lines:
        x1, y1, x2, y2 = l[0]
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            angle = 90.0
        else:
            angle = math.degrees(math.atan2(dy, dx))
            # normalize to [-90,90]
            if angle > 90:
                angle -= 180
            if angle < -90:
                angle += 180
        # vertical if angle near 90 or -90
        if abs(90 - abs(angle)) <= angle_tol_deg:
            xm = (x1 + x2) / 2.0
            x_mids.append(xm)
            vertical_lines.append((x1, y1, x2, y2))

    if not x_mids:
        return orig.copy(), []

    # cluster x_mids to unique vertical positions
    x_sorted = sorted(x_mids)
    clusters = []
    curr = [x_sorted[0]]
    for x in x_sorted[1:]:
        if abs(x - curr[-1]) <= min_gap:
            curr.append(x)
        else:
            clusters.append(curr)
            curr = [x]
    clusters.append(curr)

    unique_x = [int(sum(c) / len(c)) for c in clusters]
    unique_x.sort()

    drawn = orig.copy()
    if draw:
        for ux in unique_x:
            cv.line(drawn, (ux, 0), (ux, h_img), (255, 0, 0), 2)

    return drawn, unique_x


def multi_scale_template_match(frame_gray, templates_gray_list, scales=None, method=cv.TM_CCOEFF_NORMED,
                               threshold=TEMPLATE_MATCH_THRESHOLD, draw=True):
    """
    Multi-scale template matching across multiple templates. Returns best match info.
    templates_gray_list: list of (name, img_gray)
    Returns: result_frame (BGR), matched (bool), match_info dict or None
    match_info: {name, score, top_left, bottom_right, scale}
    """
    if scales is None:
        scales = np.linspace(0.6, 1.4, 17)

    h_f, w_f = frame_gray.shape[:2]
    best_val = -1
    best = None

    for name, tpl in templates_gray_list:
        th, tw = tpl.shape[:2]
        for s in scales:
            nw = int(tw * s)
            nh = int(th * s)
            if nw < 8 or nh < 8 or nw > w_f or nh > h_f:
                continue
            resized = cv.resize(tpl, (nw, nh), interpolation=cv.INTER_AREA)
            try:
                res = cv.matchTemplate(frame_gray, resized, method)
            except Exception:
                continue
            min_val, max_val, min_loc, max_loc = cv.minMaxLoc(res)
            if max_val > best_val:
                best_val = max_val
                best = (name, s, max_val, max_loc, (nw, nh))

    if best is not None and best[2] >= threshold:
        name, s, val, max_loc, (nw, nh) = best
        tl = max_loc
        br = (tl[0] + nw, tl[1] + nh)
        result = cv.cvtColor(frame_gray, cv.COLOR_GRAY2BGR)
        if draw:
            cv.rectangle(result, tl, br, (0, 0, 255), 2)
            cv.putText(result, f"{name} {val:.2f}", (tl[0], max(10, tl[1]-10)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        info = {"name": name, "score": val, "top_left": tl, "bottom_right": br, "scale": s}
        return result, True, info

    # not matched
    return cv.cvtColor(frame_gray, cv.COLOR_GRAY2BGR), False, None


# ---------- Main GUI ----------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pin-Cap Detector - PySide6 + OpenCV")
        self.resize(1250, 760)

        # central widget
        central = QWidget()
        self.setCentralWidget(central)

        # Left/Right display labels
        self.lbl_original = QLabel("Original")
        self.lbl_processed = QLabel("Processed")
        self.lbl_original.setFixedSize(600, 460)
        self.lbl_processed.setFixedSize(600, 460)
        self.lbl_original.setStyleSheet("background: #222; color: white;")
        self.lbl_processed.setStyleSheet("background: #111; color: white;")
        self.lbl_original.setAlignment(Qt.AlignCenter)
        self.lbl_processed.setAlignment(Qt.AlignCenter)

        # Controls
        self.btn_open_img = QPushButton("Upload Image")
        self.btn_open_img.clicked.connect(self.open_image)

        self.btn_start_rtsp = QPushButton("Start RTSP")
        self.btn_start_rtsp.clicked.connect(self.start_rtsp)
        self.btn_stop_rtsp = QPushButton("Stop RTSP")
        self.btn_stop_rtsp.clicked.connect(self.stop_rtsp)
        self.btn_stop_rtsp.setEnabled(False)

        self.le_rtsp = QLineEdit(DEFAULT_RTSP)
        self.le_rtsp.setMinimumWidth(520)

        self.btn_select_templates = QPushButton("Load Templates")
        self.btn_select_templates.clicked.connect(self.load_templates)
        self.templates = []  # list of (name, gray_image)

        # detection mode radios (added Bottom)
        self.rb_top = QRadioButton("Top View (Circles)")
        self.rb_side = QRadioButton("Side View (Vertical Lines)")
        self.rb_bottom = QRadioButton("Bottom View (Circles-Alt)")
        self.rb_template = QRadioButton("Template Matching")
        self.rb_auto = QRadioButton("Auto (Template -> Top -> Side -> Bottom)")
        self.rb_top.setChecked(True)
        self.mode_group = QButtonGroup()
        for i, rb in enumerate([self.rb_top, self.rb_side, self.rb_bottom, self.rb_template, self.rb_auto]):
            self.mode_group.addButton(rb, i)

        # blur & grayscale
        self.cb_grayscale = QCheckBox("Use Grayscale (recommended)")
        self.cb_grayscale.setChecked(True)
        self.combo_blur = QComboBox()
        self.combo_blur.addItems(["median", "gaussian", "none"])
        self.spin_blur_k = QSpinBox()
        self.spin_blur_k.setRange(1, 31)
        self.spin_blur_k.setValue(5)

        # zoom slider
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(10, 300)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.update_zoom)
        self.zoom_factor = 1.0

        # detection params
        self.spin_expected = QSpinBox()
        self.spin_expected.setRange(1, 10)
        self.spin_expected.setValue(3)
        self.spin_tol_percent = QSpinBox()
        self.spin_tol_percent.setRange(1, 100)
        self.spin_tol_percent.setValue(25)  # tolerance percent for distance consistency

        self.lbl_passfail = QLabel("Status: -")
        self.lbl_passfail.setStyleSheet("font-weight: bold; font-size: 16px;")

        # logs
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(140)

        # layout composition
        left_v = QVBoxLayout()
        left_v.addWidget(self.lbl_original)
        left_v.addWidget(self.zoom_slider)

        right_v = QVBoxLayout()
        right_v.addWidget(self.lbl_processed)

        top_h = QHBoxLayout()
        top_h.addLayout(left_v)
        top_h.addLayout(right_v)

        controls_h = QHBoxLayout()
        col1 = QVBoxLayout()
        col1.addWidget(self.btn_open_img)
        col1.addWidget(self.btn_select_templates)
        col1.addWidget(self.btn_start_rtsp)
        col1.addWidget(self.btn_stop_rtsp)
        col1.addWidget(self.le_rtsp)

        col2 = QVBoxLayout()
        col2.addWidget(self.rb_top)
        col2.addWidget(self.rb_side)
        col2.addWidget(self.rb_bottom)
        col2.addWidget(self.rb_template)
        col2.addWidget(self.rb_auto)
        col2.addWidget(self.cb_grayscale)
        blur_h = QHBoxLayout()
        blur_h.addWidget(self.combo_blur)
        blur_h.addWidget(self.spin_blur_k)
        col2.addLayout(blur_h)
        col2.addWidget(QLabel("Expected count (for pass):"))
        col2.addWidget(self.spin_expected)
        col2.addWidget(QLabel("Distance tolerance (% CV):"))
        col2.addWidget(self.spin_tol_percent)
        col2.addWidget(self.lbl_passfail)

        controls_h.addLayout(col1)
        controls_h.addLayout(col2)

        main_v = QVBoxLayout(central)
        main_v.addLayout(top_h)
        main_v.addLayout(controls_h)
        main_v.addWidget(self.log)

        # internal state
        self.current_image = None  # BGR numpy array
        self.processed_image = None
        self.video_thread = None
        self.frame_idx = 0

        # initial gui update
        self.update_status("Ready")

    def update_status(self, text):
        self.log.append(f"[{time.strftime('%H:%M:%S')}] {text}")

    def update_zoom(self, val):
        self.zoom_factor = val / 100.0
        # refresh display with same images
        if self.current_image is not None:
            self.show_original(self.current_image)
        if self.processed_image is not None:
            self.show_processed(self.processed_image)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", os.getcwd(), "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        img = cv.imread(path, cv.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, "Read error", "Could not read that image file.")
            return
        self.stop_rtsp()
        self.current_image = img
        self.update_status(f"Loaded image: {path}")
        self.show_original(img)
        self.process_and_update(img)

    def load_templates(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select template images", os.getcwd(), "Images (*.png *.jpg *.jpeg)")
        if not paths:
            return
        self.templates = []
        for p in paths:
            img = cv.imread(p, cv.IMREAD_GRAYSCALE)
            if img is None:
                self.update_status(f"Failed to load template: {p}")
                continue
            name = os.path.basename(p)
            self.templates.append((name, img))
            self.update_status(f"Loaded template: {name}")
        QMessageBox.information(self, "Templates", f"Loaded {len(self.templates)} template(s)")

    def start_rtsp(self):
        url = self.le_rtsp.text().strip()
        if not url:
            QMessageBox.warning(self, "RTSP", "Please enter an RTSP URL")
            return
        self.stop_rtsp()
        self.video_thread = VideoThread(source=url, ffmpeg=True)
        self.video_thread.frame_signal.connect(self.on_frame)
        self.video_thread.error_signal.connect(self.on_error)
        self.video_thread.start()
        self.btn_start_rtsp.setEnabled(False)
        self.btn_stop_rtsp.setEnabled(True)
        self.update_status(f"Started RTSP: {url}")

    def stop_rtsp(self):
        if self.video_thread:
            try:
                self.video_thread.stop()
            except Exception:
                pass
            self.video_thread = None
        self.btn_start_rtsp.setEnabled(True)
        self.btn_stop_rtsp.setEnabled(False)
        self.update_status("Stopped RTSP")

    @Slot(object)
    def on_frame(self, frame):
        # receive BGR frame from VideoThread
        self.current_image = frame.copy()
        self.frame_idx += 1
        self.show_original(frame)
        # process every N-th frame only
        if (self.frame_idx % FRAME_PROCESS_SKIP) == 0:
            self.process_and_update(frame)

    @Slot(str)
    def on_error(self, message):
        self.update_status(f"Video thread error: {message}")

    def show_original(self, frame):
        pix = cv2_to_qpixmap(frame, zoom=self.zoom_factor)
        self.lbl_original.setPixmap(pix.scaled(self.lbl_original.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def show_processed(self, frame):
        pix = cv2_to_qpixmap(frame, zoom=self.zoom_factor)
        self.lbl_processed.setPixmap(pix.scaled(self.lbl_processed.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def process_and_update(self, frame):
        """Main processing pipeline chosen by detection mode."""
        mode = self.mode_group.checkedId()  # 0:top,1:side,2:bottom,3:template,4:auto
        use_gray = self.cb_grayscale.isChecked()
        blur_type = self.combo_blur.currentText()
        blur_k = ensure_int(self.spin_blur_k.value(), 5)
        expected = ensure_int(self.spin_expected.value(), 3)
        tol_percent = ensure_int(self.spin_tol_percent.value(), 25)

        processed = frame.copy()
        detected = False
        detected_name = ""
        info = None

        # prepare templates
        tpl_list = self.templates

        # functions to compute distances and decide pass/fail
        def annotate_circle_distances(img, centers_xy, expected_cnt):
            """centers_xy: list of (x,y) (unsorted). Returns processed_img, selected_centers(list), distances(list)
            """
            if not centers_xy:
                return img, [], []
            xs = [c[0] for c in centers_xy]
            # sort by x
            sorted_x = sorted(xs)
            # select best group of expected
            group = select_best_group_1d(sorted_x, expected_cnt)
            # compute distances between consecutive points
            dists = []
            for i in range(len(group) - 1):
                dists.append(abs(group[i + 1] - group[i]))
            # annotate
            out = img.copy()
            h, w = out.shape[:2]
            # draw vertical marker lines at selected x
            for ix in group:
                cv.line(out, (int(ix), 0), (int(ix), h), (0, 255, 255), 1)
            # annotate distances near midpoints
            for i in range(len(group) - 1):
                x1 = int(group[i])
                x2 = int(group[i + 1])
                xm = (x1 + x2) // 2
                cv.putText(out, f"{abs(x2-x1):.0f}px", (xm - 30, 30 + 20 * i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            return out, group, dists

        def annotate_vertical_distances(img, xs, expected_cnt):
            if not xs:
                return img, [], []
            xs_sorted = sorted(xs)
            group = select_best_group_1d(xs_sorted, expected_cnt)
            dists = []
            for i in range(len(group) - 1):
                dists.append(abs(group[i + 1] - group[i]))
            out = img.copy()
            h, w = out.shape[:2]
            for ix in group:
                cv.line(out, (int(ix), 0), (int(ix), h), (255, 0, 0), 2)
            for i in range(len(group) - 1):
                x1 = int(group[i])
                x2 = int(group[i + 1])
                xm = (x1 + x2) // 2
                cv.putText(out, f"{abs(x2-x1):.0f}px", (xm - 30, 40 + 20 * i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            return out, group, dists

        # Choose mode
        if mode == 0:
            # top view circles
            processed, circles = detect_top_circles(frame, use_grayscale=use_gray,
                                                   blur_type=blur_type if blur_type != 'none' else 'median',
                                                   blur_ksize=max(3, blur_k | 1),
                                                   dp=1.2, minDist=40, param1=120, param2=40,
                                                   minRadius=8, maxRadius=120, draw=False)
            # centers list
            centers = [(x, y) for (x, y, r) in circles]
            processed, selected_xs, dists = annotate_circle_distances(processed, centers, expected)
            count_detected = len(selected_xs)
            # compute CV if distances exist
            cv_value = 0.0
            if dists:
                darr = np.array(dists, dtype=float)
                cv_value = np.std(darr) / np.mean(darr) * 100.0
            # pass condition: count matches expected and CV within tolerance
            detected = (count_detected >= expected and (len(dists) == expected - 1 and cv_value <= tol_percent))
            detected_name = f"Top_Circles:{count_detected}"
            info = {"count": count_detected, "distances_px": dists, "cv_percent": cv_value}

        elif mode == 1:
            # side view vertical lines
            processed, xs = detect_side_lines_vertical(frame, use_grayscale=use_gray,
                                                       blur_type=blur_type if blur_type != 'none' else 'gaussian',
                                                       blur_ksize=max(3, blur_k | 1),
                                                       canny_th1=50, canny_th2=150,
                                                       hough_threshold=50, minLineLength=60, maxLineGap=15,
                                                       angle_tol_deg=12, draw=False)
            processed, selected_xs, dists = annotate_vertical_distances(processed, xs, expected)
            count_detected = len(selected_xs)
            cv_value = 0.0
            if dists:
                darr = np.array(dists, dtype=float)
                cv_value = np.std(darr) / np.mean(darr) * 100.0
            detected = (count_detected >= expected and (len(dists) == expected - 1 and cv_value <= tol_percent))
            detected_name = f"Side_VerticalLines:{count_detected}"
            info = {"count": count_detected, "distances_px": dists, "cv_percent": cv_value}

        elif mode == 2:
            # bottom view circles (alternate tuning)
            processed, circles = detect_bottom_circles(frame, use_grayscale=use_gray,
                                                     blur_type=blur_type if blur_type != 'none' else 'median',
                                                     blur_ksize=max(3, blur_k | 1))
            centers = [(x, y) for (x, y, r) in circles]
            processed, selected_xs, dists = annotate_circle_distances(processed, centers, expected)
            count_detected = len(selected_xs)
            cv_value = 0.0
            if dists:
                darr = np.array(dists, dtype=float)
                cv_value = np.std(darr) / np.mean(darr) * 100.0
            detected = (count_detected >= expected and (len(dists) == expected - 1 and cv_value <= tol_percent))
            detected_name = f"Bottom_Circles:{count_detected}"
            info = {"count": count_detected, "distances_px": dists, "cv_percent": cv_value}

        elif mode == 3:
            # template matching
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if use_gray else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            if tpl_list:
                processed, matched, match_info = multi_scale_template_match(gray, tpl_list, scales=np.linspace(0.6, 1.4, 17), threshold=TEMPLATE_MATCH_THRESHOLD)
                detected = matched
                detected_name = match_info['name'] if matched else ''
                info = match_info
            else:
                processed = frame.copy()
                detected = False
                detected_name = ''

        else:
            # auto mode: try template first, then top, side, bottom
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if use_gray else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            if tpl_list:
                processed, matched, match_info = multi_scale_template_match(gray, tpl_list, scales=np.linspace(0.6, 1.4, 17), threshold=TEMPLATE_MATCH_THRESHOLD)
                if matched:
                    detected = True
                    detected_name = match_info['name']
                    info = match_info
                else:
                    # try top
                    p2, circles = detect_top_circles(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'median', blur_ksize=max(3, blur_k | 1))
                    centers = [(x, y) for (x, y, r) in circles]
                    p2, selected_xs, dists = annotate_circle_distances(p2, centers, expected)
                    if len(selected_xs) >= expected:
                        processed = p2
                        detected = True
                        detected_name = f"Top_Circles:{len(selected_xs)}"
                        info = {"count": len(selected_xs), "distances_px": dists}
                    else:
                        p3, xs = detect_side_lines_vertical(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'gaussian', blur_ksize=max(3, blur_k | 1))
                        p3, selected_xs, dists = annotate_vertical_distances(p3, xs, expected)
                        if len(selected_xs) >= expected:
                            processed = p3
                            detected = True
                            detected_name = f"Side_VerticalLines:{len(selected_xs)}"
                            info = {"count": len(selected_xs), "distances_px": dists}
                        else:
                            p4, circles = detect_bottom_circles(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'median', blur_ksize=max(3, blur_k | 1))
                            centers = [(x, y) for (x, y, r) in circles]
                            p4, selected_xs, dists = annotate_circle_distances(p4, centers, expected)
                            processed = p4
                            detected = (len(selected_xs) >= expected)
                            detected_name = f"Bottom_Circles:{len(selected_xs)}"
                            info = {"count": len(selected_xs), "distances_px": dists}
            else:
                # no templates, try top->side->bottom
                p2, circles = detect_top_circles(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'median', blur_ksize=max(3, blur_k | 1))
                centers = [(x, y) for (x, y, r) in circles]
                p2, selected_xs, dists = annotate_circle_distances(p2, centers, expected)
                if len(selected_xs) >= expected:
                    processed = p2
                    detected = True
                    detected_name = f"Top_Circles:{len(selected_xs)}"
                    info = {"count": len(selected_xs), "distances_px": dists}
                else:
                    p3, xs = detect_side_lines_vertical(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'gaussian', blur_ksize=max(3, blur_k | 1))
                    p3, selected_xs, dists = annotate_vertical_distances(p3, xs, expected)
                    if len(selected_xs) >= expected:
                        processed = p3
                        detected = True
                        detected_name = f"Side_VerticalLines:{len(selected_xs)}"
                        info = {"count": len(selected_xs), "distances_px": dists}
                    else:
                        p4, circles = detect_bottom_circles(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'median', blur_ksize=max(3, blur_k | 1))
                        centers = [(x, y) for (x, y, r) in circles]
                        p4, selected_xs, dists = annotate_circle_distances(p4, centers, expected)
                        processed = p4
                        detected = (len(selected_xs) >= expected)
                        detected_name = f"Bottom_Circles:{len(selected_xs)}"
                        info = {"count": len(selected_xs), "distances_px": dists}

        # show processed and pass/fail
        self.processed_image = processed
        self.show_processed(processed)

        if detected:
            self.lbl_passfail.setText(f"Status: PASS ({detected_name})")
            self.lbl_passfail.setStyleSheet("color: green; font-weight: bold; font-size: 16px;")
            # log detection details
            try:
                self.update_status(f"Detected -> {detected_name}. Info: {info}")
            except Exception:
                pass
        else:
            self.lbl_passfail.setText("Status: FAIL")
            self.lbl_passfail.setStyleSheet("color: red; font-weight: bold; font-size: 16px;")
            self.update_status(f"No detection ({detected_name})")

    def closeEvent(self, event):
        self.stop_rtsp()
        event.accept()


# ---------- Run app ----------

def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
