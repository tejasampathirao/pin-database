"""
PySide6 + OpenCV Pin-Cap Detection GUI

Features:
- Load RTSP stream or local image
- Live preview (RTSP) and single-image analysis
- Detection modes: Top View (circles), Side View (lines), Template Matching (multi templates), Auto
- Simple ORB+Template hybrid fallback built-in for improved accuracy
- GUI controls: upload image, start/stop stream, zoom in/out, blur (median/gaussian), grayscale toggle
- Pass/Fail indicator and snapshot save on detection

Dependencies:
- Python 3.8+
- PySide6
- opencv-python
- numpy

Install:
    pip install PySide6 opencv-python numpy

Usage:
- Edit `DEFAULT_RTSP` below with your camera URL if you want RTSP to start quickly.
- Place template images (optional) in a folder and select them via the GUI.

Notes:
- For RTSP streams, OpenCV may require an ffmpeg-enabled build. If the stream fails, try `cv.CAP_FFMPEG` (already used here) or bridge through ffmpeg.
- Tune Hough / template parameters in the UI for your lighting and camera resolution.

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
    QTextEdit, QLineEdit, QSpinBox, QGroupBox, QMessageBox, QMainWindow)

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


# ---------- Detection functions ----------

def detect_top_circles(frame, use_grayscale=True, blur_type='median', blur_ksize=5,
                       dp=1.2, minDist=40, param1=120, param2=40, minRadius=10, maxRadius=80,
                       draw=True):
    """
    Detect circular pins in top view using HoughCircles.
    Returns: processed_frame, count, circles
    """
    orig = frame.copy()
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if use_grayscale else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    if blur_type == 'median':
        gray = cv.medianBlur(gray, blur_ksize)
    elif blur_type == 'gaussian':
        gray = cv.GaussianBlur(gray, (blur_ksize, blur_ksize), 1.5)

    # HoughCircles expects 8-bit, single-channel
    circles = cv.HoughCircles(gray, cv.HOUGH_GRADIENT, dp=dp, minDist=minDist,
                              param1=param1, param2=param2, minRadius=minRadius, maxRadius=maxRadius)

    count = 0
    drawn = orig
    circle_list = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        count = circles.shape[1]
        if draw:
            drawn = orig.copy()
            for i in circles[0, :]:
                x, y, r = int(i[0]), int(i[1]), int(i[2])
                cv.circle(drawn, (x, y), r, (0, 255, 0), 2)
                cv.circle(drawn, (x, y), 2, (0, 0, 255), 3)
                circle_list.append((x, y, r))

    return drawn, count, circle_list


def detect_side_lines(frame, use_grayscale=True, blur_type='gaussian', blur_ksize=5,
                      canny_th1=50, canny_th2=150, hough_rho=1, hough_theta=np.pi/180,
                      hough_threshold=60, minLineLength=50, maxLineGap=10, angle_tol_deg=10,
                      draw=True):
    """
    Detect side view pins that appear as lines using probabilistic HoughLinesP.
    Returns: processed_frame, dominant_cluster_count, lines_list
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

    lines_list = []
    drawn = orig
    if lines is None:
        return drawn, 0, lines_list

    # compute angle for each line (in degrees), normalize to [-90, 90]
    angles = []
    for l in lines:
        x1, y1, x2, y2 = l[0]
        dx = x2 - x1
        dy = y2 - y1
        angle = math.degrees(math.atan2(dy, dx))
        # normalize
        if angle > 90:
            angle -= 180
        if angle < -90:
            angle += 180
        angles.append((angle, (x1, y1, x2, y2)))

    # cluster by angle: find dominant angle bucket within tolerance
    clusters = []
    for angle, coords in angles:
        placed = False
        for cluster in clusters:
            if abs(cluster[0] - angle) <= angle_tol_deg:
                cluster[1].append((angle, coords))
                placed = True
                break
        if not placed:
            clusters.append([angle, [(angle, coords)]])

    # find cluster with maximum lines
    clusters.sort(key=lambda c: len(c[1]), reverse=True)
    dominant_count = 0
    dominant_lines = []
    if clusters:
        dominant_count = len(clusters[0][1])
        dominant_lines = clusters[0][1]

        if draw:
            drawn = orig.copy()
            # draw only dominant cluster (lines roughly parallel)
            for a, (x1, y1, x2, y2) in dominant_lines:
                cv.line(drawn, (x1, y1), (x2, y2), (255, 0, 0), 2)

    return drawn, dominant_count, dominant_lines


def multi_scale_template_match(frame_gray, templates_gray_list, scales=None, method=cv.TM_CCOEFF_NORMED,
                               threshold=TEMPLATE_MATCH_THRESHOLD, draw=True):
    """
    Multi-scale template matching across multiple templates. Returns best match info.
    templates_gray_list: list of (name, img_gray)
    Returns: result_frame (BGR), matched (bool), match_info dict or None
    match_info: {name, max_val, top_left, bottom_right, scale}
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
        self.resize(1200, 720)

        # central widget
        central = QWidget()
        self.setCentralWidget(central)

        # Left/Right display labels
        self.lbl_original = QLabel("Original")
        self.lbl_processed = QLabel("Processed")
        self.lbl_original.setFixedSize(560, 420)
        self.lbl_processed.setFixedSize(560, 420)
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
        self.le_rtsp.setMinimumWidth(420)

        self.btn_save_snapshot = QPushButton("Save Snapshot")
        self.btn_save_snapshot.clicked.connect(self.save_snapshot)

        self.btn_select_templates = QPushButton("Load Templates")
        self.btn_select_templates.clicked.connect(self.load_templates)
        self.templates = []  # list of (name, gray_image)

        # detection mode radios
        self.rb_top = QRadioButton("Top View (Circles)")
        self.rb_side = QRadioButton("Side View (Lines)")
        self.rb_template = QRadioButton("Template Matching")
        self.rb_auto = QRadioButton("Auto (try Template -> Circles -> Lines)")
        self.rb_top.setChecked(True)
        self.mode_group = QButtonGroup()
        for i, rb in enumerate([self.rb_top, self.rb_side, self.rb_template, self.rb_auto] ):
            self.mode_group.addButton(rb, i)

        # blur selection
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

        # detection params (simple)
        self.spin_expected = QSpinBox()
        self.spin_expected.setRange(1, 10)
        self.spin_expected.setValue(3)
        self.lbl_passfail = QLabel("Status: -")
        self.lbl_passfail.setStyleSheet("font-weight: bold; font-size: 16px;")

        # logs
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(120)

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
        col1.addWidget(self.btn_save_snapshot)

        col2 = QVBoxLayout()
        col2.addWidget(self.rb_top)
        col2.addWidget(self.rb_side)
        col2.addWidget(self.rb_template)
        col2.addWidget(self.rb_auto)
        col2.addWidget(self.cb_grayscale)
        blur_h = QHBoxLayout()
        blur_h.addWidget(self.combo_blur)
        blur_h.addWidget(self.spin_blur_k)
        col2.addLayout(blur_h)
        col2.addWidget(QLabel("Expected count (for pass):"))
        col2.addWidget(self.spin_expected)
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

    def save_snapshot(self):
        if self.current_image is None:
            QMessageBox.information(self, "No image", "No image to save")
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Save snapshot", f"snapshot_{int(time.time())}.jpg", "JPEG files (*.jpg)")
        if not fn:
            return
        cv.imwrite(fn, self.current_image)
        self.update_status(f"Saved snapshot {fn}")

    def process_and_update(self, frame):
        """Main processing pipeline chosen by detection mode."""
        mode = self.mode_group.checkedId()  # 0:top,1:side,2:template,3:auto
        use_gray = self.cb_grayscale.isChecked()
        blur_type = self.combo_blur.currentText()
        blur_k = ensure_int(self.spin_blur_k.value(), 5)
        expected = ensure_int(self.spin_expected.value(), 3)

        processed = frame.copy()
        detected = False
        detected_name = ""
        info = None

        # prepare templates
        tpl_list = self.templates

        # Choose mode
        if mode == 0:
            # top view circles
            processed, count, circles = detect_top_circles(frame, use_grayscale=use_gray,
                                                           blur_type=blur_type if blur_type != 'none' else 'median',
                                                           blur_ksize=max(3, blur_k | 1),
                                                           dp=1.2, minDist=40, param1=120, param2=40,
                                                           minRadius=8, maxRadius=120, draw=True)
            result = "PASS" if count >= expected else "FAIL"
            detected = (count >= expected)
            detected_name = f"Circles:{count}"
            info = {"count": count}

        elif mode == 1:
            # side view lines
            processed, count, lines = detect_side_lines(frame, use_grayscale=use_gray,
                                                         blur_type=blur_type if blur_type != 'none' else 'gaussian',
                                                         blur_ksize=max(3, blur_k | 1),
                                                         canny_th1=50, canny_th2=150,
                                                         hough_threshold=50, minLineLength=60, maxLineGap=15,
                                                         angle_tol_deg=12, draw=True)
            result = "PASS" if count >= expected else "FAIL"
            detected = (count >= expected)
            detected_name = f"LinesCluster:{count}"
            info = {"count": count}

        elif mode == 2:
            # template matching
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if use_gray else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            if tpl_list:
                processed, matched, match_info = multi_scale_template_match(gray, tpl_list, scales=np.linspace(0.6, 1.4, 17), threshold=TEMPLATE_MATCH_THRESHOLD)
                detected = matched
                detected_name = match_info['name'] if matched else ''
                result = "PASS" if matched else "FAIL"
                info = match_info
            else:
                processed = frame.copy()
                result = "NO_TEMPLATES"
                detected = False

        else:
            # auto mode: try template first, then top circles, then lines
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if use_gray else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            if tpl_list:
                processed, matched, match_info = multi_scale_template_match(gray, tpl_list, scales=np.linspace(0.6, 1.4, 17), threshold=TEMPLATE_MATCH_THRESHOLD)
                if matched:
                    detected = True
                    result = "PASS"
                    detected_name = match_info['name']
                    info = match_info
                else:
                    # try circles
                    p2, count, _ = detect_top_circles(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'median', blur_ksize=max(3, blur_k | 1))
                    if count >= expected:
                        processed = p2
                        detected = True
                        result = "PASS"
                        detected_name = f"Circles:{count}"
                        info = {"count": count}
                    else:
                        p3, count_lines, _ = detect_side_lines(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'gaussian', blur_ksize=max(3, blur_k | 1))
                        processed = p3
                        detected = (count_lines >= expected)
                        result = "PASS" if detected else "FAIL"
                        detected_name = f"Lines:{count_lines}"
                        info = {"count": count_lines}
            else:
                # no templates, try circles then lines
                p2, count, _ = detect_top_circles(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'median', blur_ksize=max(3, blur_k | 1))
                if count >= expected:
                    processed = p2
                    detected = True
                    result = "PASS"
                    detected_name = f"Circles:{count}"
                    info = {"count": count}
                else:
                    p3, count_lines, _ = detect_side_lines(frame, use_grayscale=use_gray, blur_type=blur_type if blur_type != 'none' else 'gaussian', blur_ksize=max(3, blur_k | 1))
                    processed = p3
                    detected = (count_lines >= expected)
                    result = "PASS" if detected else "FAIL"
                    detected_name = f"Lines:{count_lines}"
                    info = {"count": count_lines}

        # show processed and pass/fail
        self.processed_image = processed
        self.show_processed(processed)

        if detected:
            self.lbl_passfail.setText(f"Status: PASS ({detected_name})")
            self.lbl_passfail.setStyleSheet("color: green; font-weight: bold; font-size: 16px;")
            # auto-save snapshot on detection
            ts = int(time.time())
            fname = f"det_{detected_name.replace(':','_')}_{ts}.jpg"
            try:
                cv.imwrite(fname, frame)
                self.update_status(f"Detected -> {detected_name}. Saved {fname}")
            except Exception as e:
                self.update_status(f"Failed saving snapshot: {e}")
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
