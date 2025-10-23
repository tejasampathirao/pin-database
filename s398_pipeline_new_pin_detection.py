# s398_maskrcnn_gui.py
# PySide6 GUI + Mask R-CNN (optional) + OpenCV fallback detection for S398 pins (top/bottom/side)
# Save as s398_maskrcnn_gui.py and run: python s398_maskrcnn_gui.py
# Requirements: pip install opencv-python-headless numpy PySide6

import sys
import os
import math
from pathlib import Path
import cv2
import numpy as np
from typing import List, Tuple, Optional

# GUI
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QTextEdit, QVBoxLayout, QWidget, QFrame, QMessageBox,
    QComboBox, QCheckBox
)

# --------------------------- Detector Class ---------------------------
class S398Detector:
    def __init__(self,
                 mask_model_pb: Optional[str] = None,
                 mask_model_pbtxt: Optional[str] = None,
                 use_maskrcnn: bool = True):
        self.target_pcd_mm = 11.66
        self.tolerance_mm = 0.13
        self.mm_per_px = None
        self.blurring = "median"  # or "gaussian"
        self.use_maskrcnn = use_maskrcnn
        self.net = None
        if mask_model_pb and mask_model_pbtxt and use_maskrcnn:
            if Path(mask_model_pb).exists() and Path(mask_model_pbtxt).exists():
                try:
                    self.net = cv2.dnn.readNetFromTensorflow(mask_model_pb, mask_model_pbtxt)
                    print("Mask R-CNN model loaded.")
                except Exception as e:
                    print("Failed to load Mask R-CNN:", e)
                    self.net = None
            else:
                print("Mask R-CNN model files not found, falling back to OpenCV detector.")
        else:
            print("Mask R-CNN not configured or disabled; using OpenCV detector fallback.")

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.blurring == "median":
            g = cv2.medianBlur(gray, 5)
        else:
            g = cv2.GaussianBlur(gray, (5,5), 0)
        g = cv2.equalizeHist(g)
        return g

    # ---------------- Mask R-CNN path: get candidate masks & boxes ----------------
    def _maskrcnn_detect(self, img: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int,int,int,int]]]:
        """
        Returns list of (mask_binary, bbox) for candidate detections.
        This uses the loaded TensorFlow Mask-RCNN network (if available).
        """
        if self.net is None:
            return []

        H, W = img.shape[:2]
        blob = cv2.dnn.blobFromImage(img, swapRB=True, crop=False)
        self.net.setInput(blob)
        try:
            boxes, masks = self.net.forward(["detection_out_final", "detection_masks"])
        except Exception:
            # some OpenCV builds use different output names
            out = self.net.forward()
            # try automatic fallback - but if fails, return empty
            return []

        detections = []
        # boxes shape: [1,1,N,7], masks shape: [1, N, mask_h, mask_w]
        boxes = boxes[0,0]  # N x 7
        masks = masks[0]    # N x mask_h x mask_w
        for i in range(boxes.shape[0]):
            conf = boxes[i,2]
            if conf < 0.4:  # threshold; tune as needed
                continue
            x1 = int(boxes[i,3] * W)
            y1 = int(boxes[i,4] * H)
            x2 = int(boxes[i,5] * W)
            y2 = int(boxes[i,6] * H)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W-1, x2), min(H-1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            mask_raw = masks[i]
            # resize mask to bbox size
            mask_resized = cv2.resize(mask_raw, (x2-x1+1, y2-y1+1))
            mask_bin = (mask_resized > 0.35).astype(np.uint8)  # threshold
            # expand to full image
            full_mask = np.zeros((H, W), dtype=np.uint8)
            full_mask[y1:y2+1, x1:x2+1] = mask_bin
            detections.append((full_mask, (x1, y1, x2-x1+1, y2-y1+1)))
        return detections

    # ---------------- Fallback detector: Hough + mask filtering ----------------
    def _fallback_detect_circles(self, img: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int,int,int,int]]]:
        """
        Use HoughCircles to find circular regions, then build binary mask rois for each circle.
        Returns list similar to maskrcnn path.
        """
        gray = self._preprocess(img)
        # try to detect circles at multiple scales (tuned for your images)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.0, minDist=50,
                                   param1=120, param2=36, minRadius=12, maxRadius=80)
        results = []
        H,W = gray.shape
        if circles is None:
            return results
        circles = np.round(circles[0]).astype(int)
        # score by edge strength and circularity
        edges_full = cv2.Canny(gray, 50, 150)
        for (x,y,r) in circles:
            x1 = max(0, x-r); x2 = min(W-1, x+r)
            y1 = max(0, y-r); y2 = min(H-1, y+r)
            roi = gray[y1:y2+1, x1:x2+1]
            if roi.size == 0:
                continue
            # mask by simple thresholding in roi center
            ret, th = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            th = cv2.bitwise_not(th)
            # keep only central connected component
            cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            # circularity and solidity checks
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True)
            circularity = (4 * math.pi * area / (peri*peri)) if peri>0 else 0
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull) if hull is not None else 0
            solidity = (area/hull_area) if hull_area>0 else 0
            # boundary checks
            if circularity < 0.25 or solidity < 0.5:
                continue
            mask_local = np.zeros_like(roi, dtype=np.uint8)
            cv2.drawContours(mask_local, [c], -1, 255, -1)
            full_mask = np.zeros((H,W), dtype=np.uint8)
            full_mask[y1:y2+1, x1:x2+1] = mask_local
            results.append((full_mask, (x1, y1, x2-x1+1, y2-y1+1)))
        return results

    # ---------------- Filtering masks to keep only circular pins ----------------
    def _mask_shape_filter(self, mask: np.ndarray, min_area=50, min_circ=0.25, min_solidity=0.5) -> bool:
        """
        True if mask corresponds to a valid pin-like shape.
        """
        cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return False
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < min_area:
            return False
        peri = cv2.arcLength(c, True)
        circ = (4*math.pi*area/(peri*peri)) if peri>0 else 0
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull) if hull is not None else 0
        solidity = (area/hull_area) if hull_area>0 else 0
        return (circ >= min_circ) and (solidity >= min_solidity)

    # ---------------- Main detection API ----------------
    def detect_pins_top(self, img: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int,int,int]]]:
        """
        Detect top/bottom pins. Returns annotated image and list of pin centers (x,y,r).
        Uses Mask R-CNN when available, otherwise fallback Hough method.
        """
        H,W = img.shape[:2]
        detections = []
        if self.net is not None:
            try:
                detections = self._maskrcnn_detect(img)
            except Exception as e:
                print("Mask-RCNN failed during forward:", e)
                detections = []
        if not detections:
            detections = self._fallback_detect_circles(img)

        # filter masks by shape and score, get centroid & radius
        pins = []
        for mask, bbox in detections:
            if self._mask_shape_filter(mask, min_area=80, min_circ=0.25, min_solidity=0.55):
                # compute centroid and approximate radius
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = max(cnts, key=cv2.contourArea)
                M = cv2.moments(c)
                if M['m00'] == 0:
                    continue
                cx = int(M['m10']/M['m00']); cy = int(M['m01']/M['m00'])
                area = cv2.contourArea(c)
                r = int(math.sqrt(area/math.pi)) + 2
                pins.append((cx, cy, r))

        # if more than 3, pick top 3 by area
        if len(pins) > 3:
            # score by radius (proxy for area)
            pins = sorted(pins, key=lambda x: -x[2])[:3]

        # sort left-to-right for stable indexing
        pins = sorted(pins, key=lambda p: p[0])
        # annotate
        annotated = img.copy()
        for i, (cx,cy,r) in enumerate(pins):
            cv2.circle(annotated, (cx,cy), r, (0,255,0), 2)
            cv2.circle(annotated, (cx,cy), 3, (0,0,255), -1)
            cv2.putText(annotated, f"P{i+1}", (cx-18, cy-r-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        # compute distances and angles if 3 pins
        metrics = {}
        if len(pins) == 3:
            centers = [(p[0], p[1]) for p in pins]
            pairs = [(0,1),(1,2),(0,2)]
            distances_px = []
            for (i,j) in pairs:
                x1,y1 = centers[i]; x2,y2 = centers[j]
                d = math.hypot(x2-x1, y2-y1)
                distances_px.append(d)
                mx,my = (x1+x2)//2, (y1+y2)//2
                cv2.line(annotated,(x1,y1),(x2,y2),(255,0,255),1)
                cv2.putText(annotated, f"{d:.1f}px", (mx-20,my), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255),1)

            # angles using cosine rule
            def angle_at(a,b,c):
                # angle at b given points a,b,c
                BA = (a[0]-b[0], a[1]-b[1])
                BC = (c[0]-b[0], c[1]-b[1])
                num = BA[0]*BC[0] + BA[1]*BC[1]
                den = math.hypot(*BA)*math.hypot(*BC)
                if den == 0: return 0.0
                val = max(-1.0, min(1.0, num/den))
                return math.degrees(math.acos(val))
            angs = [angle_at(centers[(i-1)%3], centers[i], centers[(i+1)%3]) for i in range(3)]
            for i,ang in enumerate(angs):
                cv2.putText(annotated, f"{ang:.1f}deg", (pins[i][0]+8, pins[i][1]+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),1)
            metrics['distances_px'] = distances_px
            metrics['angles_deg'] = angs

            # compute mm per px from expected PCD (use mean of distances)
            mean_px = np.mean(distances_px)
            if mean_px > 0:
                self.mm_per_px = self.target_pcd_mm / mean_px
                metrics['distances_mm'] = [d * self.mm_per_px for d in distances_px]
                metrics['mm_per_px'] = self.mm_per_px

        return annotated, pins, metrics

    # ---------------- Side view detection ----------------
    def detect_side_heights(self, img: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int,int,int,int,float]]]:
        """
        For side images detect the 3 vertical pins and compute heights (top-tip to base) in px and mm.
        Returns annotated image and list of pin_results: (cx, top_y, base_y, height_px, height_mm_or_None)
        """
        H,W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(gray, 5) if self.blurring=='median' else cv2.GaussianBlur(gray,(5,5),0)
        # Sobel x to find vertical edges
        sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
        col_strength = np.sum(np.abs(sobelx), axis=0)
        # smooth
        col_strength = cv2.GaussianBlur(col_strength.reshape(1,-1).astype(np.float32),(1,25),0).flatten()
        # find peaks
        peak_idxs = np.argsort(col_strength)[-6:]  # top peaks
        peak_idxs = sorted([int(p) for p in peak_idxs])
        # cluster them
        clusters = []
        for p in peak_idxs:
            if not clusters or p - clusters[-1][-1] > max(8, W//100):
                clusters.append([p])
            else:
                clusters[-1].append(p)
        centers = [int(np.mean(c)) for c in clusters]
        # if more than 3 keep best 3 by local strength
        if len(centers) > 3:
            scored = [(np.sum(col_strength[max(0,c-6):min(W,c+6)]), c) for c in centers]
            scored = sorted(scored, key=lambda x: -x[0])[:3]
            centers = sorted([c for _,c in scored])
        # if fewer than 3, fallback to Hough lines
        if len(centers) < 3:
            edges = cv2.Canny(blur, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, math.pi/180, threshold=40, minLineLength=max(20,H//6), maxLineGap=10)
            xs = []
            if lines is not None:
                for l in lines:
                    x1,y1,x2,y2 = l[0]
                    if abs(x2-x1) < abs(y2-y1)*0.6:  # mostly vertical
                        xs.append((x1+x2)//2)
            if xs:
                centers = sorted(list(set(xs)))[:3]
        # final ensure we have 3 centers (pad with equally spaced)
        if len(centers) < 3:
            while len(centers) < 3:
                centers.append(int(W*(len(centers)+1)/4))
            centers = sorted(centers)

        pin_results = []
        annotated = img.copy()
        for cx in centers[:3]:
            # narrow ROI around cx
            half = max(6, W//60)
            lx, rx = max(0, cx-half), min(W, cx+half)
            roi = blur[:, lx:rx]
            # adaptive threshold
            _, th = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            th = cv2.bitwise_not(th)
            # find largest tall contour
            cnts,_ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None; best_h = 0
            for c in cnts:
                x,y,wc,hc = cv2.boundingRect(c)
                if hc > best_h and wc < (rx-lx)*0.9 and hc > 6:
                    best = (x,y,wc,hc); best_h = hc
            if best:
                x,y,wc,hc = best
                top_y = y
                base_y = y+hc-1
            else:
                # fallback columns
                col_mean = np.mean(roi, axis=1)
                norm = (col_mean - np.min(col_mean)) / (np.ptp(col_mean)+1e-8)
                # find first location from top where norm < 0.9
                top_y = 0
                for i,v in enumerate(norm):
                    if v < 0.9:
                        top_y = i
                        break
                base_y = H-1
                for i,v in enumerate(norm[::-1]):
                    if v < 0.9:
                        base_y = H-1 - i
                        break
            hpx = base_y - top_y
            hmm = (hpx * self.mm_per_px) if (self.mm_per_px is not None) else None
            pin_results.append((cx, top_y, base_y, hpx, hmm))
            # annotate
            cv2.line(annotated, (cx, top_y), (cx, base_y), (255,0,0), 2)
            cv2.circle(annotated, (cx, top_y), 4, (0,0,255), -1)
            cv2.circle(annotated, (cx, base_y), 4, (0,255,0), -1)
            txt = f"{hpx}px" + (f" / {hmm:.2f}mm" if hmm is not None else "")
            cv2.putText(annotated, txt, (cx+6, (top_y+base_y)//2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

        return annotated, pin_results

# --------------------------- GUI ---------------------------
def cv2_to_qpixmap(bgr_img: np.ndarray, target_w: int, target_h: int) -> QPixmap:
    if bgr_img is None:
        return QPixmap()
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    h,w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    if target_w>0 and target_h>0:
        pix = pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return pix

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("S398 Detector - MaskRCNN + OpenCV fallback")
        # model files (edit paths if you have other names)
        model_pb = str(Path("models/mask_rcnn_inception_v2_coco_2018_01_28/frozen_inference_graph.pb"))
        model_pbtxt = str(Path("models/mask_rcnn_inception_v2_coco_2018_01_28.pbtxt"))
        self.detector = S398Detector(mask_model_pb=model_pb, mask_model_pbtxt=model_pbtxt)
        self._build_ui()
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        # controls
        ctrl_row = QHBoxLayout()
        self.btn_load = QPushButton("Load Images")
        self.btn_load.clicked.connect(self.load_images)
        ctrl_row.addWidget(self.btn_load)
        self.blur_combo = QComboBox()
        self.blur_combo.addItems(["median","gaussian"])
        self.blur_combo.currentTextChanged.connect(self.set_blur)
        ctrl_row.addWidget(QLabel("Blur:"))
        ctrl_row.addWidget(self.blur_combo)
        self.chk_maskrcnn = QCheckBox("Use Mask-RCNN if available")
        self.chk_maskrcnn.setChecked(True)
        self.chk_maskrcnn.stateChanged.connect(self.toggle_maskrcnn)
        ctrl_row.addWidget(self.chk_maskrcnn)
        layout.addLayout(ctrl_row)

        # image display
        row = QHBoxLayout()
        self.lbl_orig = QLabel("Original")
        self.lbl_orig.setMinimumSize(480,360)
        self.lbl_orig.setStyleSheet("background:#111; color:#fff")
        row.addWidget(self.lbl_orig)
        self.lbl_det = QLabel("Detected")
        self.lbl_det.setMinimumSize(480,360)
        self.lbl_det.setStyleSheet("background:#111; color:#fff")
        row.addWidget(self.lbl_det)
        layout.addLayout(row)

        # log
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log)
        self.resize(1100,800)

    def set_blur(self, val):
        self.detector.blurring = val
        self.log.append(f"[INFO] blur set to {val}")

    def toggle_maskrcnn(self, state):
        self.detector.use_maskrcnn = (state==Qt.Checked)
        if not self.detector.use_maskrcnn:
            self.detector.net = None
        self.log.append(f"[INFO] use_maskrcnn set to {self.detector.use_maskrcnn}")

    def load_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select images", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff);;All Files (*)")
        if not paths:
            return
        for p in paths:
            self.process_single_image(p)

    def process_single_image(self, p: str):
        if not os.path.isfile(p):
            self.log.append(f"[ERROR] not found: {p}")
            return
        img = cv2.imread(p)
        if img is None:
            self.log.append(f"[ERROR] cannot read {p}")
            return
        self.lbl_orig.setPixmap(cv2_to_qpixmap(img, self.lbl_orig.width(), self.lbl_orig.height()))
        # decide view: try to auto-detect top vs side by aspect and visible pins
        h,w = img.shape[:2]
        view_guess = "top"
        if h < w and h/w < 0.9:
            view_guess = "top"
        else:
            # if image is tall-ish, might be side
            view_guess = "side"
        # try top detection first if guess top
        try:
            if view_guess == "top":
                det_img, pins, metrics = self.detector.detect_pins_top(img)
                if det_img is None or len(pins)==0:
                    # fallback to side check
                    det_img, side_results = self.detector.detect_side_heights(img)
                    self.display_side_results(p, det_img, side_results)
                else:
                    self.display_top_results(p, det_img, pins, metrics)
            else:
                det_img, side_results = self.detector.detect_side_heights(img)
                # if side detection produced odd results (e.g., tiny heights), try top
                avg_h = np.mean([r[3] for r in side_results]) if side_results else 0
                if avg_h < 6:
                    det_img_top, pins, metrics = self.detector.detect_pins_top(img)
                    if pins:
                        self.display_top_results(p, det_img_top, pins, metrics)
                    else:
                        self.display_side_results(p, det_img, side_results)
                else:
                    self.display_side_results(p, det_img, side_results)
        except Exception as e:
            self.log.append(f"[ERROR] processing {Path(p).name}: {e}")
            return

    def display_top_results(self, path, annotated_img, pins, metrics):
        self.lbl_det.setPixmap(cv2_to_qpixmap(annotated_img, self.lbl_det.width(), self.lbl_det.height()))
        fn = self.results_dir / (Path(path).stem + "_annotated_top.png")
        cv2.imwrite(str(fn), annotated_img)
        line = f"[TOP] {Path(path).name}: pins={len(pins)}"
        if metrics:
            dpx = metrics.get('distances_px',[])
            ang = metrics.get('angles_deg',[])
            mmperpx = metrics.get('mm_per_px', None)
            line += f" | distances(px)={[f'{d:.1f}' for d in dpx]}"
            if mmperpx:
                line += f" | distances(mm)={[f'{d*mmperpx:.3f}' for d in dpx]}"
            if ang:
                line += f" | angles(deg)={[f'{a:.1f}' for a in ang]}"
        self.log.append(line)
        QApplication.processEvents()

    def display_side_results(self, path, annotated_img, side_results):
        self.lbl_det.setPixmap(cv2_to_qpixmap(annotated_img, self.lbl_det.width(), self.lbl_det.height()))
        fn = self.results_dir / (Path(path).stem + "_annotated_side.png")
        cv2.imwrite(str(fn), annotated_img)
        line = f"[SIDE] {Path(path).name}:"
        for i,r in enumerate(side_results):
            cx, top, base, hpx, hmm = r
            line += f" Pin{i+1}: {hpx}px" + (f"/{hmm:.3f}mm " if hmm else " ")
        self.log.append(line)
        QApplication.processEvents()

# --------------------------- main ---------------------------
def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
