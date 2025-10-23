# s398_with_centroid_check.py
import sys
import os
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QFileDialog, QMessageBox
)
from PySide6.QtCore import Qt

class PerfectS398Detector:
    def __init__(self):
        # NOTE: target_pcd originally provided in your code (11.66)
        # kept for compatibility but not used for centroid-vs-circle check.
        self.target_pcd = 11.66
        self.tolerance = 0.13

        # IMPORTANT: set this to your calibrated mm-per-pixel scale.
        # Example: if 1 pixel = 0.01 mm then scale_mm_per_px = 0.01
        # You MUST set this to your real calibration value for mm checks to be meaningful.
        self.scale_mm_per_px = 0.01  # <<--- CHANGE THIS to actual mm/px

        # pixel tolerance computed from mm tolerance (0.18 mm)
        self.mm_tolerance = 0.18
        self.px_tolerance = self.mm_tolerance / self.scale_mm_per_px

    def preprocess_image(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        filtered = cv2.medianBlur(gray, 5)
        enhanced = cv2.equalizeHist(filtered)
        return enhanced

    def detect_pins(self, img):
        processed = self.preprocess_image(img)
        circles = cv2.HoughCircles(
            processed, cv2.HOUGH_GRADIENT, dp=1, minDist=70,
            param1=120, param2=50, minRadius=10, maxRadius=60
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")

            if len(circles) > 3:
                scores = []
                for (x, y, r) in circles:
                    y0 = max(0, y - r); y1 = min(processed.shape[0], y + r)
                    x0 = max(0, x - r); x1 = min(processed.shape[1], x + r)
                    roi = processed[y0:y1, x0:x1]
                    if roi.size > 0:
                        edges = cv2.Canny(roi, 50, 150)
                        scores.append(np.sum(edges))
                    else:
                        scores.append(0)

                top3 = np.argsort(scores)[-3:]
                circles = circles[top3]

            return circles
        return None

    def calculate_distances(self, pins):
        distances = []
        for i in range(len(pins)):
            for j in range(i + 1, len(pins)):
                x1, y1 = pins[i][:2]
                x2, y2 = pins[j][:2]
                dist = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                distances.append(dist)
        return distances

    def find_outer_circle(self, img_bgr):
        """Find largest contour and return minEnclosingCircle (cx,cy,r)."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7,7), 0)

        # adaptive threshold + morphological clean to get object silhouette robustly
        _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # We expect object to be brighter or darker; try invert if needed so object is white
        # Check which area is larger: white or black; keep white as object
        white_area = np.sum(thr == 255)
        black_area = np.sum(thr == 0)
        if black_area < white_area:
            # OK: object likely white on dark => thr already has object as white
            cleaned = thr
        else:
            # invert to make object white
            cleaned = cv2.bitwise_not(thr)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, cleaned

        # Choose largest contour by area (assumed outer object)
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        h,w = img_bgr.shape[:2]
        # sanity: require reasonable area (not tiny)
        if area < (0.01 * w * h):
            return None, cleaned

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        return (int(round(cx)), int(round(cy)), int(round(radius))), cleaned

    def process_image(self, image_path):
        print(f"\n🔍 Processing: {os.path.basename(image_path)}")
        img = cv2.imread(image_path)
        if img is None:
            return None, "❌ Could not load image!"

        result_img = img.copy()
        pins = self.detect_pins(img)

        if pins is None or len(pins) < 3:
            return result_img, "❌ Could not detect 3 pins!"

        # draw pins
        for i, (x, y, r) in enumerate(pins):
            cv2.circle(result_img, (int(x), int(y)), int(r), (0, 255, 0), 3)
            cv2.circle(result_img, (int(x), int(y)), 3, (0, 0, 255), -1)
            cv2.putText(result_img, f"Pin{i + 1}", (int(x) - 25, int(y) - int(r) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # compute triangle centroid (average of centers)
        xs = [int(p[0]) for p in pins[:3]]
        ys = [int(p[1]) for p in pins[:3]]
        cx = int(round(sum(xs) / 3.0))
        cy = int(round(sum(ys) / 3.0))

        # find outer circle center
        outer_circle, cleaned_mask = self.find_outer_circle(img)
        if outer_circle is None:
            # draw centroid anyway and return
            cv2.circle(result_img, (cx, cy), 6, (0, 0, 255), -1)
            cv2.putText(result_img, "Outer circle: NOT found", (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            return result_img, "❌ Outer circle not found — cannot compute centroid distance"

        ox, oy, orad = outer_circle

        # compute distance in pixels
        dist_px = float(np.hypot(float(ox - cx), float(oy - cy)))
        # compute in mm using scale; be sure user set correct scale_mm_per_px
        dist_mm = dist_px * float(self.scale_mm_per_px)

        # status check against 0.18 mm
        status = "OK" if dist_mm <= self.mm_tolerance else "NG"
        color = (0, 255, 0) if status == "OK" else (0, 0, 255)

        # draw visuals
        # centroid (triangle)
        cv2.circle(result_img, (cx, cy), 6, (0, 0, 255), -1)
        cv2.putText(result_img, "Centroid", (cx + 8, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        # outer circle center + circle
        cv2.circle(result_img, (ox, oy), 6, (255, 0, 0), -1)
        cv2.putText(result_img, "CircleCtr", (ox + 8, oy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
        cv2.circle(result_img, (ox, oy), int(orad), (200,200,0), 2)

        # connecting line + annotation
        cv2.line(result_img, (cx, cy), (ox, oy), (0, 255, 255), 2)
        cv2.putText(result_img, f"Dist: {dist_px:.2f}px / {dist_mm:.3f}mm",
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
        cv2.putText(result_img, f"Tol: {self.mm_tolerance:.3f}mm -> {status}",
                    (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)

        # annotate pairwise pin distances & average (kept from original)
        distances = self.calculate_distances(pins)
        avg_distance = np.mean(distances)
        pin_pairs = [(0,1),(1,2),(0,2)]
        for i,(p1,p2) in enumerate(pin_pairs):
            x1,y1 = int(pins[p1][0]), int(pins[p1][1])
            x2,y2 = int(pins[p2][0]), int(pins[p2][1])
            mid_x, mid_y = (x1 + x2)//2, (y1 + y2)//2
            cv2.line(result_img,(x1,y1),(x2,y2),(255,0,255),2)
            cv2.putText(result_img, f"{distances[i]:.1f}px", (mid_x-20, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,255), 2)

        cv2.putText(result_img, f"Pins: {len(pins)}/3", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(result_img, f"Avg Distance: {avg_distance:.2f}px", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        msg = f"CentroidDist: {dist_mm:.3f} mm ({dist_px:.2f} px) -> {status}"
        print("📏", msg)
        return result_img, f"✅ {msg}"

class S398App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Perfect S398 Pin Detector")
        self.detector = PerfectS398Detector()
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout()

        self.upload_btn = QPushButton("Upload Image")
        self.quit_btn = QPushButton("Quit")

        self.upload_btn.clicked.connect(self.upload_image)
        self.quit_btn.clicked.connect(self.close)

        layout.addWidget(self.upload_btn)
        layout.addWidget(self.quit_btn)
        layout.setAlignment(Qt.AlignTop)

        self.setLayout(layout)
        self.setFixedSize(900, 700)  # keep window comfortably larger than displayed image

    def upload_image(self):
        file_dialog = QFileDialog(self, "Select S398 Terminal Image")
        file_dialog.setNameFilters(["Images (*.jpg *.jpeg *.png *.bmp *.tiff)", "All files (*)"])
        if file_dialog.exec():
            file_path = file_dialog.selectedFiles()[0]
            self.process_image(file_path)

    def process_image(self, file_path):
        result_img, message = self.detector.process_image(file_path)
        if result_img is not None:
            # scale to fit window while keeping aspect ratio
            max_w, max_h = 800, 600
            h, w = result_img.shape[:2]
            scale = min(float(max_w) / w, float(max_h) / h, 1.0)
            if scale < 1.0:
                new_w = int(round(w * scale))
                new_h = int(round(h * scale))
                result_img = cv2.resize(result_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

            window_name = f"S398 Detection - {os.path.basename(file_path)}"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow(window_name, result_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

            # show message box with final result summary
            QMessageBox.information(self, "Result", message)
        else:
            QMessageBox.critical(self, "Error", message)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = S398App()
    window.show()
    sys.exit(app.exec())
