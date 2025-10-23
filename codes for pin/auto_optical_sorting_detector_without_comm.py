import sys
import os
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
    QFileDialog, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt


class PerfectS398Detector:
    def __init__(self):
        self.target_pcd = 11.66
        self.tolerance = 0.13

    def preprocess_image(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        filtered = cv2.medianBlur(gray, 5)
        enhanced = cv2.equalizeHist(filtered)
        return enhanced

    def detect_pins(self, img):
        processed = self.preprocess_image(img)
        circles = cv2.HoughCircles(
            processed, cv2.HOUGH_GRADIENT, dp=1, minDist=60,
            param1=120, param2=40, minRadius=20, maxRadius=80
        )
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            if len(circles) > 3:
                scores = []
                for (x, y, r) in circles:
                    roi = processed[max(0, y-r):min(processed.shape[0], y+r),
                                    max(0, x-r):min(processed.shape[1], x+r)]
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
            for j in range(i+1, len(pins)):
                x1, y1 = pins[i][:2]
                x2, y2 = pins[j][:2]
                dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                distances.append(dist)
        return distances

    def process_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return None, "❌ Could not load image!"

        result_img = img.copy()
        pins = self.detect_pins(img)

        if pins is None:
            return result_img, "❌ No pins detected!"

        num_pins = len(pins)
        for i, (x, y, r) in enumerate(pins):
            cv2.circle(result_img, (x, y), r, (0, 255, 0), 3)
            cv2.circle(result_img, (x, y), 3, (0, 0, 255), -1)
            cv2.putText(result_img, f"Pin{i+1}", (x-25, y-r-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if num_pins == 3:
            distances = self.calculate_distances(pins)
            avg_distance = np.mean(distances)
            pin_pairs = [(0, 1), (1, 2), (0, 2)]
            for i, (p1, p2) in enumerate(pin_pairs):
                x1, y1 = pins[p1][:2]
                x2, y2 = pins[p2][:2]
                cv2.line(result_img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                mid_x, mid_y = (x1+x2)//2, (y1+y2)//2
                cv2.putText(result_img, f"{distances[i]:.1f}px",
                            (mid_x-20, mid_y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 0, 255), 2)

            status = "OK" if abs(avg_distance - self.target_pcd) <= self.tolerance else "NG"
            color = (0, 255, 0) if status == "OK" else (0, 0, 255)
            cv2.putText(result_img, f"Status: {status}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(result_img, f"Pins: {num_pins}/3", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(result_img, f"Avg Distance: {avg_distance:.2f}px", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            return result_img, f"✅ Success: {status} - {num_pins} pins detected"

        else:
            cv2.putText(result_img, f"Need 3 pins, found {num_pins}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            return result_img, f"Found {num_pins} pins, need exactly 3"


class DetectorApp(QWidget):
    def __init__(self):
        super().__init__()
        self.detector = PerfectS398Detector()
        self.setWindowTitle("S398 Pin Detector - PySide6")
        self.resize(900, 700)

        self.label = QLabel("Upload an image to start")
        self.label.setAlignment(Qt.AlignCenter)

        self.btn_upload = QPushButton("Upload Image")
        self.btn_upload.clicked.connect(self.upload_image)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.btn_upload)
        self.setLayout(layout)

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        if not file_path:
            return

        result_img, message = self.detector.process_image(file_path)
        if result_img is None:
            QMessageBox.critical(self, "Error", message)
            return

        h, w, ch = result_img.shape
        bytes_per_line = ch * w
        qimg = QImage(result_img.data, w, h, bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.label.width(), self.label.height(), Qt.KeepAspectRatio
        )
        self.label.setPixmap(pixmap)
        QMessageBox.information(self, "Result", message)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DetectorApp()
    window.show()
    sys.exit(app.exec())
