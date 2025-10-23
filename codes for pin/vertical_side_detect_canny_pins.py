import sys
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QMessageBox, QSizePolicy
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QImage

# ==========================================================
# CLASS 1: PerfectS398Detector (Top/Bottom circle detection)
# ==========================================================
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
            processed,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=70,
            param1=120,
            param2=50,
            minRadius=15,
            maxRadius=60
        )
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            if len(circles) > 3:
                scores = []
                for (x, y, r) in circles:
                    roi = processed[max(0, y - r):min(processed.shape[0], y + r),
                                    max(0, x - r):min(processed.shape[1], x + r)]
                    scores.append(np.sum(cv2.Canny(roi, 50, 150)) if roi.size > 0 else 0)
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
                distances.append(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        return distances

    def process_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return None, "❌ Could not load image!"

        result = img.copy()
        pins = self.detect_pins(img)
        if pins is None:
            return result, "❌ No pins detected!"

        num_pins = len(pins)
        for i, (x, y, r) in enumerate(pins):
            cv2.circle(result, (x, y), r, (0, 255, 0), 3)
            cv2.circle(result, (x, y), 3, (0, 0, 255), -1)
            cv2.putText(result, f"Pin{i+1}", (x-25, y-r-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if num_pins == 3:
            distances = self.calculate_distances(pins)
            avg_distance = np.mean(distances)
            pairs = [(0, 1), (1, 2), (0, 2)]

            for i, (p1, p2) in enumerate(pairs):
                x1, y1 = pins[p1][:2]
                x2, y2 = pins[p2][:2]
                cv2.line(result, (x1, y1), (x2, y2), (255, 0, 255), 2)
                mid = ((x1 + x2)//2, (y1 + y2)//2)
                cv2.putText(result, f"{distances[i]:.1f}px", mid,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

            status = "OK" if abs(avg_distance - self.target_pcd) <= self.tolerance else "NG"
            color = (0, 255, 0) if status == "OK" else (0, 0, 255)
            cv2.putText(result, f"Status: {status}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(result, f"Avg Distance: {avg_distance:.2f}px",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            return result, f"✅ {status} - Avg {avg_distance:.2f}px"
        else:
            cv2.putText(result, f"Found {num_pins}, need 3",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            return result, f"❌ Found {num_pins} pins"

# ==========================================================
# CLASS 2: VerticalPinHeightDetector (Side View)
# ==========================================================
class VerticalPinHeightDetector:
    def __init__(self):
        pass

    def detect_height(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return None, "❌ Could not load image!"

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pin_heights = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h > 50 and w < 100:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                pin_heights.append(h)

        if not pin_heights:
            return img, "❌ No vertical pins detected!"

        avg_height = np.mean(pin_heights)
        cv2.putText(img, f"Avg Height: {avg_height:.1f}px",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)
        return img, f"✅ Average height: {avg_height:.1f}px"

# ==========================================================
# GUI SECTION
# ==========================================================
class MainApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Perfect S398 Unified Detector")
        self.setGeometry(100, 100, 900, 700)
        self.setStyleSheet("background-color: #121212; color: white;")

        main_layout = QVBoxLayout()

        # Buttons
        btn_layout = QHBoxLayout()
        self.btn_top_bottom = QPushButton("Top/Bottom View")
        self.btn_top_bottom.setStyleSheet("background-color: #0078D7; color: white; font-size: 16px; padding: 8px;")
        self.btn_top_bottom.clicked.connect(self.run_top_bottom)

        self.btn_side = QPushButton("Side View")
        self.btn_side.setStyleSheet("background-color: #28A745; color: white; font-size: 16px; padding: 8px;")
        self.btn_side.clicked.connect(self.run_side)

        self.btn_quit = QPushButton("Quit")
        self.btn_quit.setStyleSheet("background-color: #DC3545; color: white; font-size: 16px; padding: 8px;")
        self.btn_quit.clicked.connect(self.close)

        btn_layout.addWidget(self.btn_top_bottom)
        btn_layout.addWidget(self.btn_side)
        btn_layout.addWidget(self.btn_quit)
        main_layout.addLayout(btn_layout)

        # Image Display
        self.image_label = QLabel("Detected image will appear here")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFixedSize(800, 600)
        self.image_label.setStyleSheet("border: 2px solid white;")
        main_layout.addWidget(self.image_label)

        # Message
        self.msg_label = QLabel("")
        self.msg_label.setAlignment(Qt.AlignCenter)
        self.msg_label.setStyleSheet("font-size: 16px; margin: 10px;")
        main_layout.addWidget(self.msg_label)

        self.setLayout(main_layout)

    def show_image(self, cv_img):
        """Convert OpenCV image to QPixmap and show in QLabel"""
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = cv_img.shape
        bytes_per_line = ch * w
        qimg = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        pixmap = pixmap.scaled(800, 600, Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)

    def run_top_bottom(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Top/Bottom View", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if not file_path:
            return
        detector = PerfectS398Detector()
        result_img, msg = detector.process_image(file_path)
        if result_img is not None:
            self.show_image(result_img)
        self.msg_label.setText(msg)

    def run_side(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Side View", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if not file_path:
            return
        detector = VerticalPinHeightDetector()
        result_img, msg = detector.detect_height(file_path)
        if result_img is not None:
            self.show_image(result_img)
        self.msg_label.setText(msg)


# ==========================================================
# MAIN ENTRY
# ==========================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainApp()
    win.show()
    sys.exit(app.exec())
        