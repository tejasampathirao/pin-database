import sys, os
import cv2
import numpy as np
import sqlite3
from datetime import datetime
from PySide6.QtWidgets import QApplication, QWidget, QPushButton, QFileDialog, QLabel, QVBoxLayout

DB_FILE = "pin_measurements.db"

# --- Database setup ---
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS pin_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT,
            distance_mm REAL,
            time TEXT,
            date TEXT,
            measurements TEXT,
            centroid_x REAL,
            centroid_y REAL,
            view TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_data(image_name, distance, measurements, centroid, view):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    now = datetime.now()
    c.execute('''
        INSERT INTO pin_data (image_name, distance_mm, time, date, measurements, centroid_x, centroid_y, view)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (image_name, distance, now.strftime("%H:%M:%S"), now.strftime("%Y-%m-%d"), str(measurements), centroid[0], centroid[1], view))
    conn.commit()
    conn.close()

# --- Simple GUI ---
class PinDetector(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pin Detection & Database")
        self.layout = QVBoxLayout()
        
        self.upload_btn = QPushButton("Upload Image")
        self.upload_btn.clicked.connect(self.upload_image)
        
        self.status_label = QLabel("Status: Waiting for image upload...")
        
        self.layout.addWidget(self.upload_btn)
        self.layout.addWidget(self.status_label)
        self.setLayout(self.layout)
    
    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.png *.jpg *.bmp)")
        if file_path:
            self.status_label.setText(f"Processing: {os.path.basename(file_path)}")
            centroid, distance, measurements = self.detect_pins(file_path)
            insert_data(os.path.basename(file_path), distance, measurements, centroid, view="top")
            self.status_label.setText(f"Data saved to database for {os.path.basename(file_path)}")
    
    def detect_pins(self, image_path):
        # --- Replace this with your actual detection logic ---
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20,
                                   param1=50, param2=30, minRadius=5, maxRadius=50)
        if circles is not None:
            circles = np.uint16(np.around(circles))
            x, y, r = circles[0][0]
            distance = r * 0.1  # dummy conversion to mm
            measurements = {"radius_px": r}
            centroid = (x, y)
        else:
            centroid = (0, 0)
            distance = 0
            measurements = {}
        return centroid, distance, measurements

if __name__ == "__main__":
    init_db()
    app = QApplication(sys.argv)
    window = PinDetector()
    window.show()
    app.exec()

    # --- After closing GUI, automatically move/download DB file ---
    print(f"Database saved as {DB_FILE} in current directory.")
