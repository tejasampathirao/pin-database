import sys
import cv2
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, 
                               QHBoxLayout, QWidget, QPushButton, QLabel, 
                               QSlider, QSpinBox, QGroupBox, QGridLayout,
                               QFileDialog, QMessageBox)
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
import os

class ObjectDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Enhanced Object Detection")
        self.setGeometry(100, 100, 1200, 800)
        
        # Initialize variables
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # Template storage
        self.templates = {
            'circles': [],
            'pins': [],
            'top_view': None,
            'side_view': None
        }
        
        # Detection parameters
        self.circle_threshold = 0.7
        self.pin_threshold = 0.7
        self.template_threshold = 0.65
        
        # Setup UI
        self.setup_ui()
        
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Left panel for controls
        control_panel = QWidget()
        control_panel.setMaximumWidth(300)
        control_layout = QVBoxLayout(control_panel)
        
        # Camera controls
        camera_group = QGroupBox("Camera Controls")
        camera_layout = QVBoxLayout(camera_group)
        
        self.start_btn = QPushButton("Start Camera")
        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn = QPushButton("Stop Camera")
        self.stop_btn.clicked.connect(self.stop_camera)
        self.stop_btn.setEnabled(False)
        
        camera_layout.addWidget(self.start_btn)
        camera_layout.addWidget(self.stop_btn)
        
        # Template loading
        template_group = QGroupBox("Load Templates")
        template_layout = QVBoxLayout(template_group)
        
        self.load_top_btn = QPushButton("Load Top View Template")
        self.load_top_btn.clicked.connect(lambda: self.load_template('top'))
        
        self.load_side_btn = QPushButton("Load Side View Template")
        self.load_side_btn.clicked.connect(lambda: self.load_template('side'))
        
        template_layout.addWidget(self.load_top_btn)
        template_layout.addWidget(self.load_side_btn)
        
        # Detection parameters
        params_group = QGroupBox("Detection Parameters")
        params_layout = QGridLayout(params_group)
        
        # Circle detection threshold
        params_layout.addWidget(QLabel("Circle Threshold:"), 0, 0)
        self.circle_slider = QSlider(Qt.Horizontal)
        self.circle_slider.setRange(50, 95)
        self.circle_slider.setValue(70)
        self.circle_slider.valueChanged.connect(self.update_circle_threshold)
        self.circle_value_label = QLabel("0.70")
        params_layout.addWidget(self.circle_slider, 0, 1)
        params_layout.addWidget(self.circle_value_label, 0, 2)
        
        # Pin detection threshold
        params_layout.addWidget(QLabel("Pin Threshold:"), 1, 0)
        self.pin_slider = QSlider(Qt.Horizontal)
        self.pin_slider.setRange(50, 95)
        self.pin_slider.setValue(70)
        self.pin_slider.valueChanged.connect(self.update_pin_threshold)
        self.pin_value_label = QLabel("0.70")
        params_layout.addWidget(self.pin_slider, 1, 1)
        params_layout.addWidget(self.pin_value_label, 1, 2)
        
        # HoughCircles parameters
        params_layout.addWidget(QLabel("Min Circle Radius:"), 2, 0)
        self.min_radius_spin = QSpinBox()
        self.min_radius_spin.setRange(10, 100)
        self.min_radius_spin.setValue(20)
        params_layout.addWidget(self.min_radius_spin, 2, 1)
        
        params_layout.addWidget(QLabel("Max Circle Radius:"), 3, 0)
        self.max_radius_spin = QSpinBox()
        self.max_radius_spin.setRange(50, 200)
        self.max_radius_spin.setValue(80)
        params_layout.addWidget(self.max_radius_spin, 3, 1)
        
        # Status display
        status_group = QGroupBox("Detection Status")
        status_layout = QVBoxLayout(status_group)
        
        self.status_label = QLabel("Status: Ready")
        self.circles_label = QLabel("Circles: 0")
        self.pins_label = QLabel("Pins: 0")
        self.distance_label = QLabel("Distance: N/A")
        self.accuracy_label = QLabel("Accuracy: N/A")
        
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.circles_label)
        status_layout.addWidget(self.pins_label)
        status_layout.addWidget(self.distance_label)
        status_layout.addWidget(self.accuracy_label)
        
        # Add all groups to control panel
        control_layout.addWidget(camera_group)
        control_layout.addWidget(template_group)
        control_layout.addWidget(params_group)
        control_layout.addWidget(status_group)
        control_layout.addStretch()
        
        # Right panel for video display
        self.video_label = QLabel()
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setStyleSheet("border: 2px solid gray")
        self.video_label.setText("Camera feed will appear here")
        self.video_label.setAlignment(Qt.AlignCenter)
        
        # Add panels to main layout
        main_layout.addWidget(control_panel)
        main_layout.addWidget(self.video_label)
        
    def load_template(self, template_type):
        file_path, _ = QFileDialog.getOpenFileName(
            self, f"Load {template_type.title()} Template", 
            "", "Image Files (*.png *.jpg *.jpeg *.bmp)"
        )
        
        if file_path:
            template = cv2.imread(file_path, cv2.IMREAD_COLOR)
            if template is not None:
                if template_type == 'top':
                    self.templates['top_view'] = template
                    self.status_label.setText(f"Status: Top template loaded")
                elif template_type == 'side':
                    self.templates['side_view'] = template
                    self.status_label.setText(f"Status: Side template loaded")
            else:
                QMessageBox.warning(self, "Error", f"Could not load {template_type} template")
    
    def update_circle_threshold(self, value):
        self.circle_threshold = value / 100.0
        self.circle_value_label.setText(f"{self.circle_threshold:.2f}")
    
    def update_pin_threshold(self, value):
        self.pin_threshold = value / 100.0
        self.pin_value_label.setText(f"{self.pin_threshold:.2f}")
    
    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.timer.start(30)  # 30ms = ~33 FPS
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.status_label.setText("Status: Camera running")
        else:
            QMessageBox.warning(self, "Error", "Could not open camera")
    
    def stop_camera(self):
        if self.cap:
            self.cap.release()
        self.timer.stop()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Status: Camera stopped")
        self.video_label.setText("Camera feed will appear here")
    
    def detect_circles(self, gray_frame):
        """Detect circles using HoughCircles"""
        circles = cv2.HoughCircles(
            gray_frame,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=50,
            param2=30,
            minRadius=self.min_radius_spin.value(),
            maxRadius=self.max_radius_spin.value()
        )
        
        detected_circles = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for (x, y, r) in circles:
                detected_circles.append((x, y, r))
        
        return detected_circles
    
    def detect_pins_and_templates(self, gray_frame):
        """Detect pins and template matches"""
        detections = {
            'pins': [],
            'top_matches': [],
            'side_matches': []
        }
        
        # Template matching for top view
        if self.templates['top_view'] is not None:
            template_gray = cv2.cvtColor(self.templates['top_view'], cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(gray_frame, template_gray, cv2.TM_CCOEFF_NORMED)
            locations = np.where(res >= self.template_threshold)
            h, w = template_gray.shape
            
            for pt in zip(*locations[::-1]):
                detections['top_matches'].append((pt, w, h, res[pt[1], pt[0]]))
        
        # Template matching for side view
        if self.templates['side_view'] is not None:
            template_gray = cv2.cvtColor(self.templates['side_view'], cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(gray_frame, template_gray, cv2.TM_CCOEFF_NORMED)
            locations = np.where(res >= self.template_threshold)
            h, w = template_gray.shape
            
            for pt in zip(*locations[::-1]):
                detections['side_matches'].append((pt, w, h, res[pt[1], pt[0]]))
        
        return detections
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        if point1 and point2:
            return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
        return 0
    
    def update_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Convert to grayscale for processing
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Detect objects
                circles = self.detect_circles(gray)
                detections = self.detect_pins_and_templates(gray)
                
                # Draw circles
                circle_centers = []
                for (x, y, r) in circles:
                    cv2.circle(frame, (x, y), r, (0, 255, 0), 3)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), 3)
                    circle_centers.append((x, y))
                
                # Draw top view matches
                for (pt, w, h, confidence) in detections['top_matches']:
                    cv2.rectangle(frame, pt, (pt[0] + w, pt[1] + h), (255, 0, 0), 2)
                    cv2.putText(frame, f"Top: {confidence:.2f}", 
                              (pt[0], pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                
                # Draw side view matches
                for (pt, w, h, confidence) in detections['side_matches']:
                    cv2.rectangle(frame, pt, (pt[0] + w, pt[1] + h), (0, 0, 255), 2)
                    cv2.putText(frame, f"Side: {confidence:.2f}", 
                              (pt[0], pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                # Calculate distances between detected objects
                distance = 0
                if len(circle_centers) >= 2:
                    distance = self.calculate_distance(circle_centers[0], circle_centers[1])
                    cv2.line(frame, circle_centers[0], circle_centers[1], (255, 255, 0), 2)
                    mid_point = ((circle_centers[0][0] + circle_centers[1][0]) // 2,
                                (circle_centers[0][1] + circle_centers[1][1]) // 2)
                    cv2.putText(frame, f"Dist: {distance:.1f}px", mid_point,
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                # Update status labels
                self.circles_label.setText(f"Circles: {len(circles)}")
                total_matches = len(detections['top_matches']) + len(detections['side_matches'])
                self.pins_label.setText(f"Template Matches: {total_matches}")
                self.distance_label.setText(f"Distance: {distance:.1f}px")
                
                # Calculate average accuracy
                all_confidences = []
                for (_, _, _, conf) in detections['top_matches']:
                    all_confidences.append(conf)
                for (_, _, _, conf) in detections['side_matches']:
                    all_confidences.append(conf)
                
                if all_confidences:
                    avg_accuracy = np.mean(all_confidences) * 100
                    self.accuracy_label.setText(f"Accuracy: {avg_accuracy:.2f}%")
                else:
                    self.accuracy_label.setText("Accuracy: N/A")
                
                # Convert frame to Qt format and display
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
                
                # Scale image to fit label
                pixmap = QPixmap.fromImage(qt_image)
                scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.video_label.setPixmap(scaled_pixmap)
    
    def closeEvent(self, event):
        if self.cap:
            self.cap.release()
        event.accept()

def main():
    app = QApplication(sys.argv)
    detector = ObjectDetector()
    detector.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()