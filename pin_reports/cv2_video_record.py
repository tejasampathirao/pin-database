import cv2 as cv
import numpy as np

# RTSP URL of your camera
rtsp_url = "rtsp://admin:idt12345@192.168.0.160:554/cam/realmonitor?channel=1&subtype=1"

# Open RTSP stream with FFMPEG backend
cap = cv.VideoCapture(rtsp_url, cv.CAP_FFMPEG)

if not cap.isOpened():
    print("❌ Could not open RTSP stream")
    exit()

# Load the template image (your pin connector / circular shape)
template = cv.imread(r"D:\Me.py files\pins_img.jpeg", cv.IMREAD_COLOR)
assert template is not None, "❌ Template image could not be read!"
w, h = template.shape[:-1]  # template width & height

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab frame")
        break

    # Template matching
    res = cv.matchTemplate(frame, template, cv.TM_CCOEFF_NORMED)
    threshold = 0.8  # adjust this if detection is weak
    loc = np.where(res >= threshold)

    # Draw rectangle around matches
    for pt in zip(*loc[::-1]):
        cv.rectangle(frame, pt, (pt[0] + w, pt[1] + h), (0, 0, 255), 2)

    # Show live feed
    cv.imshow("RTSP Camera Detection", frame)

    # Press 'q' to quit
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
