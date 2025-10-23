import cv2 as cv
import numpy as np

rtsp_url = "rtsp://admin:idt12345@192.168.0.160:554/cam/realmonitor?channel=1&subtype=1"
cap = cv.VideoCapture(rtsp_url, cv.CAP_FFMPEG)

if not cap.isOpened():
    print("❌ Could not open RTSP stream")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab frame")
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gray = cv.medianBlur(gray, 5)

    # Detect circles
    circles = cv.HoughCircles(
        gray,
        cv.HOUGH_GRADIENT,
        dp=1.2,
        minDist=30,
        param1=100,
        param2=30,
        minRadius=10,
        maxRadius=80
    )

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for x, y, r in circles[0, :]:
            cv.circle(frame, (x, y), r, (0, 255, 0), 2)   # Circle outline
            cv.circle(frame, (x, y), 2, (0, 0, 255), 3)   # Center dot

    cv.imshow("Circle Detection", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
