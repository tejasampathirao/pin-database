import cv2

# Try to automatically detect first available camera
def find_camera(max_index=5):
    for i in range(max_index):
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print(f"Camera found at index {i}")
            return cap
        cap.release()
    return None

cap = find_camera()

if cap is None:
    print("No webcam found. Please check USB connection.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow('USB Webcam', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
