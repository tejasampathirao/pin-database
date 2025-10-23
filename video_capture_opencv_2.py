import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open USB webcam (index 1). ")
    exit()

    gray = cv2.gray_scale(scale, BGR2_GRAY)
    

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow('USB Webcam', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
