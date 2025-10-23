import cv2
import numpy as np

# Load templates (top and side views)
template_top = cv2.imread(r"D:\Me.py files\top_top_annotated_side.png", cv2.IMREAD_COLOR)
template_side = cv2.imread(r"D:\Me.py files\WhatsApp Image 2025-09-17 at 12.54.00 PM_annotated_side.png", cv2.IMREAD_COLOR)

assert template_top is not None, "Top template not found!"
assert template_side is not None, "Side template not found!"

# Convert templates to grayscale
template_top_gray = cv2.cvtColor(template_top, cv2.COLOR_BGR2GRAY)
template_side_gray = cv2.cvtColor(template_side, cv2.COLOR_BGR2GRAY)

w_top, h_top = template_top_gray.shape[::-1]
w_side, h_side = template_side_gray.shape[::-1]

# Open laptop webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Template Matching for TOP view ---
    res_top = cv2.matchTemplate(gray, template_top_gray, cv2.TM_CCOEFF_NORMED)
    loc_top = np.where(res_top >= 0.65)  # threshold

    # --- Template Matching for SIDE view ---
    res_side = cv2.matchTemplate(gray, template_side_gray, cv2.TM_CCOEFF_NORMED)
    loc_side = np.where(res_side >= 0.65)

    detected_count = 0

    # Draw TOP detections
    for pt in zip(*loc_top[::-1]):
        cv2.rectangle(frame, pt, (pt[0] + w_top, pt[1] + h_top), (0, 255, 0), 2)
        detected_count += 1

    # Draw SIDE detections
    for pt in zip(*loc_side[::-1]):
        cv2.rectangle(frame, pt, (pt[0] + w_side, pt[1] + h_side), (255, 0, 0), 2)
        detected_count += 1

    # Accuracy = match confidence (mean of best values)
    acc_top = cv2.minMaxLoc(res_top)[1] * 100
    acc_side = cv2.minMaxLoc(res_side)[1] * 100
    accuracy = (acc_top + acc_side) / 2

    # Overlay text
    cv2.putText(frame, f"Detected Objects: {detected_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.putText(frame, f"Accuracy: {accuracy:.2f}%", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Show outputs
    cv2.imshow("Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
