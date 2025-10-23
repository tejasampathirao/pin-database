import cv2
import numpy as np
import onnxruntime as ort
import time
import serial  # If compressor is controlled via Arduino/PLC

# Load pre-trained ONNX model (fast inference)
session = ort.InferenceSession("battery_lid_model.onnx", providers=['CPUExecutionProvider'])

# Initialize camera
cap = cv2.VideoCapture(0)  # Use your conveyor camera index

# Optional: connect to compressor controller (Arduino/PLC via serial)
# ser = serial.Serial('COM3', 9600)

def preprocess(frame):
    """Resize + normalize for model input"""
    img = cv2.resize(frame, (224, 224))  # match model input size
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)  # (1,3,H,W)
    return img

def detect(frame):
    """Run inference on frame"""
    inputs = {session.get_inputs()[0].name: preprocess(frame)}
    preds = session.run(None, inputs)[0]
    return np.argmax(preds), np.max(preds)  # (class, confidence)

def send_signal(correct):
    """Send signal to compressor"""
    if correct:
        print("✅ Correct lid detected.")
    else:
        print("❌ Wrong lid detected → Compressor push!")
        # ser.write(b'1')  # send signal to compressor

while True:
    start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    # First capture
    label1, conf1 = detect(frame)

    # Wait <1 sec and recapture for confirmation
    time.sleep(0.5)
    ret, frame2 = cap.read()
    label2, conf2 = detect(frame2)

    # Final decision (only accept if both agree)
    final_label = label1 if label1 == label2 else -1

    if final_label == 1:  # Assuming 1 = correct lid
        send_signal(True)
    else:
        send_signal(False)

    # Ensure <2s response
    elapsed = time.time() - start_time
    print(f"Processing time: {elapsed:.3f} sec")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
