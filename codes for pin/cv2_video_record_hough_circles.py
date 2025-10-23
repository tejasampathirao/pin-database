import cv2 as cv
import numpy as np
import glob
import os
import time

# ----------------- USER CONFIG -----------------
rtsp_url = "rtsp://admin:idt12345@192.168.0.160:554/cam/realmonitor?channel=1&subtype=1"
templates_folder = r"D:\Me.py files\templates"   # put template images (.jpg/.png) here
fallback_single_template = r"D:\Me.py files\top_top.jpeg"  # used if templates folder empty
frame_process_skip = 3      # process every Nth frame to reduce CPU (set 1 for max accuracy)
min_good_matches = 12       # for ORB+homography: minimum "good" matches to attempt homography
ratio_test = 0.70           # Lowe-like ratio test for ORB (lower -> stricter)
min_inliers = 8             # homography inliers threshold (>= this -> accept detection)
template_match_threshold = 0.82  # fallback template matching threshold (0..1)
# ------------------------------------------------

# Load templates
templates_paths = sorted(glob.glob(os.path.join(templates_folder, "*.*")))
if not templates_paths:
    if os.path.exists(fallback_single_template):
        templates_paths = [fallback_single_template]
    else:
        raise SystemExit("No template images found. Put them in templates/ or set fallback_single_template path.")

templates = []
orb = cv.ORB_create(nfeatures=1500)

for p in templates_paths:
    name = os.path.basename(p)
    img_color = cv.imread(p, cv.IMREAD_COLOR)
    if img_color is None:
        print(f"Warning: cannot read template {p}, skipping.")
        continue
    img_gray = cv.cvtColor(img_color, cv.COLOR_BGR2GRAY)
    h, w = img_gray.shape
    kp, des = orb.detectAndCompute(img_gray, None)
    templates.append({
        "path": p,
        "name": name,
        "color": img_color,
        "gray": img_gray,
        "kp": kp,
        "des": des,
        "w": w,
        "h": h
    })

if not templates:
    raise SystemExit("No readable template images loaded.")

# Create matcher for ORB (Hamming)
bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)

# Open RTSP stream
cap = cv.VideoCapture(rtsp_url, cv.CAP_FFMPEG)
if not cap.isOpened():
    raise SystemExit("Could not open RTSP stream. Make sure URL is correct and accessible.")

frame_idx = 0
last_detect_time = 0
DETECTION_COOLDOWN = 2.0  # seconds between saves to avoid many snapshots

print("Starting stream. Press 'q' to quit, 's' to save current frame manually.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_idx += 1
    display = frame.copy()
    detected = False
    detected_name = None
    detected_box = None

    # Process every Nth frame
    if frame_idx % frame_process_skip == 0:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # 1) Try feature-based detection per template (ORB + BF + homography)
        for tpl in templates:
            if tpl["des"] is None:
                continue

            # compute keypoints/descriptors of current frame (do once per processed frame)
            kp_frame, des_frame = orb.detectAndCompute(gray, None)
            if des_frame is None or len(kp_frame) < 10:
                continue

            # knn match
            matches = bf.knnMatch(tpl["des"], des_frame, k=2)
            # ratio test
            good = []
            for m_n in matches:
                if len(m_n) != 2:
                    continue
                m, n = m_n
                if m.distance < ratio_test * n.distance:
                    good.append(m)

            if len(good) < min_good_matches:
                # not enough good matches; skip this template
                continue

            # Build points and compute homography
            src_pts = np.float32([tpl["kp"][m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            H, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
            if H is None or mask is None:
                continue

            inliers = int(np.sum(mask))
            if inliers < min_inliers:
                continue

            # Good homography -> this template detected
            pts = np.float32([[0, 0], [tpl["w"], 0], [tpl["w"], tpl["h"]], [0, tpl["h"]]]).reshape(-1, 1, 2)
            dst = cv.perspectiveTransform(pts, H)

            # Optional: quick geometric sanity checks (area, shape)
            area = cv.contourArea(dst)
            if area < 300 or area > frame.shape[0] * frame.shape[1] * 0.5:
                # area too small or too huge -> probably false positive
                continue

            # Accept detection
            detected = True
            detected_name = tpl["name"]
            detected_box = np.int32(dst)
            # draw polygon
            cv.polylines(display, [detected_box], True, (0, 255, 0), 3)
            break  # stop after first accepted template (user requested only one)

        # 2) Fallback: multi-scale template matching (if no ORB/homography detection)
        if not detected:
            best_val = -1
            best_info = None
            frame_gray = gray
            # search scales from 0.6 to 1.4 (tweak if needed)
            scales = np.linspace(0.6, 1.4, 17)
            for tpl in templates:
                tpl_gray = tpl["gray"]
                for s in scales:
                    try:
                        new_w = int(tpl["w"] * s)
                        new_h = int(tpl["h"] * s)
                        if new_w < 10 or new_h < 10 or new_w > frame.shape[1] or new_h > frame.shape[0]:
                            continue
                        resized = cv.resize(tpl_gray, (new_w, new_h), interpolation=cv.INTER_AREA)
                        res = cv.matchTemplate(frame_gray, resized, cv.TM_CCOEFF_NORMED)
                        _, max_val, _, max_loc = cv.minMaxLoc(res)
                        if max_val > best_val:
                            best_val = max_val
                            best_info = (tpl, s, max_val, max_loc, new_w, new_h)
                    except Exception:
                        continue

            if best_info is not None and best_val >= template_match_threshold:
                tpl, s, max_val, max_loc, new_w, new_h = best_info
                tl = max_loc
                br = (tl[0] + new_w, tl[1] + new_h)
                detected = True
                detected_name = tpl["name"]
                detected_box = np.array([[tl[0], tl[1]], [br[0], tl[1]], [br[0], br[1]], [tl[0], br[1]]], dtype=int).reshape(-1, 1, 2)
                # Draw rectangle
                cv.rectangle(display, tl, br, (0, 0, 255), 2)

    # End processing of this frame

    # If detected, annotate and optionally save (once every cooldown seconds)
    if detected:
        cv.putText(display, f"DETECTED: {detected_name}", (30, 40), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        now = time.time()
        if now - last_detect_time > DETECTION_COOLDOWN:
            last_detect_time = now
            fname = f"detected_{os.path.splitext(detected_name)[0]}_{int(now)}.jpg"
            cv.imwrite(fname, frame)
            print(f"[{time.strftime('%H:%M:%S')}] Detected '{detected_name}' -> saved {fname}")
    else:
        cv.putText(display, "DETECTED: None", (30, 40), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    cv.imshow("Detection (ORB+Template Hybrid)", display)

    key = cv.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('s'):
        ts = int(time.time())
        fn = f"manual_save_{ts}.jpg"
        cv.imwrite(fn, frame)
        print("Saved", fn)

cap.release()
cv.destroyAllWindows()
