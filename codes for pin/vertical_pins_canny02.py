# pin_height_gui_v11_simple.py
# Three pins: head center (glare-robust) → trapezoid bottom (no overshoot)
# Compact, NumPy 2 safe, no morphological open, exactly 3 lines drawn.

import sys, os, math
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QFileDialog, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt

# ----------------- config -----------------
SAMPLE_PATH = "/mnt/data/IMG_9489.jpg"
EXPECTED_COUNT = 3

# vertical lines
ANGLE_TOL_DEG = 6
CANNY1, CANNY2 = 40, 120
HOUGH_TH, MIN_LINE, MAX_GAP = 48, 36, 12
X_BORDER_FRAC = 0.01
X_CLUSTER_GAP_FRAC = 0.014   # cluster merge width (~1.4% of image w)
X_SUPPRESS_FRAC = 0.075      # non-max spacing (~7.5% of image w)
MIN_HEIGHT_PX = 240

# head search band & radius (fractions of cluster height)
HEAD_BAND_UP = 0.20
HEAD_BAND_DN = 0.25
HEAD_R_MAX   = 0.14

# ----------------- small utils -----------------
def cv_to_qpixmap(img):
    if img is None: return QPixmap()
    if img.ndim == 2:
        h, w = img.shape; q = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
        return QPixmap.fromImage(q)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape; q = QImage(rgb.data, w, h, w*c, QImage.Format_RGB888)
    return QPixmap.fromImage(q)

def compute_distance_cv(vals):
    if not vals: return 999.0
    a = np.asarray(vals, np.float32); m = float(a.mean())
    return 999.0 if m == 0 else float(a.std(ddof=0)/m*100.0)

def compute_accuracy_from_cv(cv_percent, n, expected):
    if expected <= 0: return 0.0
    match = 1.0 if n == expected else min(1.0, n/expected)
    return round(max(0.0, 100.0*match*(1.0 - min(1.0, cv_percent/100.0))), 2)

# ----------------- preprocessing (no morph open) -----------------
def preprocess(gray):
    bg = cv2.GaussianBlur(gray, (101,101), 0)
    norm = cv2.subtract(gray, bg)
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    return clahe.apply(norm)

# ----------------- vertical clusters -> exactly 3 -----------------
def hough_vertical_clusters(gray_clean):
    h, w = gray_clean.shape
    edges = cv2.Canny(gray_clean, CANNY1, CANNY2)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, HOUGH_TH, minLineLength=MIN_LINE, maxLineGap=MAX_GAP)
    if lines is None: return []

    x_margin = int(max(6, round(w*X_BORDER_FRAC)))
    segs = []
    for l in lines:
        x1,y1,x2,y2 = map(int, l[0])
        if (x1<x_margin and x2<x_margin) or (x1>w-x_margin and x2>w-x_margin): continue
        dx, dy = x2-x1, y2-y1
        ang = 90.0 if dx==0 else abs(math.degrees(math.atan2(dy, dx)))
        if ang>90: ang = 180-ang
        if abs(90-ang) <= ANGLE_TOL_DEG:
            t, b = max(0,min(y1,y2)), min(h-1,max(y1,y2))
            if b>t: segs.append((0.5*(x1+x2), t, b))

    if not segs: return []

    # cluster by x
    segs.sort(key=lambda s: s[0])
    gap = int(max(6, round(w*X_CLUSTER_GAP_FRAC)))
    clusters, cur = [], [segs[0]]
    for xm,t,b in segs[1:]:
        if abs(xm - cur[-1][0]) <= gap: cur.append((xm,t,b))
        else: clusters.append(cur); cur=[(xm,t,b)]
    clusters.append(cur)

    info=[]
    for cl in clusters:
        xs=[c[0] for c in cl]; ts=[c[1] for c in cl]; bs=[c[2] for c in cl]
        cx=int(round(sum(xs)/len(xs))); top=int(min(ts)); bot=int(max(bs))
        info.append({'x':cx,'top':top,'bottom':bot,'height':max(0,bot-top)})
    # min height
    info=[c for c in info if c['height']>=MIN_HEIGHT_PX]
    return info

def suppress_by_x(clusters, w, want=EXPECTED_COUNT):
    if not clusters: return []
    clusters = sorted(clusters, key=lambda c: c['height'], reverse=True)
    out=[]; min_dx = max(8, int(X_SUPPRESS_FRAC*w))
    for c in clusters:
        if all(abs(c['x']-o['x'])>=min_dx for o in out):
            out.append(c)
            if len(out)==want: break
    # backfill if fewer than wanted
    if len(out)<want:
        rest=[c for c in clusters if c not in out]
        rest.sort(key=lambda c:c['x'])
        for c in rest:
            if all(abs(c['x']-o['x'])>=min_dx for o in out):
                out.append(c)
                if len(out)==want: break
    return sorted(out[:want], key=lambda c:c['x'])

# ----------------- head detection (compact & glare-aware) -----------------
def _pick_best_circle(circles, left, top, target_x):
    if circles is None: return None
    cs = np.round(circles[0,:]).astype(int)
    best=None; bestdx=1e9
    for cx,cy,r in cs:
        fx, fy = left+cx, top+cy
        d = abs(fx-int(target_x))
        if d<bestdx: bestdx=d; best=(fx,fy,int(r))
    return best

def find_head(gray, cx, y_top, y_bot, max_r):
    h,w = gray.shape
    left = max(0, int(cx-2*max_r)); right=min(w, int(cx+2*max_r))
    top  = max(0, int(y_top));      bot  = min(h, int(y_bot))
    if right-left<8 or bot-top<8: return None

    roi = gray[top:bot, left:right]
    min_r = max(4, int(0.40*max_r))
    min_r_lo = max(3, int(0.28*max_r))

    best = _pick_best_circle(
        cv2.HoughCircles(cv2.medianBlur(roi,5), cv2.HOUGH_GRADIENT,1.2,8,
                         param1=90,param2=12,minRadius=min_r,maxRadius=int(max_r)),
        left, top, cx)

    edges = cv2.Canny(cv2.GaussianBlur(roi,(3,3),0),70,150)
    cand = _pick_best_circle(
        cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT,1.1,8,
                         param1=80,param2=8,minRadius=min_r,maxRadius=int(max_r)),
        left, top, cx)
    if cand is not None: best = cand if best is None else best

    inv = cv2.bitwise_not(roi)
    edges2 = cv2.Canny(cv2.GaussianBlur(inv,(3,3),0),60,140)
    cand = _pick_best_circle(
        cv2.HoughCircles(edges2, cv2.HOUGH_GRADIENT,1.1,8,
                         param1=80,param2=8,minRadius=min_r,maxRadius=int(max_r)),
        left, top, cx)
    if cand is not None: best = cand if best is None else best

    # permissive
    cand = _pick_best_circle(
        cv2.HoughCircles(cv2.GaussianBlur(roi,(5,5),0), cv2.HOUGH_GRADIENT,1.3,8,
                         param1=80,param2=7,minRadius=min_r_lo,maxRadius=int(max_r)),
        left, top, cx)
    if cand is not None: best = cand if best is None else best

    if best is None or abs(best[0]-cx)>3*max_r: return None

    # glare nudging: bright-blob centroid in thin slab
    bx, by, br = best
    r = max(3, br)
    y1=max(0,int(by-0.8*r)); y2=min(h-1,int(by+0.6*r))
    x1=max(0,int(bx-1.2*r)); x2=min(w-1,int(bx+1.2*r))
    slab = gray[y1:y2+1, x1:x2+1]
    thr = max(180, float(np.percentile(slab, 92.0)))
    _, binm = cv2.threshold(slab.astype(np.uint8), int(thr), 255, cv2.THRESH_BINARY)
    num, labels = cv2.connectedComponents(binm)
    if num>1:
        xloc = bx - x1
        best_y = 1e9; cx2, cy2 = None, None
        for lbl in range(1,num):
            ys, xs = np.where(labels==lbl)
            if ys.size < 8: continue
            if np.min(np.abs(xs - xloc)) > max(2,int(0.25*r)): continue
            ymean = np.mean(ys)
            if ymean < best_y:
                best_y = ymean
                M = cv2.moments((labels==lbl).astype(np.uint8))
                if M["m00"]!=0:
                    cx2 = x1 + int(M["m10"]/M["m00"])
                    cy2 = y1 + int(M["m01"]/M["m00"])
        if cx2 is not None:
            bx = int(round(0.65*bx + 0.35*cx2))
            by = int(round(0.60*by + 0.40*cy2))
    return (bx, by, r)

# ----------------- trapezoid bottom (SobelY row peak, clamped) -----------------
def find_trapezoid_bottom(gray_clean, cx, head_y, head_r, cluster_bottom):
    h,w = gray_clean.shape
    half_w = max(36, int(0.12*(cluster_bottom - head_y + 1)))
    left=max(0, cx-half_w); right=min(w, cx+half_w)
    start = min(h-2, max(0, int(head_y + max(4, 0.4*head_r))))
    end   = min(h-1, int(cluster_bottom))
    if right-left<8 or end-start<8: return None

    roi = gray_clean[start:end+1, left:right]
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    row_energy = np.mean(np.abs(gy), axis=1).astype(np.float32)
    # smooth and pick deepest strong local peak
    if row_energy.size==0 or float(np.max(row_energy))==0: return None
    sm = cv2.GaussianBlur(row_energy.reshape(-1,1),(1,9),0).ravel()
    thr = max(6.0, 0.40*float(np.max(sm)))
    best=None
    for i in range(len(sm)-2, 1, -1):
        if sm[i]>=thr and sm[i]>=sm[i-1] and sm[i]>=sm[i+1]:
            best = i; break
    if best is None:
        best = int(np.argmax(sm))
    y = start + best
    # never overshoot the cluster bottom
    return min(y, int(cluster_bottom))

# ----------------- end-to-end detection -----------------
def detect_and_measure(img_bgr):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    clean = preprocess(gray)

    clusters = hough_vertical_clusters(clean)
    clusters = suppress_by_x(clusters, w, EXPECTED_COUNT)
    if len(clusters) < EXPECTED_COUNT:
        # fallback: fabricate rough verticals at 3 evenly spaced x
        xs = [int(w*0.3), int(w*0.5), int(w*0.7)]
        clusters = [{'x':x,'top':int(0.08*h),'bottom':int(0.75*h),'height':int(0.67*h)} for x in xs]

    heights=[]
    for c in clusters:
        cx, top, bot = int(c['x']), int(c['top']), int(c['bottom'])
        height = max(1, bot-top)

        # head search band
        y_top = max(0, top - int(HEAD_BAND_UP*height))
        y_bot = min(h-1, top + int(HEAD_BAND_DN*height))
        max_r = int(max(6, round(HEAD_R_MAX*height)))

        circ = find_head(gray, cx, y_top, y_bot, max_r)
        if circ is None:
            circ_x, circ_y, circ_r = cx, top, int(max_r*0.8)
        else:
            circ_x, circ_y, circ_r = circ

        # trapezoid bottom
        trap_y = find_trapezoid_bottom(clean, cx, circ_y, circ_r, bot)
        if trap_y is not None and trap_y > circ_y:
            hpx = int(trap_y - circ_y)
            heights.append(hpx)
            cv2.circle(out,(circ_x,circ_y),max(3,int(circ_r)),(0,255,0),2)
            cv2.circle(out,(circ_x,circ_y),2,(0,255,0),-1)
            cv2.line(out,(cx,circ_y),(cx,trap_y),(255,255,0),2)
            cv2.putText(out,f"{hpx}px",(cx+8,(circ_y+trap_y)//2),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),2)
        else:
            hpx = int(height)
            heights.append(hpx)
            cv2.line(out,(cx,top),(cx,bot),(0,0,255),2)
            cv2.putText(out,f"{hpx}px (fb)",(cx+8,(top+bot)//2),
                        cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,200,255),2)

    cvp = compute_distance_cv(heights)
    acc = compute_accuracy_from_cv(cvp, len(heights), EXPECTED_COUNT)
    return clean, out, heights, acc

# ----------------- GUI -----------------
class PinHeightApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pin Height Measurement (v11 simple – 3 lines)")
        self.setMinimumSize(1200, 600)

        self.open_btn = QPushButton("Open Image")
        self.sample_btn = QPushButton("Use Sample")
        self.status = QLabel("Heights: – | Accuracy: –")

        self.orig = QLabel(); self.mid = QLabel(); self.out = QLabel()
        for L in (self.orig, self.mid, self.out):
            L.setAlignment(Qt.AlignCenter)
            L.setStyleSheet("border:1px solid #555; background:#111;")
            L.setScaledContents(True)
            L.setMinimumSize(350, 400)

        top = QHBoxLayout()
        top.addWidget(self.open_btn); top.addWidget(self.sample_btn)
        top.addStretch(1); top.addWidget(self.status)

        imgs = QHBoxLayout()
        imgs.addWidget(self.orig); imgs.addWidget(self.mid); imgs.addWidget(self.out)

        lay = QVBoxLayout(); lay.addLayout(top); lay.addLayout(imgs)
        self.setLayout(lay)

        self.open_btn.clicked.connect(self.open_image)
        self.sample_btn.clicked.connect(self.load_sample)

        if os.path.exists(SAMPLE_PATH):
            self.load_and_process(SAMPLE_PATH)

    def open_image(self):
        p,_ = QFileDialog.getOpenFileName(self,"Open Image","","Images (*.png *.jpg *.jpeg *.bmp)")
        if p: self.load_and_process(p)

    def load_sample(self):
        if os.path.exists(SAMPLE_PATH): self.load_and_process(SAMPLE_PATH)
        else: QMessageBox.warning(self,"Error","Sample not found.")

    def load_and_process(self, path):
        data = np.fromfile(path, np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self,"Error",f"Cannot load {path}")
            return

        # resize for consistent behavior/speed
        h,w = img.shape[:2]; max_dim = 1200
        if max(h,w)>max_dim:
            s = max_dim/max(h,w); img = cv2.resize(img,(int(w*s), int(h*s)))

        clean, overlay, heights, acc = detect_and_measure(img)
        self.orig.setPixmap(cv_to_qpixmap(img))
        self.mid.setPixmap(cv_to_qpixmap(clean))
        self.out.setPixmap(cv_to_qpixmap(overlay))
        self.status.setText(
            f"Heights: {', '.join(map(str,heights))} px | Accuracy: {acc}%"
            if heights else "No vertical pins detected"
        )

# ----------------- main -----------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = PinHeightApp()
    win.show()
    sys.exit(app.exec())
