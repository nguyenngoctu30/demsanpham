import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import json
import os

MIN_AREA = 600
MAX_AREA = 15000
IOU_THRESHOLD = 0.07
MAX_AGE = 30
LINE_X_RATIO = 0.25
MARGIN = 5
ASPECT_MIN, ASPECT_MAX = 0.5, 2.0
MAX_TRACKS = 50
MAX_DISTANCE_PIXEL = 160
JSON_FILE = "bolt_counter_data.json" 

def load_counter_data():
    if os.path.exists(JSON_FILE):
        try:
            with open(JSON_FILE, 'r') as f:
                data = json.load(f)
                print(f"✅ Đã tải dữ liệu: {data}")
                return data.get('total_crossed', 0), data.get('next_track_id', 1)
        except Exception as e:
            print(f"⚠️ Lỗi đọc file JSON: {e}")
            return 0, 1
    else:
        print("ℹ️ Chưa có file dữ liệu, bắt đầu từ 0")
        return 0, 1

def save_counter_data(total_crossed, next_track_id):
    try:
        data = {
            'total_crossed': total_crossed,
            'next_track_id': next_track_id
        }
        with open(JSON_FILE, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"💾 Đã lưu: {data}")
    except Exception as e:
        print(f"⚠️ Lỗi lưu file JSON: {e}")

print("🔌 Chế độ Đếm - ID theo thứ tự sắp xếp gần vạch nhất...")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1000)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=40, detectShadows=False)

class KalmanFilter:
    def __init__(self, init_bbox):
        cx, cy = init_bbox[0] + init_bbox[2]/2, init_bbox[1] + init_bbox[3]/2
        self.state = np.array([cx, cy, 0, 0], dtype=np.float32).reshape(4, 1)
        self.P = np.eye(4) * 1000
        self.F = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.H = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.Q = np.eye(4) * 0.5
        self.R = np.eye(2) * 20
    def predict(self):
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state
    def update(self, measurement):
        z = np.array(measurement, np.float32).reshape(2, 1)
        y = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state += K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

class Track:
    def __init__(self, track_id, bbox):
        self.track_id = track_id
        self.bbox = bbox
        self.pred_bbox = bbox
        self.age = 0
        self.missed_frames = 0
        self.crossed = False
        self.kalman = KalmanFilter(bbox)
    def predict(self):
        pred_state = self.kalman.predict()
        cx, cy = pred_state[:2].flatten()
        tw, th = self.bbox[2], self.bbox[3]
        self.pred_bbox = [cx - tw/2, cy - th/2, tw, th]
    def update(self, new_bbox):
        self.bbox = new_bbox
        self.pred_bbox = new_bbox
        self.age = 0
        self.missed_frames = 0
        self.kalman.update([new_bbox[0] + new_bbox[2]/2, new_bbox[1] + new_bbox[3]/2])
    def get_center(self):
        return np.array([self.bbox[0] + self.bbox[2]/2, self.bbox[1] + self.bbox[3]/2])
    def get_pred_center(self):
        return self.kalman.state[:2].flatten()

def iou(b1, b2):
    i = max(0, min(b1[0]+b1[2], b2[0]+b2[2]) - max(b1[0], b2[0])) * \
        max(0, min(b1[1]+b1[3], b2[1]+b2[3]) - max(b1[1], b2[1]))
    u = b1[2]*b1[3] + b2[2]*b2[3] - i
    return i/u if u > 0 else 0

def distance_cost(p1, p2):
    return np.linalg.norm(p1 - p2)

# doc du lieu tu file JSON
total_crossed, next_track_id = load_counter_data()
tracks = []

try:
    while True:
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]
        line_x = int(w * LINE_X_RATIO)

        # 1. TIỀN XỬ LÝ
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        fg_mask = bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        combined = cv2.bitwise_and(thresh, fg_mask)
        
        # 2. KIỂM TRA CẦN WATERSHED
        kernel = np.ones((3,3), np.uint8)
        opening = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=3)
        cnts, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        need_watershed = any(cv2.contourArea(c) > MAX_AREA / 2 for c in cnts)
        
        if need_watershed:
            sure_bg = cv2.dilate(opening, kernel, iterations=3)
            dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
            _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)
            unknown = cv2.subtract(sure_bg, sure_fg)
            _, markers = cv2.connectedComponents(sure_fg)
            markers += 1
            markers[unknown == 255] = 0
            markers = cv2.watershed(frame, markers)
            
            detections = []
            for marker_id in np.unique(markers):
                if marker_id <= 1: continue
                target_mask = np.uint8(markers == marker_id) * 255
                sub_cnts, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if sub_cnts:
                    cnt = sub_cnts[0]
                    area = cv2.contourArea(cnt)
                    if MIN_AREA < area < MAX_AREA:
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        aspect = bw / bh if bh else 0
                        if ASPECT_MIN < aspect < ASPECT_MAX and y > MARGIN and y + bh < h - MARGIN:
                            detections.append([float(x), float(y), float(bw), float(bh)])
        else:
            detections = []
            for cnt in cnts:
                area = cv2.contourArea(cnt)
                if MIN_AREA < area < MAX_AREA:
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    aspect = bw / bh if bh else 0
                    if ASPECT_MIN < aspect < ASPECT_MAX and y > MARGIN and y + bh < h - MARGIN:
                        detections.append([float(x), float(y), float(bw), float(bh)])

        # 3. TRACKING
        matched_idx = set()
        for t in tracks:
            t.predict()
            t.age += 1
            if t.missed_frames > 0:
                t.bbox = t.pred_bbox
                t.missed_frames += 1
            else:
                t.missed_frames = 0

        if tracks and detections:
            cost_matrix = np.full((len(tracks), len(detections)), 1e6)
            for i, t in enumerate(tracks):
                pred_c = t.get_pred_center()
                for j, d in enumerate(detections):
                    det_c = np.array([d[0] + d[2]/2, d[1] + d[3]/2])
                    iou_val = iou(t.pred_bbox, d)
                    dist = distance_cost(pred_c, det_c)
                    cost_matrix[i, j] = (1 - iou_val) * 1.0 + (dist / MAX_DISTANCE_PIXEL) * 1.0

            rows, cols = linear_sum_assignment(cost_matrix)
            for r, c in zip(rows, cols):
                if cost_matrix[r, c] < 1.2:
                    tracks[r].update(detections[c])
                    matched_idx.add(c)

        for j, d in enumerate(detections):
            if j not in matched_idx and len(tracks) < MAX_TRACKS:
                tracks.append(Track(next_track_id, d))
                next_track_id += 1

        tracks = [t for t in tracks if t.age < MAX_AGE]

        # 4. ĐẾM VÀ GÁN ID
        crossed_tracks = [t for t in tracks if t.crossed]
        uncrossed_tracks = [t for t in tracks if not t.crossed]

        for t in uncrossed_tracks:
            current_bbox = t.pred_bbox if t.missed_frames > 0 else t.bbox
            tx, ty, tw, th = map(int, current_bbox)
            cx = tx + tw // 2
            vx = t.kalman.state[2, 0]

            if not t.crossed and cx < line_x and vx < -0.5 and tx + tw > line_x:
                t.crossed = True
                total_crossed += 1
                # LƯU NGAY KHI CÓ THAY ĐỔI
                save_counter_data(total_crossed, next_track_id)

        uncrossed_tracks.sort(key=lambda t: (t.pred_bbox[0] if t.missed_frames > 0 else t.bbox[0]))

        # 5. VẼ
        for i, t in enumerate(uncrossed_tracks):
            current_bbox = t.pred_bbox if t.missed_frames > 0 else t.bbox
            bx, by, bw, bh = map(int, current_bbox)
            display_id = total_crossed + i + 1

            if t.missed_frames > 0:
                color = (180, 180, 180)
                thickness = 1
            else:
                color = (0, 255, 0) if t.crossed else (0, 255, 255)
                thickness = 2

            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, thickness)
            cv2.putText(frame, f"ID:{display_id}", (bx, by - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        for t in crossed_tracks:
            current_bbox = t.pred_bbox if t.missed_frames > 0 else t.bbox
            bx, by, bw, bh = map(int, current_bbox)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 100, 255), 1)
            cv2.putText(frame, f"ID:done", (bx, by - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 1)

        cv2.line(frame, (line_x, 0), (line_x, h), (0, 0, 255), 2)
        cv2.putText(frame, f"TOTAL BOLTS: {total_crossed}", (20, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, f"Tracks: {len(tracks)}  Dets: {len(detections)}",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Bolt Counter", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):  
            total_crossed = 0
            next_track_id = 1
            tracks = []
            save_counter_data(total_crossed, next_track_id)
            print("🔄 Đã reset counter về 0")

except KeyboardInterrupt:
    print("\n⚠️ Đã dừng chương trình")

finally:
    save_counter_data(total_crossed, next_track_id)
    cap.release()
    cv2.destroyAllWindows()
    print("👋 Đã thoát và lưu dữ liệu")