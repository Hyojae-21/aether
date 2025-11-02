import cv2
import numpy as np
import time, sys
from collections import deque
from PyQt5 import QtWidgets, QtGui, QtCore

# ---- YOLO(face) 로드 ----
from ultralytics import YOLO
# 가벼운 얼굴용 가중치(박스+5키포인트: left_eye, right_eye, nose, left_mouth, right_mouth)
model = YOLO("yolov8n-face.pt")   # 처음 실행 시 자동 다운로드

# DeepFace (감정/나이/성별은 1초마다만)
try:
    from deepface import DeepFace
    _HAS_DEEPFACE = True
except Exception as _:
    _HAS_DEEPFACE = False

# --- 예측 스무딩 버퍼 ---
emotion_deque = deque(maxlen=30)
gender_deque = deque(maxlen=5)
eye_gaze_deque = deque(maxlen=30)


def capture_video():
    for idx in [0,1,2]:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
    raise RuntimeError("웹캠을 열 수 없습니다.")


def detect_faces_and_landmarks(frame):
    """
    YOLO 결과를 기존 코드가 쓰기 쉬운 형태로 변환
    returns:
      faces: [ {x,y,w,h} ... ]
      kpts_list: [ [(x,y),... 5개] ... ]  # 5-keypoints (eyes, nose, mouth corners)
    """
    h, w = frame.shape[:2]
    res = model.predict(source=frame, verbose=False)[0]

    faces, kpts_list = [], []
    if res.boxes is None or len(res.boxes) == 0:
        return faces, kpts_list

    xyxy = res.boxes.xyxy.cpu().numpy().astype(int)     # (N,4)
    kpts = None
    if res.keypoints is not None and res.keypoints.xy is not None:
        kpts = res.keypoints.xy.cpu().numpy()           # (N,5,2)

    for i, (x1,y1,x2,y2) in enumerate(xyxy):
        x1 = max(0,x1); y1 = max(0,y1); x2 = min(w-1,x2); y2 = min(h-1,y2)
        faces.append({"x":x1, "y":y1, "w":x2-x1, "h":y2-y1})

        if kpts is not None:
            pts = [(int(p[0]), int(p[1])) for p in kpts[i]]  # 5개
        else:
            pts = []
        kpts_list.append(pts)

        # 얼굴 박스(파란색) — 점은 그리지 않음
        cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)

    return faces, kpts_list


def analyze_face(face_image_bgr):
    if not _HAS_DEEPFACE:
        return {'age':25, 'gender':{'Woman':50,'Man':50}, 'emotion':{'neutral':100}}
    try:
        face_rgb = cv2.cvtColor(face_image_bgr, cv2.COLOR_BGR2RGB)
        pred = DeepFace.analyze(face_rgb, actions=['age','gender','emotion'], enforce_detection=False)
        if isinstance(pred, list): pred = pred[0]
        return pred
    except Exception:
        return {'age':25, 'gender':{'Woman':50,'Man':50}, 'emotion':{'neutral':100}}


def measure_emotion_intensity(emotion_dict):
    if not emotion_dict: return "neutral", 0
    k = max(emotion_dict, key=emotion_dict.get)
    return k, emotion_dict.get(k,0)


def eye_gaze_estimation_from_5pts(kpts):
    """
    kpts: [(lx,ly),(rx,ry),(nx,ny),(lm_x,lm_y),(rm_x,rm_y)]
    양눈 중심 대비 코 위치로 간단 추정
    """
    if not kpts or len(kpts) < 3:
        return "front", 0.0, 0.0
    left_eye, right_eye, nose = kpts[0], kpts[1], kpts[2]
    cx = (left_eye[0] + right_eye[0]) / 2
    cy = (left_eye[1] + right_eye[1]) / 2
    eye_dist = max(1.0, abs(right_eye[0] - left_eye[0]))

    h_off = cx - nose[0]
    v_off = cy - nose[1]
    h_ratio = h_off / (eye_dist * 0.35)
    v_ratio = v_off / (eye_dist * 0.25)

    h_th, v_th = 0.9, 1.1
    if abs(h_ratio) > h_th:
        gaze = "right" if h_ratio > 0 else "left"
    elif abs(v_ratio) > v_th:
        gaze = "below" if v_ratio > 0 else "up"
    else:
        gaze = "front"
    return gaze, h_ratio, v_ratio


def smooth_predictions(gender, emotion, eye_gaze):
    now = time.time()
    gender_deque.append((gender, now))
    emotion_deque.append((emotion, now))
    eye_gaze_deque.append(eye_gaze)

    recent_genders = [g for g,t in gender_deque if now - t < 2.0]
    stable_gender = max(set(recent_genders), key=recent_genders.count) if recent_genders else gender

    recent_emotions = [e for e,t in emotion_deque if now - t < 1.0]
    stable_emotion = max(set(recent_emotions), key=recent_emotions.count) if recent_emotions else emotion

    if len(eye_gaze_deque) >= 3:
        stable_eye = max(set(eye_gaze_deque), key=list(eye_gaze_deque).count)
    else:
        stable_eye = eye_gaze
    return stable_gender, stable_emotion, stable_eye


def draw_gaze_direction(frame, kpts, gaze):
    # 랜드마크 점은 그리지 않고, 화살표/원만 표시
    if not kpts or len(kpts) < 2:
        return
    left_eye, right_eye = kpts[0], kpts[1]
    eyes_center = np.mean(np.array([left_eye, right_eye]), axis=0).astype(int)
    arrow_len = 50

    if gaze == "left":
        end = (eyes_center[0]-arrow_len, eyes_center[1]); color = (0,255,255)
    elif gaze == "right":
        end = (eyes_center[0]+arrow_len, eyes_center[1]); color = (0,255,255)
    elif gaze == "up":
        end = (eyes_center[0], eyes_center[1]-arrow_len); color = (255,0,255)
    elif gaze == "below":
        end = (eyes_center[0], eyes_center[1]+arrow_len); color = (255,0,255)
    else:
        cv2.circle(frame, tuple(eyes_center), 8, (0,255,0), 2)
        cv2.circle(frame, tuple(eyes_center), 4, (0,255,0), -1)
        return
    cv2.arrowedLine(frame, tuple(eyes_center), end, color, 3, tipLength=0.3)


class FaceRecognitionApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.cap = capture_video()
        self.last_update_time = time.time()
        self.age = None
        self.cached = None
        self.timer.start(40)  # 25fps 정도 목표

    def initUI(self):
        self.setWindowTitle('Real-Time Facial Recognition (YOLO face) + Analysis')
        self.setGeometry(100, 100, 1280, 720)
        self.label = QtWidgets.QLabel(self)
        self.label.resize(1280, 720)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret: return

        faces, kpts_list = detect_faces_and_landmarks(frame)
        current = time.time()

        # 여러 얼굴 중 첫 번째만 분석(속도/간결성)
        for i in range(min(1, len(faces))):
            f = faces[i]
            x, y, w, h = f["x"], f["y"], f["w"], f["h"]
            x2, y2 = x+w, y+h
            face_region = frame[max(0,y):max(0,y2), max(0,x):max(0,x2)]

            if face_region.size == 0: continue

            if current - self.last_update_time > 1.0:
                preds = analyze_face(face_region)
                self.age = int(preds.get('age', 25)) if preds.get('age') is not None else None
                g = preds.get('gender', {})
                gender = 'M' if g.get('Man',0) >= g.get('Woman',0) else 'F'
                emo_scores = preds.get('emotion', {})
                emotion, _ = measure_emotion_intensity(emo_scores)

                gaze, h_ratio, v_ratio = eye_gaze_estimation_from_5pts(kpts_list[i]) if i < len(kpts_list) else ("front",0,0)
                stable_g, stable_e, stable_eye = smooth_predictions(gender, emotion, gaze)
                self.cached = (stable_g, stable_e, stable_eye, h_ratio, v_ratio)
                self.last_update_time = current
            else:
                if self.cached:
                    stable_g, stable_e, stable_eye, h_ratio, v_ratio = self.cached
                else:
                    stable_g, stable_e, stable_eye, h_ratio, v_ratio = 'M','neutral','front',0,0

            # 텍스트 표시
            cv2.putText(frame, f"Age: {self.age if self.age is not None else 'N/A'}",
                        (x, y-80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(frame, f"Gender: {'Male' if stable_g=='M' else 'Female'}",
                        (x, y-60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(frame, f"Emotion: {stable_e}",
                        (x, y-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(frame, f"Eye Gaze: Looking {stable_eye.title()}",
                        (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.putText(frame, f"H: {h_ratio:.2f}, V: {v_ratio:.2f}",
                        (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)

            # 화살표(점 없음)
            if i < len(kpts_list):
                draw_gaze_direction(frame, kpts_list[i], stable_eye)

        self.display_frame(frame)

    def display_frame(self, frame):
        h, w, ch = frame.shape
        qImg = QtGui.QImage(frame.data, w, h, 3*w, QtGui.QImage.Format_BGR888)
        self.label.setPixmap(QtGui.QPixmap.fromImage(qImg))

    def closeEvent(self, event):
        try:
            if self.cap: self.cap.release()
        finally:
            cv2.destroyAllWindows()
            event.accept()


def run_app():
    app = QtWidgets.QApplication(sys.argv)
    win = FaceRecognitionApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run_app()
