"""
streamlit_fatigue.py
Run: pip install streamlit streamlit-webrtc mediapipe opencv-python numpy
Then: streamlit run streamlit_fatigue.py
Open the local URL printed by Streamlit to access the dashboard.
"""

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, ClientSettings
import numpy as np
import cv2
import mediapipe as mp
from collections import deque
import av
import time

st.set_page_config(page_title="Fatigue Detection (Realtime)", layout="wide")

# sidebar
st.sidebar.header("Settings")
EAR_THRESHOLD = st.sidebar.slider("EAR threshold (lower -> more sensitive)", 0.12, 0.30, 0.21, 0.01)
EAR_CONSEC_FRAMES = st.sidebar.slider("Frames to trigger (eyes closed)", 5, 30, 12, 1)
MAR_THRESHOLD = st.sidebar.slider("MAR threshold (yawn)", 0.2, 1.0, 0.6, 0.01)
SMOOTH_WINDOW = st.sidebar.slider("Smoothing window (frames)", 1, 30, 10, 1)

st.title("Realtime Fatigue Detection Dashboard")
st.markdown("Using MediaPipe face mesh + EAR/MAR. Minimal JS, Python only.")

# state
prob_deque = deque(maxlen=SMOOTH_WINDOW)
chart = st.empty()

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]
MOUTH_IDX = [61, 291, 81, 311, 78, 308]

def euclidean(a,b):
    return np.linalg.norm(np.array(a)-np.array(b))

def compute_ear(landmarks, idxs, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idxs]
    A = euclidean(pts[1], pts[5])
    B = euclidean(pts[2], pts[4])
    C = euclidean(pts[0], pts[3])
    if C == 0: return 0.0
    return (A+B)/(2.0*C)

def compute_mar(landmarks, idxs, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idxs]
    A = euclidean(pts[1], pts[5])
    B = euclidean(pts[2], pts[4])
    C = euclidean(pts[0], pts[3])
    if C == 0: return 0.0
    return (A+B)/(2.0*C)

class FatigueTransformer(VideoTransformerBase):
    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                               refine_landmarks=True, min_detection_confidence=0.5)
        self.ear_buf = deque(maxlen=SMOOTH_WINDOW)
        self.closed_frames = 0
        self.last_alert = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        h,w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)
        label = "No face"
        color = (255,255,0)

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            left = compute_ear(lm, LEFT_EYE_IDX, w,h)
            right = compute_ear(lm, RIGHT_EYE_IDX, w,h)
            ear = (left+right)/2.0
            self.ear_buf.append(ear)
            smooth_ear = float(np.mean(list(self.ear_buf)))
            if smooth_ear < EAR_THRESHOLD:
                self.closed_frames += 1
            else:
                self.closed_frames = 0

            mar = compute_mar(lm, MOUTH_IDX, w,h)
            # simple pseudo-prob: invert and clamp because lower ear -> higher fatigue
            pseudo_prob = min(max((EAR_THRESHOLD - smooth_ear) / EAR_THRESHOLD, 0.0), 1.0)

            label = f"{'FATIGUED' if self.closed_frames >= EAR_CONSEC_FRAMES else 'ALERT'} {pseudo_prob:.2f}"
            color = (0,0,255) if self.closed_frames >= EAR_CONSEC_FRAMES else (0,255,0)

            # draw some landmarks
            for i in LEFT_EYE_IDX + RIGHT_EYE_IDX + MOUTH_IDX:
                x = int(lm[i].x * w); y = int(lm[i].y * h)
                cv2.circle(img, (x,y), 1, (0,255,0), -1)
            cv2.putText(img, label, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            # append to chart deque
            prob_deque.append(pseudo_prob)

        else:
            prob_deque.append(0.0)

        # update chart (use st.empty outside; but we update inside transformer by returning frame and letting main update chart)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# WebRTC config
webrtc_ctx = webrtc_streamer(key="fatigue", video_transformer_factory=FatigueTransformer,
                            media_stream_constraints={"video": True, "audio": False},
                            client_settings=ClientSettings(media_stream_constraints={"video": True, "audio": False}),
                            async_transform=True)

# Chart area: update every 0.5s while streamer running
chart_area = st.empty()
if webrtc_ctx.state.playing:
    st.write("Streaming... Close tab or press Stop to end.")
    while webrtc_ctx.state.playing:
        if len(prob_deque) > 0:
            vals = list(prob_deque)
            chart_area.line_chart({"fatigue_score": vals})
        else:
            chart_area.line_chart({"fatigue_score": [0]})
        time.sleep(0.4)
else:
    st.write("Click Start to open webcam.")
