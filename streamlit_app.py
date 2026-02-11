import streamlit as st
import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from imutils import face_utils
import time
import pandas as pd
from collections import deque
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
import matplotlib.pyplot as plt
from datetime import datetime

# ---------------------------------
# Streamlit setup
# ---------------------------------
st.set_page_config(page_title="Fatigue Detection System", layout="wide")
st.title("🧠 Real-Time Fatigue Detection System for Patients")

# ---------------------------------
# Load Models
# ---------------------------------
@st.cache_resource
def load_models():
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    return detector, predictor

detector, predictor = load_models()

# ---------------------------------
# Thresholds and Constants
# ---------------------------------
EAR_THRESHOLD = 0.21
MAR_THRESHOLD = 0.7
CONSEC_FRAMES_FATIGUE = 15
BLINK_CONSEC_FRAMES = 3

# ---------------------------------
# Helper Functions
# ---------------------------------
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[13], mouth[19])
    B = dist.euclidean(mouth[14], mouth[18])
    C = dist.euclidean(mouth[15], mouth[17])
    D = dist.euclidean(mouth[12], mouth[16])
    return (A + B + C) / (3.0 * D)

# ---------------------------------
# Initialize Session State
# ---------------------------------
if "run_detection" not in st.session_state:
    st.session_state.run_detection = False

if "ear_data" not in st.session_state:
    st.session_state.ear_data = []
    
if "mar_data" not in st.session_state:
    st.session_state.mar_data = []
    
if "time_data" not in st.session_state:
    st.session_state.time_data = []
    
if "total_blinks" not in st.session_state:
    st.session_state.total_blinks = 0
    
if "fatigue_score" not in st.session_state:
    st.session_state.fatigue_score = 0
    
if "blink_rate" not in st.session_state:
    st.session_state.blink_rate = 0

if "session_completed" not in st.session_state:
    st.session_state.session_completed = False

# ---------------------------------
# Streamlit Buttons
# ---------------------------------
col_btn1, col_btn2 = st.columns(2)

with col_btn1:
    if st.button("▶ Start Detection", use_container_width=True):
        st.session_state.run_detection = True
        st.session_state.session_completed = False
        # Reset data for new session
        st.session_state.ear_data = []
        st.session_state.mar_data = []
        st.session_state.time_data = []
        st.session_state.total_blinks = 0
        st.session_state.fatigue_score = 0
        st.session_state.blink_rate = 0
        st.rerun()

with col_btn2:
    if st.button("⏹ Stop Detection", use_container_width=True):
        st.session_state.run_detection = False
        if len(st.session_state.ear_data) > 0:
            st.session_state.session_completed = True
        st.rerun()

# ---------------------------------
# Layout
# ---------------------------------
FRAME_WINDOW = st.image([])
col1, col2 = st.columns(2)
with col1:
    st.markdown("### 👁 Eye Aspect Ratio (EAR) over Time")
    ear_chart_placeholder = st.empty()
with col2:
    st.markdown("### 👄 Mouth Aspect Ratio (MAR) over Time")
    mar_chart_placeholder = st.empty()

fatigue_bar = st.progress(0)
blink_text = st.empty()
status_text = st.empty()
blink_rate_text = st.empty()

# ---------------------------------
# Run Detection Loop
# ---------------------------------
if st.session_state.run_detection:
    cap = cv2.VideoCapture(0)
    
    # Initialize local variables
    blink_counter = 0
    consecutive_fatigue_frames = 0
    ear_window = deque(maxlen=10)
    mar_window = deque(maxlen=10)
    start_time = time.time()

    while st.session_state.run_detection:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access webcam. Please check your camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)

        for rect in rects:
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
            leftEye = shape[36:42]
            rightEye = shape[42:48]
            mouth = shape[48:68]

            ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
            mar = mouth_aspect_ratio(mouth)

            ear_window.append(ear)
            mar_window.append(mar)
            avg_ear = np.mean(ear_window)
            avg_mar = np.mean(mar_window)

            # Blink detection
            if ear < EAR_THRESHOLD:
                blink_counter += 1
            else:
                if blink_counter >= BLINK_CONSEC_FRAMES:
                    st.session_state.total_blinks += 1
                blink_counter = 0

            # Fatigue detection
            if avg_ear < EAR_THRESHOLD or avg_mar > MAR_THRESHOLD:
                consecutive_fatigue_frames += 1
            else:
                consecutive_fatigue_frames = 0

            fatigue_detected = consecutive_fatigue_frames >= CONSEC_FRAMES_FATIGUE
            st.session_state.fatigue_score = min(100, int(((1 - avg_ear) * 160 + avg_mar * 120) / 2))

            # Calculate blink rate
            elapsed_minutes = (time.time() - start_time) / 60
            st.session_state.blink_rate = st.session_state.total_blinks / elapsed_minutes if elapsed_minutes > 0 else 0

            # Draw on frame
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"MAR: {avg_mar:.2f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"Blinks: {st.session_state.total_blinks}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if fatigue_detected:
                cv2.putText(frame, "WARNING: FATIGUE DETECTED!", (120, 400),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            # Store data
            current_time = time.time() - start_time
            st.session_state.ear_data.append(avg_ear)
            st.session_state.mar_data.append(avg_mar)
            st.session_state.time_data.append(current_time)

        # Display frame
        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Update charts
        if len(st.session_state.ear_data) > 0:
            ear_df = pd.DataFrame({"EAR": st.session_state.ear_data[-30:]}, 
                                index=st.session_state.time_data[-30:])
            ear_chart_placeholder.line_chart(ear_df, height=250)

            mar_df = pd.DataFrame({"MAR": st.session_state.mar_data[-30:]}, 
                                index=st.session_state.time_data[-30:])
            mar_chart_placeholder.line_chart(mar_df, height=250)

        # Update metrics
        fatigue_bar.progress(min(st.session_state.fatigue_score, 100))
        blink_text.markdown(f"**👀 Total Blinks:** {st.session_state.total_blinks}")
        blink_rate_text.markdown(f"**🔁 Blink Rate:** {st.session_state.blink_rate:.2f} blinks/min")
        status_text.markdown(f"**🧮 Fatigue Score:** {st.session_state.fatigue_score}/100")

        # Exit if user presses Stop
        if not st.session_state.run_detection:
            break

    cap.release()
    st.success("✅ Detection stopped successfully!")

# ---------------------------------
# Generate Report After Stop
# ---------------------------------
if st.session_state.session_completed and len(st.session_state.ear_data) > 0:
    st.markdown("---")
    st.markdown("## 📊 Session Analysis Report")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Blinks", st.session_state.total_blinks)
    with col2:
        st.metric("Blink Rate", f"{st.session_state.blink_rate:.2f}/min")
    with col3:
        st.metric("Avg EAR", f"{np.mean(st.session_state.ear_data):.3f}")
    with col4:
        st.metric("Fatigue Score", f"{st.session_state.fatigue_score}/100")

    # Generate charts
    st.write("### 📈 Detailed Analysis")
    
    # EAR Chart
    plt.figure(figsize=(10, 4))
    plt.plot(st.session_state.time_data, st.session_state.ear_data, 
             label='EAR', linewidth=2, color='blue')
    plt.axhline(y=EAR_THRESHOLD, color='r', linestyle='--', label='Threshold')
    plt.xlabel("Time (seconds)")
    plt.ylabel("Eye Aspect Ratio")
    plt.title("Eye Aspect Ratio Over Time")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    ear_chart_path = "ear_chart.png"
    plt.savefig(ear_chart_path, dpi=150)
    plt.close()

    # MAR Chart
    plt.figure(figsize=(10, 4))
    plt.plot(st.session_state.time_data, st.session_state.mar_data, 
             color='orange', label='MAR', linewidth=2)
    plt.axhline(y=MAR_THRESHOLD, color='r', linestyle='--', label='Threshold')
    plt.xlabel("Time (seconds)")
    plt.ylabel("Mouth Aspect Ratio")
    plt.title("Mouth Aspect Ratio Over Time")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    mar_chart_path = "mar_chart.png"
    plt.savefig(mar_chart_path, dpi=150)
    plt.close()

    # Display charts in Streamlit
    col1, col2 = st.columns(2)
    with col1:
        st.image(ear_chart_path)
    with col2:
        st.image(mar_chart_path)

    # Calculate statistics
    avg_ear = np.mean(st.session_state.ear_data)
    avg_mar = np.mean(st.session_state.mar_data)
    session_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Generate PDF
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    # PDF Header
    elements.append(Paragraph("<b>Shiv Nadar University Chennai</b>", styles["Title"]))
    elements.append(Paragraph("<b>Department of Computer Science and Engineering</b>", styles["Heading2"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("<b>Fatigue Detection System - Session Report</b>", styles["Heading1"]))
    elements.append(Spacer(1, 24))
    
    # Report metadata
    elements.append(Paragraph(f"<b>Report Generated:</b> {session_time}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Session Duration:</b> {st.session_state.time_data[-1]:.1f} seconds", styles["Normal"]))
    elements.append(Spacer(1, 24))

    # Session summary
    elements.append(Paragraph("<b>Session Summary</b>", styles["Heading2"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"<b>Total Blinks:</b> {st.session_state.total_blinks}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Blink Rate:</b> {st.session_state.blink_rate:.2f} blinks/min", styles["Normal"]))
    elements.append(Paragraph(f"<b>Average EAR:</b> {avg_ear:.3f}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Average MAR:</b> {avg_mar:.3f}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Final Fatigue Score:</b> {st.session_state.fatigue_score}/100", styles["Normal"]))
    elements.append(Spacer(1, 24))
    
    # Charts
    elements.append(Paragraph("<b>Eye Aspect Ratio Trend</b>", styles["Heading3"]))
    elements.append(Spacer(1, 6))
    elements.append(RLImage(ear_chart_path, width=450, height=180))
    elements.append(Spacer(1, 18))
    
    elements.append(Paragraph("<b>Mouth Aspect Ratio Trend</b>", styles["Heading3"]))
    elements.append(Spacer(1, 6))
    elements.append(RLImage(mar_chart_path, width=450, height=180))
    elements.append(Spacer(1, 18))

    # Interpretation
    elements.append(Paragraph("<b>Interpretation</b>", styles["Heading2"]))
    elements.append(Spacer(1, 12))
    
    if st.session_state.fatigue_score > 70:
        interpretation = "High fatigue levels detected. Recommend immediate rest."
    elif st.session_state.fatigue_score > 40:
        interpretation = "Moderate fatigue detected. Consider taking a break."
    else:
        interpretation = "Low fatigue levels. Continue monitoring."
    
    elements.append(Paragraph(interpretation, styles["Normal"]))

    # Build PDF
    doc.build(elements)
    buffer.seek(0)

    # Download button
    st.markdown("---")
    st.download_button(
        label="📄 Download Complete PDF Report",
        data=buffer,
        file_name=f"Fatigue_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        use_container_width=True
    )
    
    st.success("✅ Report generated successfully! Click the button above to download.")
    
    # Option to start new session
    if st.button("🔄 Start New Session", use_container_width=True):
        st.session_state.session_completed = False
        st.session_state.ear_data = []
        st.session_state.mar_data = []
        st.session_state.time_data = []
        st.session_state.total_blinks = 0
        st.session_state.fatigue_score = 0
        st.session_state.blink_rate = 0
        st.rerun()

elif not st.session_state.run_detection and not st.session_state.session_completed:
    st.info("👆 Click 'Start Detection' to begin monitoring fatigue levels.")