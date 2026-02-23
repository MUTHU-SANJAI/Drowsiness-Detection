# Drowsiness Detection System

Real-time fatigue detection system using eye aspect ratio (EAR) and mouth aspect ratio (MAR) analysis.

## Prerequisites

- Python 3.7 or higher
- Webcam
- Windows OS (for dlib installation instructions below)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/MUTHU-SANJAI/Drowsiness-Detection.git
cd Drowsiness-Detection
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

```bash
venv\Scripts\activate
```

### 4. Install All Dependencies

```bash
pip install -r requirements.txt
```

**Note:** The requirements.txt includes dlib for Python 3.14 on Windows. If you're using a different Python version, you may need to install dlib separately from: https://github.com/eddiehe99/dlib-whl/releases

The required `shape_predictor_68_face_landmarks.dat` model file is already included in the repository.

## Running the Application

### Streamlit App (Recommended)

```bash
streamlit run streamlit_app.py
```

### Flask App

```bash
python app.py
```

Then open your browser and navigate to `http://localhost:5000`

## Features

- Real-time drowsiness detection using webcam
- Eye Aspect Ratio (EAR) monitoring
- Mouth Aspect Ratio (MAR) monitoring
- Blink detection and counting
- Fatigue score calculation
- Session report generation with PDF export
- Visual charts and analytics

## Usage

1. Click "Start Detection" to begin monitoring
2. Look at the camera - the system will analyze your facial features
3. Click "Stop Detection" when finished
4. Download the PDF report with session analytics

## Thresholds

- EAR Threshold: 0.21
- MAR Threshold: 0.7
- Consecutive Frames for Fatigue: 15

## Technologies Used

- Streamlit - Web interface
- OpenCV - Video processing
- dlib - Facial landmark detection
- NumPy & SciPy - Mathematical operations
- Matplotlib - Data visualization
- ReportLab - PDF generation

## License

MIT License
