## Face Attendance System

A simple **face-based attendance** workflow using your webcam:

- **Register** a person (capture face images into a dataset)
- **Recognize** faces live
- **Mark attendance** (Punch-In / Punch-Out) into a CSV
- **View attendance** in a small Streamlit UI

## Project structure

- `register_face.py`: capture ~40 face images for a person into `dataset/<Name>/`
- `attendance_system.py`: train recognizer from `dataset/`, then recognize + mark Punch-In/Punch-Out into `attendance.csv`
- `recognize_face.py`: recognition only (no attendance CSV)
- `streamlit_app.py`: view `attendance.csv` in a browser UI
- `mediapipe_test.py`: quick webcam face-detection test

## Requirements

- Python **3.9+** recommended
- A working webcam

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start (recommended flow)

### 1) Register a face (create your dataset)

```bash
python register_face.py
```

- Enter your name when prompted (this becomes the folder name under `dataset/`)
- The script captures up to **40** grayscale face images
- Press **Q** to stop early

### 2) Mark attendance (recognize + punch in/out)

```bash
python attendance_system.py
```

- Shows a window: **“Face Attendance System”**
- Press **Q** to quit
- Output file: `attendance.csv`

Punch logic:

- **Punch-In**: first time you’re recognized today
- **Punch-Out**: recorded later (after a small cooldown) when you’re recognized again

### 3) View attendance in Streamlit

```bash
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Notes (privacy / GitHub)

This repo is configured to avoid uploading personal data by default:

- `dataset/` (face images) is **gitignored**
- `attendance.csv` is **gitignored**

So GitHub contains only the code, not your images/attendance records.

## Troubleshooting

### “AttributeError: module 'cv2' has no attribute 'face'”

Install OpenCV contrib (this project uses `cv2.face.LBPHFaceRecognizer_create()`):

```bash
pip uninstall -y opencv-python
pip install opencv-contrib-python
```

### Camera not opening / black screen

- Close any other app using the camera (Zoom/Teams/browser)
- Try changing camera index in code: `cv2.VideoCapture(0)` → `cv2.VideoCapture(1)`

### No faces detected

- Improve lighting and face the camera
- Try `python mediapipe_test.py` to confirm detection works



