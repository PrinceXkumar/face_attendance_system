## Face Attendance System

This project contains a simple face-attendance workflow (register → recognize → mark attendance).

### Quick start

- Install Python (3.9+ recommended)
- Install dependencies you use (example):

```bash
pip install opencv-python mediapipe streamlit
```

### Run

- **Register face**: run `register_face.py`
- **Recognize face / attendance**: run `recognize_face.py`
- **Streamlit UI**: run:

```bash
streamlit run streamlit_app.py
```

### Notes

- `dataset/` and `attendance.csv` are gitignored by default to avoid uploading personal images/data. Add your own data locally.


