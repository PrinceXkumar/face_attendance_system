import cv2
import mediapipe as mp
import os
import numpy as np
import pandas as pd
from datetime import datetime

# =========================
# CONFIG
# =========================
DATASET_PATH = "dataset"
ATTENDANCE_FILE = "attendance.csv"
EXPECTED_COLUMNS = ["Name", "Date", "Punch_In", "Punch_Out"]
PUNCH_OUT_COOLDOWN = 30  # seconds

mp_face = mp.solutions.face_detection

# =========================
# LOAD DATASET & TRAIN MODEL
# =========================
faces = []
labels = []
label_map = {}
label_id = 0

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (200, 200))
        faces.append(img)
        labels.append(label_id)

    label_id += 1

faces = np.array(faces)
labels = np.array(labels)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, labels)

print("✅ Face recognizer trained successfully")

# =========================
# LOAD / CREATE ATTENDANCE CSV SAFELY
# =========================
if os.path.exists(ATTENDANCE_FILE):
    df = pd.read_csv(ATTENDANCE_FILE)
    df = df.reindex(columns=EXPECTED_COLUMNS, fill_value="")
else:
    df = pd.DataFrame(columns=EXPECTED_COLUMNS)

# =========================
# START CAMERA
# =========================
cap = cv2.VideoCapture(0)

with mp_face.FaceDetection(min_detection_confidence=0.7) as face_detection:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb)

        display_name = "Unknown"

        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w = gray.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                face = gray[y:y+bh, x:x+bw]

                if face.size == 0:
                    continue

                face = cv2.resize(face, (200, 200))
                label, confidence = recognizer.predict(face)

                if confidence < 100:
                    name = label_map[label]
                    display_name = name

                    today = datetime.now().date().isoformat()
                    now_time = datetime.now().strftime("%H:%M:%S")

                    record = df[(df["Name"] == name) & (df["Date"] == today)]

                    # ---- PUNCH IN ----
                    if record.empty:
                        df.loc[len(df)] = [name, today, now_time, ""]
                        print(f"🟢 Punch-In marked for {name}")

                    # ---- PUNCH OUT (WITH COOLDOWN) ----
                    elif record.iloc[0]["Punch_Out"] == "":
                        punch_in_time = datetime.strptime(
                            record.iloc[0]["Punch_In"], "%H:%M:%S"
                        )
                        current_time = datetime.strptime(now_time, "%H:%M:%S")

                        time_diff = (current_time - punch_in_time).seconds

                        if time_diff >= PUNCH_OUT_COOLDOWN:
                            df.loc[record.index[0], "Punch_Out"] = now_time
                            print(f"🔴 Punch-Out marked for {name}")

                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        cv2.putText(
            frame,
            display_name,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.imshow("Face Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# =========================
# CLEANUP & SAVE
# =========================
cap.release()
cv2.destroyAllWindows()
df.to_csv(ATTENDANCE_FILE, index=False)

print("✅ Attendance saved successfully")
