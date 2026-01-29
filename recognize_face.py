import cv2
import mediapipe as mp
import os
import numpy as np

mp_face = mp.solutions.face_detection

DATASET_PATH = "dataset"

faces = []
labels = []
label_map = {}

current_label = 0

# Load dataset
for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    label_map[current_label] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        labels.append(current_label)

    current_label += 1

faces = np.array(faces)
labels = np.array(labels)

# Train recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, labels)

print("✅ Face recognizer trained")

cap = cv2.VideoCapture(0)

with mp_face.FaceDetection(min_detection_confidence=0.7) as face_detection:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb)

        name = "Unknown"

        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w = gray.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                face = gray[y:y+bh, x:x+bw]

                if face.size != 0:
                    face = cv2.resize(face, (200, 200))
                    label, confidence = recognizer.predict(face)

                    if confidence < 100:
                        name = label_map[label]

                cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0,255,0), 2)

        cv2.putText(frame, name, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
