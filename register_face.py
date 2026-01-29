import cv2
import mediapipe as mp
import os

# ---------- SAFE NAME INPUT ----------
while True:
    name = input("Enter your name: ").strip()
    if name:
        break
    print("❌ Name cannot be empty. Please enter your name.")

# ---------- DATASET SETUP ----------
dataset_dir = "dataset"
user_dir = os.path.join(dataset_dir, name)
os.makedirs(user_dir, exist_ok=True)

# ---------- MEDIAPIPE SETUP ----------
mp_face = mp.solutions.face_detection

# ---------- CAMERA SETUP ----------
cap = cv2.VideoCapture(0)
count = 0
MAX_IMAGES = 40

print("📸 Face registration started...")
print("👉 Look at the camera and move your head slightly")

with mp_face.FaceDetection(min_detection_confidence=0.7) as face_detection:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera not working")
            break

        # Convert for processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_detection.process(rgb)

        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w = gray.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                # Safety bounds
                if x < 0 or y < 0 or x + bw > w or y + bh > h:
                    continue

                face = gray[y:y + bh, x:x + bw]

                if face.size != 0:
                    face = cv2.resize(face, (200, 200))
                    count += 1
                    cv2.imwrite(f"{user_dir}/{count}.jpg", face)

                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"Images Captured: {count}/{MAX_IMAGES}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Face Registration (Press Q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        if count >= MAX_IMAGES:
            break

cap.release()
cv2.destroyAllWindows()

print(f"✅ Face registration completed for {name}")
print(f"📁 Images saved in: dataset/{name}/")
print(f"📸 Total images: {count}")
