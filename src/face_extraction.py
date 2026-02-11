import cv2
import os

# Load Haar Cascade
CASCADE_PATH = os.path.join(
    os.path.dirname(__file__),
    "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

def extract_faces(video_path, save_dir, frame_gap=15):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    frame_id = 0
    img_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_gap == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(60, 60)
            )

            for (x, y, w, h) in faces:
                face = frame[y:y+h, x:x+w]
                if face.size > 0:
                    face = cv2.resize(face, (224, 224))
                    name = os.path.basename(video_path)
                    cv2.imwrite(
                        os.path.join(save_dir, f"{name}_{img_id}.jpg"),
                        face
                    )
                    img_id += 1

        frame_id += 1

    cap.release()
