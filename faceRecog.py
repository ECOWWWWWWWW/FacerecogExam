from deepface import DeepFace
import cv2
import pickle
import os

# Ask user for name
user_name = input("Enter your name for enrollment: ").strip()

# Folder to save embeddings
save_folder = "face_encodings"
os.makedirs(save_folder, exist_ok=True)

video = cv2.VideoCapture(0)
print("Position your face in front of the camera... Press 's' to save, 'q' to quit.")

while True:
    ret, frame = video.read()
    if not ret:
        continue

    detections = []

    try:
        # Detect faces
        detections = DeepFace.extract_faces(frame, enforce_detection=False)

        for face in detections:
            x = face['facial_area']['x']
            y = face['facial_area']['y']
            w = face['facial_area']['w']
            h = face['facial_area']['h']

            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Press 's' to save this face", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    except Exception:
        pass  # ignore detection errors

    cv2.imshow("Face Enrollment", frame)
    key = cv2.waitKey(1) & 0xFF

    # Save embedding if 's' is pressed and at least one face detected
    if key == ord('s') and detections:
        cropped_face = detections[0]['face']
        embedding = DeepFace.represent(cropped_face, model_name='Facenet',enforce_detection=False)[0]["embedding"]

        file_path = os.path.join(save_folder, f"{user_name}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(embedding, f)

        print(f"✅ Face embedding saved for {user_name} at {file_path}")
        cv2.putText(frame, f"Saved: {user_name}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Face Enrollment", frame)
        cv2.waitKey(2000)
        break

    elif key == ord('q'):
        break

video.release()
cv2.destroyAllWindows()