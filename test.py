import cv2
import os
import sys
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Create a face landmarker instance with the new API
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options=base_options,
                                       output_face_blendshapes=True,
                                       output_facial_transformation_matrixes=True,
                                       num_faces=1)
landmarker = vision.FaceLandmarker.create_from_options(options)

# Load cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
'haarcascade_frontalface_default.xml')

smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
'haarcascade_smile.xml')

ENCODINGS_DIR = "encodings"

# Get robust face embedding from MediaPipe landmarks and blendshapes
def get_face_embedding(frame):
    """Extract robust face embedding using MediaPipe landmarks and blendshapes."""
    rgb_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    detection_result = landmarker.detect(rgb_frame)
    
    if not detection_result.face_landmarks or len(detection_result.face_landmarks) == 0:
        return None
    
    # Get landmarks
    landmarks = detection_result.face_landmarks[0]
    landmark_coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).astype(np.float32)
    
    # Normalize landmarks to be translation/scale invariant
    # Center at origin
    center = np.mean(landmark_coords, axis=0)
    landmark_coords_normalized = landmark_coords - center
    
    # Scale by max distance
    max_dist = np.max(np.linalg.norm(landmark_coords_normalized, axis=1))
    if max_dist > 0:
        landmark_coords_normalized = landmark_coords_normalized / max_dist
    
    # Flatten normalized landmarks
    normalized_landmarks = landmark_coords_normalized.flatten().astype(np.float32)
    
    # Get blendshapes if available
    blendshape_scores = np.array([0.0])
    if detection_result.face_blendshapes and len(detection_result.face_blendshapes) > 0:
        blendshape_scores = np.array([shape.score for shape in detection_result.face_blendshapes[0]]).astype(np.float32)
    
    # Combine normalized landmarks and blendshapes into one embedding
    embedding = np.concatenate([normalized_landmarks, blendshape_scores])
    return embedding

# ---------------- CAMERA ----------------
def open_camera():
    for index in range(5):
        cam = cv2.VideoCapture(index)
        if cam.isOpened():
            print(f"Using camera index: {index}")
            return cam
    return None

# ---------------- EMOTION DETECTION (LANDMARKS) ----------------

def detect_emotion(frame, face_rect=None):
    """Detect happy/sad using MediaPipe face blendshapes."""
    rgb_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    detection_result = landmarker.detect(rgb_frame)
    
    if not detection_result.face_blendshapes or len(detection_result.face_blendshapes) == 0:
        return "Unknown", {"Happy": 0, "Sad": 0}

    # Get blendshapes
    blendshapes = {shape.category_name: shape.score for shape in detection_result.face_blendshapes[0]}
    
    # Extract relevant blendshapes for emotion
    mouth_smile = blendshapes.get("mouthSmileLeft", 0) + blendshapes.get("mouthSmileRight", 0)
    mouth_frown = blendshapes.get("mouthFrownLeft", 0) + blendshapes.get("mouthFrownRight", 0)
    brow_down_left = blendshapes.get("browDownLeft", 0)
    brow_down_right = blendshapes.get("browDownRight", 0)
    brow_up_left = blendshapes.get("browInnerUp", 0)
    brow_up_right = blendshapes.get("browOuterUpRight", 0)
    
    # Happy: smile + raised brows
    happy_score = (mouth_smile * 0.6) + ((brow_up_left + brow_up_right) * 0.2)
    
    # Sad: frown + lowered brows
    sad_score = (mouth_frown * 0.6) + ((brow_down_left + brow_down_right) * 0.2)
    
    # Normalize to 0-1
    total = happy_score + sad_score
    if total < 0.05:
        # No strong emotion detected
        happy_score = 0.5
        sad_score = 0.5
    else:
        happy_score = happy_score / total
        sad_score = sad_score / total
    
    percentages = {
        "Happy": int(round(happy_score * 100)),
        "Sad": int(round(sad_score * 100)),
    }
    
    # Ensure they add up to 100
    diff = 100 - sum(percentages.values())
    if diff != 0:
        if percentages["Happy"] > percentages["Sad"]:
            percentages["Happy"] += diff
        else:
            percentages["Sad"] += diff
    
    dominant = "Happy" if percentages["Happy"] > percentages["Sad"] else "Sad"
    return dominant, percentages

# ---------------- REGISTER ----------------
def register_user(camera, name):
    os.makedirs(ENCODINGS_DIR, exist_ok=True)

    print(f"Registering {name} (SPACE to capture, Q to cancel)")

    while True:
        ret, frame = camera.read()
        if not ret:
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.imshow("Register", frame)
        key = cv2.waitKey(1)

        if key == ord('q'):
            return False

        elif key == ord(' '):
            if len(faces) == 0:
                print("No face detected")
                continue

            # Get embedding from full frame (MediaPipe works better on full frames)
            embedding = get_face_embedding(frame)
            if embedding is None:
                print("Could not extract face. Try again.")
                continue
            
            x, y, w, h = faces[0]
            name_file = os.path.join(ENCODINGS_DIR, name)
            np.save(name_file, embedding)

            print("Saved!")
            return True

# ---------------- COMPARE ----------------
def compare_faces(enc1, enc2, tol=1.5):
    # Use Euclidean distance for embedding comparison
    dist = np.linalg.norm(enc1 - enc2)
    return dist <= tol

# ---------------- LOAD ----------------
def load_faces():
    faces = []
    if not os.path.exists(ENCODINGS_DIR):
        return faces

    for file in os.listdir(ENCODINGS_DIR):
        if file.endswith(".npy"):
            name = file.replace(".npy", "")
            enc = np.load(os.path.join(ENCODINGS_DIR, file))
            faces.append((name, enc))

    return faces

# ---------------- DETECTION LOOP ----------------
def run_detection(camera):
    known_faces = load_faces()
    print(f"Loaded {len(known_faces)} registered faces: {[name for name, _ in known_faces]}")
    print("Press Q to quit")
    while True:
        ret, frame = camera.read()
        if not ret:
            break

        # Face recognition (keep as before)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            # Get face embedding from full frame (MediaPipe works better this way)
            encoding = get_face_embedding(frame)
            if encoding is None:
                continue

            name = "Unknown"
            best_dist = float('inf')
            for known_name, known_enc in known_faces:
                dist = np.linalg.norm(known_enc - encoding)
                if dist < best_dist:
                    best_dist = dist
                    name = known_name
                if dist <= 1.5:
                    break

            dominant_emotion, emotion_scores = detect_emotion(frame)

            # Draw UI
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, name, (x, y-30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"{dominant_emotion}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            cv2.putText(frame, f"Happy: {emotion_scores['Happy']}%", (x, y+h+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,0), 1)
            cv2.putText(frame, f"Sad: {emotion_scores['Sad']}%", (x, y+h+38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,120,255), 1)

        cv2.imshow("Face System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ---------------- MAIN ----------------
camera = open_camera()

if camera is None:
    print("No camera found")
    exit()

if "--register" in sys.argv:
    name = input("Enter name: ")
    register_user(camera, name)

else:
    run_detection(camera)

camera.release()
cv2.destroyAllWindows()