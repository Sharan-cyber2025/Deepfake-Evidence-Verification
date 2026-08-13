import cv2
import mediapipe as mp
import os

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "face_landmarker.task"
)

# --------------------------------------------------
# Create MediaPipe Face Landmarker
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# --------------------------------------------------
# Input image
# --------------------------------------------------

image_path = input("Image path: ").strip()

image = cv2.imread(image_path)

if image is None:
    print("❌ Could not load image.")
    exit()

rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# MediaPipe Image
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_image
)

# --------------------------------------------------
# Detect face landmarks
# --------------------------------------------------

with FaceLandmarker.create_from_options(options) as landmarker:

    result = landmarker.detect(mp_image)

# --------------------------------------------------
# Check result
# --------------------------------------------------

if not result.face_landmarks:
    print("❌ No face detected.")
    exit()

print("✅ Face detected!")
print(f"Number of landmarks: {len(result.face_landmarks[0])}")

# --------------------------------------------------
# Draw landmarks
# --------------------------------------------------

output = image.copy()

h, w = output.shape[:2]

for landmark in result.face_landmarks[0]:

    x = int(landmark.x * w)
    y = int(landmark.y * h)

    if 0 <= x < w and 0 <= y < h:
        cv2.circle(
            output,
            (x, y),
            1,
            (0, 255, 0),
            -1
        )

# --------------------------------------------------
# Save result
# --------------------------------------------------

output_path = os.path.join(
    PROJECT_ROOT,
    "face_landmarks_result.jpg"
)

cv2.imwrite(output_path, output)

print(f"✅ Saved: {output_path}")