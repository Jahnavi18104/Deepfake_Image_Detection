
import os
from face_extraction import extract_faces

# =====================================================
# BASE PROJECT DIRECTORY (WINDOWS SAFE)
# =====================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ================= CELEB-DF (TRAIN) =================
CELEB_ROOT = os.path.join(PROJECT_ROOT, "Celeb-DF")

CELEB_REAL_FOLDERS = [
    "Celeb-real",
    "YouTube-real"
]

CELEB_FAKE_FOLDERS = [
    "Celeb-synthesis"
]

TRAIN_REAL = os.path.join(PROJECT_ROOT, "dataset", "train", "real")
TRAIN_FAKE = os.path.join(PROJECT_ROOT, "dataset", "train", "fake")

# ================= FACEFORENSICS++ (TEST) =================
FF_ROOT = os.path.join(
    PROJECT_ROOT, "FaceForensics", "FaceForensics++_C23"
    
)

FF_REAL_FOLDERS = [
    "original"
]

FF_FAKE_FOLDERS = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
    "DeepFakeDetection"
]

TEST_REAL = os.path.join(PROJECT_ROOT, "dataset", "test", "real")
TEST_FAKE = os.path.join(PROJECT_ROOT, "dataset", "test", "fake")

# =====================================================
# CELEB-DF → TRAIN
# =====================================================
print("Processing Celeb-DF REAL videos...")
for folder in CELEB_REAL_FOLDERS:
    folder_path = os.path.join(CELEB_ROOT, folder)

    if not os.path.exists(folder_path):
        print(f"⚠ Folder not found, skipping: {folder_path}")
        continue

    for video in os.listdir(folder_path):
        video_path = os.path.join(folder_path, video)
        if video_path.lower().endswith(".mp4"):
            extract_faces(video_path, TRAIN_REAL)

print("Processing Celeb-DF FAKE videos...")
for folder in CELEB_FAKE_FOLDERS:
    folder_path = os.path.join(CELEB_ROOT, folder)

    if not os.path.exists(folder_path):
        print(f"⚠ Folder not found, skipping: {folder_path}")
        continue

    for video in os.listdir(folder_path):
        video_path = os.path.join(folder_path, video)
        if video_path.lower().endswith(".mp4"):
            extract_faces(video_path, TRAIN_FAKE)

# =====================================================
# FACEFORENSICS++ → TEST
# =====================================================

print("Processing FaceForensics++ REAL videos...")
for folder in FF_REAL_FOLDERS:
    folder_path = os.path.join(FF_ROOT, folder)

    if not os.path.exists(folder_path):
        print(f"⚠ Folder not found, skipping: {folder_path}")
        continue

    for video in os.listdir(folder_path):
        video_path = os.path.join(folder_path, video)
        if video_path.lower().endswith(".mp4"):
            extract_faces(video_path, TEST_REAL)

print("Processing FaceForensics++ FAKE videos...")
for folder in FF_FAKE_FOLDERS:
    folder_path = os.path.join(FF_ROOT, folder)

    if not os.path.exists(folder_path):
        print(f"⚠ Folder not found, skipping: {folder_path}")
        continue

    for video in os.listdir(folder_path):
        video_path = os.path.join(folder_path, video)
        if video_path.lower().endswith(".mp4"):
            extract_faces(video_path, TEST_FAKE)

print("✅ Dataset extraction COMPLETED!")
