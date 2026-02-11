import os

folders = [
    "dataset/train/real",
    "dataset/train/fake",
    "dataset/test/real",
    "dataset/test/fake"
]

for f in folders:
    path = os.path.abspath(f)
    count = len(os.listdir(path)) if os.path.exists(path) else 0
    print(f"{f} : {count} images")
