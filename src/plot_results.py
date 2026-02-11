import json
import matplotlib.pyplot as plt

files = [
    "results_MobileNet.json",
    "results_ResNet.json",
    "results_EfficientNet.json"
]

results = []
for file in files:
    with open(file, "r") as f:
        results.append(json.load(f))

models = [r["model"] for r in results]
accuracy = [r["accuracy"] for r in results]
f1 = [r["f1"] for r in results]

plt.figure(figsize=(7, 5))
plt.plot(models, accuracy, marker='o', label="Accuracy")
plt.plot(models, f1, marker='s', label="F1-score")
plt.xlabel("Models")
plt.ylabel("Score")
plt.title("Deepfake Detection Model Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
