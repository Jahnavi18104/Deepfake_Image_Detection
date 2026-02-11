import cv2
import torch
import numpy as np
import torchvision.transforms as transforms

from models.model_mobilenet import DeepfakeMobileNet
from models.model_resnet import DeepfakeResNet
from models.model_efficientnet import DeepfakeEfficientNet

# ================= DEVICE =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ================= LOAD MODELS =================
mobilenet = DeepfakeMobileNet().to(device)
mobilenet.load_state_dict(torch.load("MobileNet.pth", map_location=device))
mobilenet.eval()

resnet = DeepfakeResNet().to(device)
resnet.load_state_dict(torch.load("ResNet.pth", map_location=device))
resnet.eval()

efficientnet = DeepfakeEfficientNet().to(device)
efficientnet.load_state_dict(torch.load("EfficientNet.pth", map_location=device))
efficientnet.eval()

print("✅ All three models loaded successfully")

models = [mobilenet, resnet, efficientnet]

# ================= FACE DETECTOR =================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ================= TRANSFORMS =================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ================= ENSEMBLE PREDICTION =================
def ensemble_predict(face_img):
    img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0).to(device)

    probs = []

    with torch.no_grad():
        for model in models:
            out = model(img_tensor)
            probs.append(torch.sigmoid(out).item())

    avg_prob = float(np.mean(probs))  # final FAKE probability

    if avg_prob < 0.5:
        label = "REAL"
        confidence = 1 - avg_prob
        color = (0, 255, 0)
    else:
        label = "FAKE"
        confidence = avg_prob
        color = (0, 0, 255)

    return label, confidence, avg_prob, probs

# ================= WEBCAM =================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

print("📷 Press SPACE / ENTER to capture | Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Webcam Preview", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 32 or key == 13:  # SPACE / ENTER
        captured = frame.copy()
        gray = cv2.cvtColor(captured, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            cv2.putText(
                captured, "No face detected", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
            )
        else:
            for (x, y, w, h) in faces:
                face = captured[y:y+h, x:x+w]

                label, confidence, avg_prob, probs = ensemble_predict(face)

                cv2.rectangle(captured, (x, y), (x+w, y+h), (0, 255, 255), 2)

                text = f"{label} | {confidence*100:.2f}%"
                cv2.putText(
                    captured, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 255), 2
                )

                # Console logs (very useful for thesis)
                #print("\n🧠 Ensemble Prediction")
                #print(f"MobileNet     : {probs[0]*100:.2f}% FAKE")
                #print(f"ResNet        : {probs[1]*100:.2f}% FAKE")
                #print(f"EfficientNet  : {probs[2]*100:.2f}% FAKE")
                #print(f"➡ Final Avg   : {avg_prob*100:.2f}% FAKE")
                print(f"Label       : {label}")

        cv2.imshow("Captured Ensemble Prediction", captured)
        cv2.waitKey(0)
        cv2.destroyWindow("Captured Ensemble Prediction")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
