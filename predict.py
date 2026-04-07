# predict.py
# Add these imports at top of predict.py
import cv2
import numpy as np
import base64

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

import base64
import io


## Add these imports at top of predict.py
import cv2
import numpy as np
import base64

# Colors per class (BGR for OpenCV)
BOX_COLORS = {
    0: (0,   0,   255),  # Red    — Without Mask
    1: (0,   255, 0  ),  # Green  — With Mask
    2: (0,   165, 255),  # Orange — Worn Incorrectly
}


# Load Haar cascade once (at module level)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def detect_and_annotate(model, device, base64_str: str):
    """
    1. Decode base64 → OpenCV frame
    2. Detect faces with Haar cascade
    3. Predict each face with the model
    4. Draw colored box + label
    5. Return annotated frame as base64 + detections list
    """
    # ── Decode base64 → numpy frame ──────────────
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]

    img_bytes = base64.b64decode(base64_str)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "Could not decode image"}

    # ── Detect faces ─────────────────────────────
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    detections = []
    transform  = get_transforms()  # reuse from above

    for (x, y, w, h) in faces:
        # Add margin (same as your Python script)
        margin = int(w * 0.15)
        y1 = max(0, y - margin)
        y2 = min(frame.shape[0], y + h + margin)
        x1 = max(0, x - margin)
        x2 = min(frame.shape[1], x + w + margin)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        # ── Predict ──────────────────────────────
        face_pil   = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
        img_tensor = transform(face_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs    = model(img_tensor)
            probs      = torch.nn.functional.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)

        pred_idx   = pred.item()
        label      = CLASSES[pred_idx]
        confidence = round(conf.item() * 100, 1)
        color      = BOX_COLORS[pred_idx]

        # ── Draw bounding box ─────────────────────
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Label background rectangle
        cv2.rectangle(frame, (x, y - 40), (x + w, y), color, -1)

        # Label text
        cv2.putText(
            frame,
            f"{label} {confidence}%",
            (x + 5, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        detections.append({
            "label":      label,
            "confidence": confidence,
            "box":        [int(x), int(y), int(w), int(h)],
            "all_probs":  {
                CLASSES[i]: round(probs[0][i].item() * 100, 2)
                for i in range(3)
            }
        })

    # ── Encode annotated frame back to base64 ────
    _, buffer      = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    annotated_b64  = base64.b64encode(buffer).decode('utf-8')

    return {
        "annotated_frame": f"data:image/jpeg;base64,{annotated_b64}",
        "face_count":      len(detections),
        "detections":      detections,
    }

CLASSES = {
    0: "Without Mask",
    1: "With Mask",
    2: "Mask Worn Incorrectly"
}

# Standard transforms (same for both models)
def get_transforms():
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )
    ])

# ✅ Predict from PIL Image (for file upload)
def predict_image(model, device, image: Image.Image):
    transform = get_transforms()
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs  = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probs, 1)

    label = CLASSES[predicted.item()]
    conf  = round(confidence.item() * 100, 2)

    return {
        "label"      : label,
        "confidence" : conf,
        "all_probs"  : {
            CLASSES[i]: round(probs[0][i].item() * 100, 2)
            for i in range(3)
        }
    }

# ✅ Predict from base64 string (for webcam frames)
def predict_base64(model, device, base64_str: str):
    # Strip the data:image/jpeg;base64, prefix if present
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]

    image_bytes = base64.b64decode(base64_str)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return predict_image(model, device, image)