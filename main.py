import os
import urllib.request

def download_model(url: str, filename: str):
    """Download model if not already present"""
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"✅ {filename} downloaded!")
    else:
        print(f"✅ {filename} already exists.")

# ── Download both models at startup ──────────────
# You'll fill these URLs in Step 3 of Render setup
CNN_MODEL_URL       = os.getenv("CNN_MODEL_URL", "")
MOBILENET_MODEL_URL = os.getenv("MOBILENET_MODEL_URL", "")

if CNN_MODEL_URL:
    download_model(CNN_MODEL_URL, "face_mask_model.pth")

if MOBILENET_MODEL_URL:
    download_model(MOBILENET_MODEL_URL, "pre_trained_model.pth")

# ── Then load models ──────────────────────────────
print("Loading models...")
cnn_model, mobilenet_model, device = load_all_models()
print("✅ Both models ready!")

# main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from predict import detect_and_annotate   # add this to existing import
from PIL import Image
import io

from model   import load_all_models
from predict import predict_image, predict_base64

app = FastAPI(
    title="Face Mask Detection API — Dual Model",
    description="Custom CNN + MobileNetV2 with webcam support",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000",
                   "https://your-app.vercel.app",    # ← add your vercel URL here
                    "https://*.vercel.app"
                ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Load BOTH models once at startup
print("Loading models...")
cnn_model, mobilenet_model, device = load_all_models()
print("✅ Both models ready!")


# ─────────────────────────────────────────
# Health check
# ─────────────────────────────────────────
@app.get("/")
def home():
    return {
        "message": "Dual Model Face Mask API 🎭",
        "models" : ["Custom CNN", "MobileNetV2"]
    }


# ─────────────────────────────────────────
# For webcam frames (base64 body)
# ─────────────────────────────────────────
class FrameRequest(BaseModel):
    frame: str  # base64 encoded image string


# ─────────────────────────────────────────
# ROUTE 1: CNN — File Upload
# POST /predict/cnn
# ─────────────────────────────────────────
@app.post("/predict/cnn")
async def predict_cnn(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="JPG/PNG only")
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    result = predict_image(cnn_model, device, image)
    return {"success": True, "model": "Custom CNN", **result}


# ─────────────────────────────────────────
# ROUTE 2: CNN — Webcam Frame
# POST /predict/cnn/frame
# ─────────────────────────────────────────
@app.post("/predict/cnn/frame")
async def predict_cnn_frame(body: FrameRequest):
    try:
        result = predict_base64(cnn_model, device, body.frame)
        return {"success": True, "model": "Custom CNN", **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ─────────────────────────────────────────
# ROUTE 3: MobileNetV2 — File Upload
# POST /predict/mobilenet
# ─────────────────────────────────────────
@app.post("/predict/mobilenet")
async def predict_mobilenet(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="JPG/PNG only")
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    result = predict_image(mobilenet_model, device, image)
    return {"success": True, "model": "MobileNetV2", **result}


# ─────────────────────────────────────────
# ROUTE 4: MobileNetV2 — Webcam Frame
# POST /predict/mobilenet/frame
# ─────────────────────────────────────────
@app.post("/predict/mobilenet/frame")
async def predict_mobilenet_frame(body: FrameRequest):
    try:
        result = predict_base64(mobilenet_model, device, body.frame)
        return {"success": True, "model": "MobileNetV2", **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    # ─────────────────────────────────────────
# ROUTE 5: CNN — Detect + Annotate Frame
# POST /detect/cnn/frame
# ─────────────────────────────────────────
@app.post("/detect/cnn/frame")
async def detect_cnn(body: FrameRequest):
    try:
        result = detect_and_annotate(cnn_model, device, body.frame)
        return {"success": True, "model": "Custom CNN", **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ─────────────────────────────────────────
# ROUTE 6: MobileNetV2 — Detect + Annotate Frame
# POST /detect/mobilenet/frame
# ─────────────────────────────────────────
@app.post("/detect/mobilenet/frame")
async def detect_mobilenet(body: FrameRequest):
    try:
        result = detect_and_annotate(mobilenet_model, device, body.frame)
        return {"success": True, "model": "MobileNetV2", **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))