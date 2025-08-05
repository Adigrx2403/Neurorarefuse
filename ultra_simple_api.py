# 🌐 Ultra-Simple API for Moyamoya Disease Detection

import os
import torch
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse
import uvicorn
import io

from config import Config
from model import MoyamoyaClassifier

app = FastAPI(
    title="Moyamoya Disease Detection API",
    description="Ultra-simple AI-powered MRI analysis",
    version="1.0.0"
)

model = None
device = None
transform = None

def load_model():
    global model, device, transform
    
    config = Config()
    device = torch.device(config.DEVICE)
    
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    model_path = 'outputs/models/ultra_simple_model.pth'
    if not os.path.exists(model_path):
        # Try the other model
        model_path = 'outputs/models/best_simple_model.pth'
        if not os.path.exists(model_path):
            raise FileNotFoundError("No trained model found. Please train first.")
    
    model = MoyamoyaClassifier(
        backbone_name='efficientnet_b0',
        demo_input_dim=5,
        num_classes=2
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded from {model_path}")
    return checkpoint.get('metrics', {})

@app.on_event("startup")
async def startup_event():
    try:
        metrics = load_model()
        print("🚀 Ultra-Simple Moyamoya API started!")
        if metrics:
            print(f"📊 Model metrics: {metrics}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
    <head><title>Moyamoya Disease Detection</title></head>
    <body>
        <h1>🧠 Moyamoya Disease Detection API</h1>
        <p>Upload an MRI scan and patient data for AI-powered diagnosis.</p>
        <h3>Quick Test:</h3>
        <form action="/predict" method="post" enctype="multipart/form-data">
            <p>MRI Image: <input type="file" name="image" accept="image/*" required></p>
            <p>Age: <input type="number" name="age" value="45" min="0" max="100" required></p>
            <p>Gender: <select name="gender" required>
                <option value="0">Male</option>
                <option value="1">Female</option>
            </select></p>
            <p>Hypertension: <select name="hypertension" required>
                <option value="0">No</option>
                <option value="1">Yes</option>
            </select></p>
            <p>Stroke History: <select name="stroke_history" required>
                <option value="0">No</option>
                <option value="1">Yes</option>
            </select></p>
            <p>Family History: <select name="family_history" required>
                <option value="0">No</option>
                <option value="1">Yes</option>
            </select></p>
            <p><input type="submit" value="Get Diagnosis"></p>
        </form>
        <p><a href="/docs">📖 API Documentation</a></p>
    </body>
    </html>
    """

@app.get("/health")
async def health():
    return {
        "status": "healthy" if model is not None else "error",
        "model_loaded": model is not None,
        "device": str(device) if device else "unknown"
    }

@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    age: float = Form(...),
    gender: int = Form(...),
    hypertension: int = Form(...),
    stroke_history: int = Form(...),
    family_history: int = Form(...)
):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Process image
        image_bytes = await image.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_array = np.array(pil_image)
        
        transformed = transform(image=image_array)
        image_tensor = transformed['image'].unsqueeze(0).to(device)
        
        # Process demographics
        age_norm = age / 100.0
        demographics = torch.FloatTensor([[age_norm, gender, hypertension, stroke_history, family_history]]).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor, demographics)
            probabilities = torch.softmax(outputs['logits'], dim=1)
            predicted_class = torch.argmax(outputs['logits'], dim=1).item()
            confidence = torch.max(probabilities, dim=1)[0].item()
        
        diagnosis = "Moyamoya Disease" if predicted_class == 1 else "Normal"
        
        return {
            "diagnosis": diagnosis,
            "confidence": f"{confidence:.1%}",
            "probabilities": {
                "normal": f"{probabilities[0][0]:.3f}",
                "moyamoya": f"{probabilities[0][1]:.3f}"
            },
            "patient_info": {
                "age": age,
                "gender": "Female" if gender == 1 else "Male"
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    print("🚀 Starting Ultra-Simple Moyamoya API...")
    print("🏠 Home: http://localhost:8000")
    print("📖 Docs: http://localhost:8000/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
