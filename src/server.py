import os
import sys
import io
import base64
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# Add the src directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import BrainTumorModel, GradCAM

app = FastAPI(
    title="Brain Tumor Detection & Classification API",
    description="Production-grade AI server for brain tumor detection and localization using ResNet18 and Grad-CAM.",
    version="1.0.0"
)

# Mount static and artifacts folders for frontend resources
os.makedirs("static", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/artifacts", StaticFiles(directory="artifacts"), name="artifacts")

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Global variables for model and gradcam
model = None
gradcam = None

# Input transformations (matching validation/test settings in train.py)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.on_event("startup")
def load_model():
    global model, gradcam
    model_path = "best_model.pth"
    if not os.path.exists(model_path):
        print(f"Warning: model weights '{model_path}' not found at startup. Please run training first.")
        # Create an untrained model instance just so the API can start
        model = BrainTumorModel(num_classes=1, pretrained=False)
    else:
        model = BrainTumorModel(num_classes=1, pretrained=False)
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model weights loaded successfully.")
        
    model.to(device)
    model.eval()
    
    # Initialize GradCAM
    gradcam = GradCAM(model, model.get_target_layer())


@app.get("/")
def read_index():
    """
    Serves the main HTML dashboard.
    """
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h2>Frontend static files not found yet. Please wait.</h2>")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict endpoint for brain tumor detection & localization.
    Accepts an MRI image and returns predictions, confidence, and a Grad-CAM heatmap.
    """
    global model, gradcam
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on this server.")
        
    # Read file bytes
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
        
    # Keep track of original image size for overlaying
    original_width, original_height = image.size
    
    # Preprocess for model input
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Run prediction and Grad-CAM
    # Since Grad-CAM requires backpropagation, we must run the model with grad enabled
    # but we will manually detach operations where appropriate.
    try:
        # Generate Grad-CAM Heatmap
        heatmap_arr = gradcam.generate_heatmap(input_tensor, class_idx=None)
        
        # Run standard forward pass for prediction
        model.eval()
        with torch.no_grad():
            logits = model(input_tensor)
            probability = torch.sigmoid(logits).item()
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
        
    # Set threshold
    tumor_detected = probability >= 0.5
    confidence = probability if tumor_detected else (1.0 - probability)
    
    # Clinical classification mapping (future-scalable architecture)
    # The current dataset is binary (yes/no), so we label detected tumors as "Undifferentiated Brain Tumor"
    # and provide recommendations. In a multi-class setup, this maps to predicted class indexes.
    if tumor_detected:
        # Scale of risk based on confidence:
        if confidence > 0.85:
            risk_level = "High Probability"
        elif confidence > 0.70:
            risk_level = "Moderate Probability"
        else:
            risk_level = "Low Probability"
            
        tumor_type = f"Undifferentiated Brain Tumor ({risk_level} - Histopathologic confirmation recommended)"
    else:
        tumor_type = "None"
        
    # Generate Overlay Image
    # Convert PIL Image to OpenCV BGR representation
    img_np = np.array(image)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    # Generate heatmap and blend
    overlay_bgr, heatmap_bgr = gradcam.apply_heatmap(heatmap_arr, img_bgr, alpha=0.45)
    
    # Encode images to Base64 to return directly in JSON (saves file handling overhead)
    _, buffer_overlay = cv2.imencode('.jpg', overlay_bgr)
    overlay_base64 = base64.b64encode(buffer_overlay).decode('utf-8')
    
    _, buffer_orig = cv2.imencode('.jpg', img_bgr)
    orig_base64 = base64.b64encode(buffer_orig).decode('utf-8')
    
    return {
        "tumor": bool(tumor_detected),
        "confidence": float(confidence),
        "tumor_type": tumor_type,
        "original_image": f"data:image/jpeg;base64,{orig_base64}",
        "gradcam_image": f"data:image/jpeg;base64,{overlay_base64}",
        "clinical_notes": (
            "CRITICAL DISCLAIMER: This prediction is generated by a computer vision model and is "
            "intended solely for research and screening support. It does not constitute a formal medical "
            "diagnosis. Final diagnosis must be performed by a qualified radiologist or medical professional."
        )
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
