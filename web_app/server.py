import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from io import BytesIO
from PIL import Image

app = FastAPI(title="Plant Disease Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the static files (HTML, CSS, JS) at the root
current_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(current_dir, "static")

# Load model and labels upon startup
model_path = os.path.join(current_dir, "..", "ml_model", "final_model.keras")
labels_path = os.path.join(current_dir, "..", "ml_model", "labels.txt")

try:
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")
    
    with open(labels_path, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
except Exception as e:
    print(f"Error loading model or labels: {e}")
    model = None
    labels = []

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded correctly.")
        
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

    try:
        # Read the image file
        contents = await file.read()
        pil_image = Image.open(BytesIO(contents))
        
        # Convert to RGB (in case of RGBA/PNG)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
            
        # Resize to 224x224
        pil_image = pil_image.resize((224, 224))
        
        # Convert to numpy array and preprocess
        img_array = image.img_to_array(pil_image)
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
        img_array /= 255.0 # Normalize 0-1
        
        # Predict
        predictions = model.predict(img_array)[0]
        
        # Process results
        top_indices = np.argsort(predictions)[-3:][::-1]
        
        results = []
        for i in top_indices:
            results.append({
                "class": labels[i].replace("_", " ").title(), # Make human readable
                "confidence": float(predictions[i])
            })
            
        # Add a severity heuristic based on string matching
        severity = "Unknown"
        top_class = labels[top_indices[0]].lower()
        if "healthy" in top_class:
            severity = "Healthy"
        elif "early" in top_class:
            severity = "Stage 1: Early Progression"
        elif "late" in top_class or "spot" in top_class or "blight" in top_class or "bacterial" in top_class:
            severity = "Stage 2+: Advanced/Severe Disease"
            
        return {
            "prediction": results[0]["class"],
            "confidence": results[0]["confidence"] * 100,
            "severity": severity,
            "top_3": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

# Mount the frontend UI
os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    print("\n\n=== STARTING SERVER ===")
    print("Dashboard available at: http://localhost:8000")
    print("=======================\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
