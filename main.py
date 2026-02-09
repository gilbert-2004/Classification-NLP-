from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import tensorflow as tf
from PIL import Image
import numpy as np
import pickle
import io
import os

# ============================================================
# CONFIGURATION
# ============================================================

app = FastAPI(
    title="Flipkart Classification API",
    description="API de classification de produits e-commerce",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# CHARGEMENT DES MODÈLES
# ============================================================

print("🔄 Chargement des modèles...")

# Modèle image
MODEL_IMAGE_PATH = "Models/flipkart_best_classification_model.h5"
model_image = None
if os.path.exists(MODEL_IMAGE_PATH):
    try:
        model_image = tf.keras.models.load_model(MODEL_IMAGE_PATH)
        print(f"Modèle image chargé")
    except Exception as e:
        print(f"Erreur : {e}")

# Modèle texte
MODEL_TEXT_PATH = "Models/best_svm_model.pkl"
VECTORIZER_PATH = "Models/vectorizer.pkl"
model_text = None
vectorizer = None

if os.path.exists(MODEL_TEXT_PATH):
    with open(MODEL_TEXT_PATH, 'rb') as f:
        model_text = pickle.load(f)
    print(f"Modèle texte chargé")

if os.path.exists(VECTORIZER_PATH):
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    print(f" Vectorizer chargé")

# Catégories
CATEGORY_MAPPING_PATH = "Models/category_mapping.pkl"
if os.path.exists(CATEGORY_MAPPING_PATH):
    with open(CATEGORY_MAPPING_PATH, 'rb') as f:
        category_mapping = pickle.load(f)
    CATEGORIES = list(category_mapping.values())
else:
    CATEGORIES = [
        "Baby Care",
        "Beauty & Personal Care",
        "Computers",
        "Home Decor",
        "Home Furnishing",
        "Kitchen & Dining",
        "Watches"
    ]

print(f"{len(CATEGORIES)} catégories")

# ============================================================
# FONCTIONS
# ============================================================

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def preprocess_text(text: str) -> np.ndarray:
    if vectorizer is None:
        raise ValueError("Vectorizer non chargé")
    return vectorizer.transform([text])

# ============================================================
# ROUTES
# ============================================================

@app.get("/")
async def home():
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"message": "API Flipkart Classification"}

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "models": {
            "image": "loaded" if model_image else "not_loaded",
            "text": "loaded" if model_text else "not_loaded"
        }
    }

@app.get("/categories")
async def categories():
    return {"categories": CATEGORIES}

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    try:
        if model_image is None:
            raise HTTPException(503, "Modèle non disponible")
        
        if not file.content_type.startswith("image/"):
            raise HTTPException(400, "Fichier doit être une image")
        
        contents = await file.read()
        img_array = preprocess_image(contents)
        predictions = model_image.predict(img_array, verbose=0)[0]
        
        results = {cat: float(pred) for cat, pred in zip(CATEGORIES, predictions)}
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        
        top_category = list(sorted_results.keys())[0]
        top_confidence = sorted_results[top_category]
        
        return {
            "success": True,
            "category": top_category,
            "confidence": top_confidence,
            "all_probabilities": sorted_results
        }
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/predict/text")
async def predict_text(data: dict):
    try:
        if model_text is None:
            raise HTTPException(503, "Modèle non disponible")
        
        text = data.get("text", "")
        if not text:
            raise HTTPException(400, "Champ 'text' requis")
        
        text_vec = preprocess_text(text)
        pred_idx = model_text.predict(text_vec)[0]
        proba = model_text.predict_proba(text_vec)[0]
        
        results = {cat: float(p) for cat, p in zip(CATEGORIES, proba)}
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        
        return {
            "success": True,
            "category": CATEGORIES[pred_idx],
            "confidence": float(proba[pred_idx]),
            "all_probabilities": sorted_results
        }
    except Exception as e:
        raise HTTPException(500, str(e))

# Servir images
if os.path.exists("Images"):
    app.mount("/images", StaticFiles(directory="Images"), name="images")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)