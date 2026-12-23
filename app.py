import io
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ai_edge_litert.interpreter import Interpreter

CATEGORIES = ["Cotton", "Linen", "Polyester", "Silk", "Wool"]

interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

app = FastAPI(title="LOOMA AI Fabric Advisor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "LOOMA AI Fabric Advisor API is running!"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True, "categories": CATEGORIES}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Please upload a JPG, PNG or WEBP image.")
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize((160, 160))
        arr = np.expand_dims(np.array(image, dtype=np.float32), axis=0)

        interpreter.set_tensor(input_details[0]["index"], arr)
        interpreter.invoke()
        predictions = interpreter.get_tensor(output_details[0]["index"])[0]
        idx = int(np.argmax(predictions))

        return {
            "fabric_type": CATEGORIES[idx],
            "confidence": round(float(predictions[idx]) * 100, 2),
            "all_predictions": {
                c: round(float(s) * 100, 2) for c, s in zip(CATEGORIES, predictions)
            },
            "message": "Prediction completed successfully",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
