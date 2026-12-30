
import io
import threading
import numpy as np

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ai_edge_litert.interpreter import Interpreter


# -------------------------------
# LOOMA CONFIGURATION
# -------------------------------

CATEGORIES = ["Cotton", "Linen", "Polyester", "Silk", "Wool"]

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

ALLOWED_ORIGINS = [
    "https://looma-qoza.onrender.com",
    "http://localhost:5173",
    "http://localhost:3000",
]


# -------------------------------
# LOAD AI MODEL
# -------------------------------

interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

model_lock = threading.Lock()


# -------------------------------
# FASTAPI APPLICATION
# -------------------------------

app = FastAPI(title="LOOMA AI Fabric Advisor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# -------------------------------
# HOME ROUTE
# -------------------------------

@app.get("/")
def home():
    return {
        "message": "LOOMA AI Fabric Advisor API is running!"
    }


# -------------------------------
# HEALTH CHECK
# -------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "categories": CATEGORIES
    }


# -------------------------------
# IMAGE PREDICTION
# -------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        # Read uploaded image
        image_bytes = await file.read(MAX_FILE_SIZE + 1)

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Please upload an image."
            )

        if len(image_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size must not exceed 10 MB."
            )

        # Validate and open image
        try:
            image = Image.open(io.BytesIO(image_bytes))

            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Please upload a JPG, PNG or WEBP image."
                )

            image = image.convert("RGB")

        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="Invalid or corrupted image. Please try another image."
            )

        # Get model input dimensions
        input_shape = input_details[0]["shape"]

        height = int(input_shape[1])
        width = int(input_shape[2])

        # Resize image
        image = image.resize((width, height))

        # Prepare image for model
        arr = np.expand_dims(
            np.array(image, dtype=input_details[0]["dtype"]),
            axis=0
        )

        # Run model safely
        with model_lock:

            interpreter.set_tensor(
                input_details[0]["index"],
                arr
            )

            interpreter.invoke()

            predictions = interpreter.get_tensor(
                output_details[0]["index"]
            )[0]

        predictions = np.asarray(predictions, dtype=np.float64)

        # Validate model output
        if len(predictions) != len(CATEGORIES):
            raise HTTPException(
                status_code=500,
                detail="Model output does not match fabric categories."
            )

        if not np.all(np.isfinite(predictions)):
            raise HTTPException(
                status_code=500,
                detail="Model returned invalid prediction values."
            )

        # Convert logits to probabilities if necessary
        if (
            np.any(predictions < 0)
            or not np.isclose(np.sum(predictions), 1.0, atol=0.01)
        ):
            exp_values = np.exp(predictions - np.max(predictions))
            predictions = exp_values / np.sum(exp_values)

        # Find predicted fabric
        idx = int(np.argmax(predictions))

        confidence = round(
            float(predictions[idx]) * 100, 2
        )

        all_predictions = {
            category: round(float(score) * 100, 2)
            for category, score in zip(CATEGORIES, predictions)
        }

        return {
            "fabric_type": CATEGORIES[idx],
            "confidence": confidence,
            "all_predictions": all_predictions,
            "message": "Prediction completed successfully"
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again later."
        )

    finally:
        await file.close()
