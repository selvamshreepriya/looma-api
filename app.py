
import io
import threading
import numpy as np

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ai_edge_litert.interpreter import Interpreter


# LOOMA configuration
CATEGORIES = ["Cotton", "Linen", "Polyester", "Silk", "Wool"]
MAX_FILE_SIZE = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

ALLOWED_ORIGINS = [
    "https://looma-qoza.onrender.com",
    "http://localhost:5173",
    "http://localhost:3000",
]


# Load the AI model
interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

model_lock = threading.Lock()


# FastAPI application
app = FastAPI(title="LOOMA AI Fabric Advisor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "LOOMA AI Fabric Advisor API is running!"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "categories": CATEGORIES
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG or WEBP image."
        )

    try:
        image_bytes = await file.read(MAX_FILE_SIZE + 1)

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="The uploaded image is empty."
            )

        if len(image_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size must be 10 MB or less."
            )

        try:
            image = Image.open(io.BytesIO(image_bytes))

            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image format."
                )

            image = image.convert("RGB")

        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid image."
            )

        input_shape = input_details[0]["shape"]
        height = int(input_shape[1])
        width = int(input_shape[2])

        image = image.resize((width, height))

        arr = np.array(image, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)

        input_dtype = input_details[0]["dtype"]

        if input_dtype == np.uint8 or input_dtype == np.int8:
            scale, zero_point = input_details[0]["quantization"]
            if scale:
                arr = np.round(arr / scale + zero_point)

            arr = np.clip(
                arr,
                np.iinfo(input_dtype).min,
                np.iinfo(input_dtype).max
            ).astype(input_dtype)
        else:
            arr = arr.astype(input_dtype)

        with model_lock:
            interpreter.set_tensor(
                input_details[0]["index"],
                arr
            )

            interpreter.invoke()

            predictions = interpreter.get_tensor(
                output_details[0]["index"]
            )[0].astype(np.float32)

        if predictions.size != len(CATEGORIES):
            raise HTTPException(
                status_code=500,
                detail="AI model output does not match the fabric categories."
            )

        if not np.all(np.isfinite(predictions)):
            raise HTTPException(
                status_code=500,
                detail="AI model returned invalid prediction values."
            )

        output_dtype = output_details[0]["dtype"]

        if output_dtype in (np.uint8, np.int8):
            scale, zero_point = output_details[0]["quantization"]
            if scale:
                predictions = (
                    predictions - zero_point
                ) * scale

        # Convert logits to probabilities if necessary
        if (
            np.any(predictions < 0)
            or not np.isclose(np.sum(predictions), 1.0, atol=0.01)
        ):
            exp_values = np.exp(
                predictions - np.max(predictions)
            )
            predictions = exp_values / np.sum(exp_values)

        idx = int(np.argmax(predictions))

        return {
            "fabric_type": CATEGORIES[idx],
            "confidence": round(
                float(predictions[idx]) * 100, 2
            ),
            "all_predictions": {
                category: round(float(score) * 100, 2)
                for category, score in zip(
                    CATEGORIES, predictions
                )
            },
            "message": "Prediction completed successfully"
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to analyse this image. Please try again."
        )

    finally:
        await file.close()
