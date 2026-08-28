from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from keras.models import load_model
from PIL import Image
import numpy as np
import io


# =========================
# Project Path
# =========================

BASE_DIR = Path(__file__).resolve().parent


# =========================
# FastAPI App
# =========================

app = FastAPI(
    title="MNIST Digit Classifier",
    description="Handwritten digit classification using a trained MNIST model",
    version="1.0"
)


# =========================
# Templates
# =========================

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


# =========================
# Static Files
# =========================

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)


# =========================
# Load Model
# =========================

MODEL_PATH = BASE_DIR / "mnist_model.keras"

model = load_model(MODEL_PATH)


# =========================
# Home Page
# =========================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


# =========================
# Prediction
# =========================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    image_bytes = await file.read()

    # Open image
    image = Image.open(
        io.BytesIO(image_bytes)
    )

    # Convert to grayscale
    image = image.convert("L")

    # Resize to MNIST size
    image = image.resize((28, 28))

    # Convert to NumPy array
    image_array = np.array(image)

    # Normalize
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Prediction
    prediction = model.predict(
        image_array,
        verbose=0
    )

    # Get digit
    predicted_digit = int(
        np.argmax(prediction)
    )

    # Confidence
    confidence = float(
        np.max(prediction)
    ) * 100

    return {
        "prediction": predicted_digit,
        "confidence": round(confidence, 2)
    }