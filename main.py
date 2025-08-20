from feet_utils import feature_extraction
import joblib
import numpy as np
from typing import Any
from fastapi import FastAPI, Query
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import requests

MODEL_WEIGHT = 'weights/ridgecv_new_20250606.pkl'
SCALER_WEIGHT = 'weights/scaler-new-20250606.pkl'

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],  # Specify allowed methods
    allow_headers=["*"],
    max_age=600,  # Cache preflight requests for 10 minutes
)

class PredictionRequest(BaseModel):
    img_path: str

def predict_ridge(image_path: str) -> float:
    # """
    # Predicts a value using ridge regression based on extracted features from an image.

    # Args:
    #     image_path (str): Path to the input image.

    # Returns:
    #     float: Predicted value.
    # """
    """
   
    Predicts a value using ridge regression based on extracted features from an image.
    Accepts either local file path or URL.
    
    """
    is_url = image_path.startswith("http://") or image_path.startswith("https://")
    temp_file_path = None

    try:
        if is_url:
            # Download image to a temp file
            response = requests.get(image_path, stream=True)
            response.raise_for_status()

            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            with open(temp_file.name, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            temp_file_path = temp_file.name
            image_path = temp_file_path  # Override with local temp path

        h_arch, slope, focus_y, W, H = feature_extraction(image_path)
    except Exception as e:
        raise RuntimeError(f"Feature extraction failed: {e}")

    features = np.array([[h_arch, H, h_arch / H, slope, slope / h_arch, focus_y, focus_y / (H - h_arch), W, H / W]])

    try:
        model = joblib.load(MODEL_WEIGHT)
        scaler = joblib.load(SCALER_WEIGHT)
    except Exception as e:
        raise FileNotFoundError(f"Model or scaler file not found: {e}")

    features_scaled = scaler.transform(features)
    y_pred = model.predict(features_scaled)
    return float(y_pred[0])

@app.post("/predict")
def predict_endpoint(request: PredictionRequest):
    try:
        prediction = predict_ridge(request.img_path)
        return JSONResponse(content={"prediction": prediction})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)

if __name__ == "__main__":
    import sys
    image_path = '671202-01-side-L-1.jpg'
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    try:
        prediction = predict_ridge(image_path)
        print(f"Predicted ridge regression value: {prediction}")
    except Exception as e:
        print(f"Prediction failed: {e}")
