# backend.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import pickle
import numpy as np

app = FastAPI()

# Allow frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
with open("weather_rf_model.pkl", "rb") as f:
    model, features, le = pickle.load(f)

@app.post("/predict")
def predict_weather(data: dict):
    user_inputs = [data.get(feat, 0) for feat in features]
    input_array = np.array(user_inputs).reshape(1, -1)
    prediction = model.predict(input_array)
    predicted_label = le.inverse_transform(prediction)[0]
    return {"prediction": predicted_label}


@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse("index.html")
