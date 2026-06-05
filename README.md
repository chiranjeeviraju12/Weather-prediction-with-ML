# Weather-prediction-with-ML
This project predicts weather conditions ("Rainy," "Cloudy," "Clear") using machine learning. It trains a Random Forest model on weather features, validates accuracy, saves the model, and provides a FastAPI backend for real-time predictions from user or frontend requests.

## Run (backend + frontend)
1. Create and activate a Python virtual environment (optional but recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Start the backend (serves both API and `index.html`):

```powershell
uvicorn backend:app --host 127.0.0.1 --port 8000 --reload
```

4. Open the app in your browser:

```
http://127.0.0.1:8000/
```

Notes:
- The legacy Streamlit app (`app.py`) has been removed; the project now uses `index.html` + FastAPI (`backend.py`).
- Model file: `weather_rf_model.pkl` must be present in the project root.
