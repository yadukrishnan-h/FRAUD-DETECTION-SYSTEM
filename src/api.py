import os
import sys
import uvicorn
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocessing import preprocess_transaction

# -------------------------------------------------------------------------
# Data Models
# -------------------------------------------------------------------------
class TransactionInput(BaseModel):
    Time: float
    Amount: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

class PredictionOutput(BaseModel):
    fraud_score: float
    is_fraud: bool
    risk_level: str
    model_details: dict

# -------------------------------------------------------------------------
# App Initialization & Model Loading
# -------------------------------------------------------------------------
app = FastAPI(
    title="Fraud Detection API",
    description="Real-time hybrid ensemble fraud detection API",
    version="1.0.0"
)

MODELS = {}

@app.on_event("startup")
async def load_models():
    """Load models on startup"""
    global MODELS
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    try:
        MODELS['xgboost'] = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
        MODELS['lstm'] = tf.keras.models.load_model(os.path.join(models_dir, 'lstm_model.keras'))
        MODELS['autoencoder'] = tf.keras.models.load_model(os.path.join(models_dir, 'autoencoder.keras'))
        MODELS['isolation_forest'] = joblib.load(os.path.join(models_dir, 'isolation_forest.pkl'))
        MODELS['ocsvm'] = joblib.load(os.path.join(models_dir, 'ocsvm.pkl'))
        MODELS['scaler'] = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        MODELS['ae_threshold'] = np.load(os.path.join(models_dir, 'ae_threshold.npy'))
        print("✅ All models loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        # In production, you might want to stop startup here
        pass

# -------------------------------------------------------------------------
# Core Logic (Shared with App)
# -------------------------------------------------------------------------
def predict_fraud_ensemble(transaction, models):
    # 1. XGBoost
    try:
        xgb_proba = float(models['xgboost'].predict_proba(transaction)[0][1])
    except:
        xgb_proba = 0.0
        
    # 2. LSTM
    try:
        seq = np.tile(transaction, (5, 1)).reshape(1, 5, 30)
        lstm_proba = float(models['lstm'].predict(seq, verbose=0)[0][0])
    except:
        lstm_proba = 0.0

    # 3. Autoencoder
    try:
        ae_pred = models['autoencoder'].predict(transaction, verbose=0)
        ae_error = np.mean(np.power(transaction - ae_pred, 2))
        threshold = float(models.get('ae_threshold', 0.1))
        ae_proba = 1 / (1 + np.exp(-(ae_error - threshold) / (threshold/5.0)))
    except:
        ae_proba = 0.0

    # 4. Isolation Forest
    try:
        iso_score = models['isolation_forest'].score_samples(transaction)[0]
        iso_proba = 1 / (1 + np.exp(-iso_score))
    except:
        iso_proba = 0.0

    # 5. One-Class SVM
    try:
        ocsvm_score = models['ocsvm'].decision_function(transaction)[0]
        ocsvm_proba = 1 / (1 + np.exp(-ocsvm_score))
    except:
        ocsvm_proba = 0.0
    
    # Ensemble
    fraud_score = (
        0.40 * xgb_proba +
        0.25 * lstm_proba +
        0.20 * ae_proba +
        0.10 * iso_proba +
        0.05 * ocsvm_proba
    )
    
    return float(fraud_score), {
        'xgboost': xgb_proba,
        'lstm': lstm_proba,
        'autoencoder': float(ae_proba),
        'isolation_forest': float(iso_proba),
        'ocsvm': float(ocsvm_proba)
    }

# -------------------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------------------
@app.get("/")
def home():
    return {"message": "Fraud Detection API Operational", "status": "online"}

@app.post("/predict", response_model=PredictionOutput)
def predict(tx: TransactionInput):
    if not MODELS:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Prepare input [Time, V1..V28, Amount]
    # Note: Preprocessing expects [V1..V28, Time, Amount] inputs? 
    # NO, looking at verify_system and app.py, manual entry builds `v_feat + [time, amount]`
    # And preprocessing expects `np.concatenate([time_scaled, v_features, amount_scaled])` output
    # Wait, let's double check inputs to preprocess_transaction.
    # In app.py: `features = np.array(v_feat + [time, amount]).reshape(1, 30)`
    # In preprocessing.py:
    # def preprocess_transaction(transaction, scaler):
    #    v_features = transaction[:, 0:28]
    #    time = transaction[:, 28:29]
    #    amount = transaction[:, 29:30]
    
    # So yes, Input order must be V1..V28, Time, Amount
    
    vs = [getattr(tx, f'V{i}') for i in range(1, 29)]
    input_array = np.array(vs + [tx.Time, tx.Amount]).reshape(1, 30)
    
    try:
        processed = preprocess_transaction(input_array, MODELS['scaler'])
        score, details = predict_fraud_ensemble(processed, MODELS)
        
        risk = "Low"
        if score > 0.75: risk = "High"
        elif score > 0.50: risk = "Medium"
        
        return {
            "fraud_score": score,
            "is_fraud": score > 0.50,
            "risk_level": risk,
            "model_details": details
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# -------------------------------------------------------------------------
# Run
# -------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
