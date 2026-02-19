import os
import sys
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.api import app
from src.preprocessing import preprocess_transaction

client = TestClient(app)

def test_api_status():
    print("\n[TEST] Checking API Status...")
    response = client.get("/")
    assert response.status_code == 200
    print("✅ API Home Endpoint works")

def test_prediction_logic():
    print("\n[TEST] Checking Prediction Endpoint...")
    # Mock Valid Input
    payload = {
        "Time": 4000.0,
        "Amount": 150.0,
        **{f"V{i}": 0.5 for i in range(1, 29)}
    }
    
    # We need to ensure models are loaded in the API 'startup' event
    # TestClient runs startup events automatically in context
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        
        if response.status_code != 200:
            print(f"❌ API Error: {response.text}")
        
        assert response.status_code == 200
        data = response.json()
        print(f"✅ Prediction Successful: Score {data['fraud_score']:.4f}, Risk: {data['risk_level']}")
        assert "fraud_score" in data
        assert "is_fraud" in data

def test_model_files_exist():
    print("\n[TEST] Verifying Model Artifacts...")
    models_dir = os.path.join(os.path.dirname(__file__), '../models')
    required = [
        'xgboost_model.pkl', 'lstm_model.h5', 'autoencoder.h5', 
        'isolation_forest.pkl', 'ocsvm.pkl', 'scaler.pkl', 'ae_threshold.npy'
    ]
    for f in required:
        path = os.path.join(models_dir, f)
        assert os.path.exists(path), f"Missing {f}"
    print("✅ All Model Artifacts Presnet")

if __name__ == "__main__":
    try:
        test_model_files_exist()
        test_api_status()
        test_prediction_logic()
        print("\n🎉 ALL SYSTEMS GO! INTEGRITY CHECK PASSED.")
    except Exception as e:
        print(f"\n❌ SYSTEM CHECK FAILED: {e}")
        sys.exit(1)
