import os
import sys
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.metrics import classification_report

# Add src to path
sys.path.append(os.path.abspath(os.path.dirname(__file__) + '/..'))

from src.preprocessing import preprocess_transaction, create_sequences

def predict_fraud_ensemble_test(transaction, models):
    """
    Replication of the ensemble logic for testing purposes.
    """
    # 1. XGBoost
    try:
        xgb_proba = models['xgboost'].predict_proba(transaction)[0][1]
    except:
        xgb_proba = 0.0
        
    # 2. LSTM
    try:
        # Replicate/Pad
        seq = np.tile(transaction, (5, 1)).reshape(1, 5, 30)
        lstm_proba = models['lstm'].predict(seq, verbose=0)[0][0]
    except:
        lstm_proba = 0.0

    # 3. Autoencoder
    try:
        ae_pred = models['autoencoder'].predict(transaction, verbose=0)
        ae_error = np.mean(np.power(transaction - ae_pred, 2))
        threshold = models.get('ae_threshold', 0.1)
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
    
    # Ensemble Weights
    fraud_score = (
        0.40 * xgb_proba +
        0.25 * lstm_proba +
        0.20 * ae_proba +
        0.10 * iso_proba +
        0.05 * ocsvm_proba
    )
    
    return fraud_score, {
        'XGB': xgb_proba,
        'LSTM': lstm_proba,
        'AE': ae_proba,
        'IF': iso_proba,
        'OCSVM': ocsvm_proba
    }

def verify_system():
    print("="*80)
    print("SYSTEM VERIFICATION & ACCURACY TEST")
    print("="*80)

    # 1. Load Models
    print("[1] Loading Models...")
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    models = {}
    
    try:
        models['xgboost'] = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
        models['lstm'] = tf.keras.models.load_model(os.path.join(models_dir, 'lstm_model.h5'))
        models['autoencoder'] = tf.keras.models.load_model(os.path.join(models_dir, 'autoencoder.h5'))
        models['isolation_forest'] = joblib.load(os.path.join(models_dir, 'isolation_forest.pkl'))
        models['ocsvm'] = joblib.load(os.path.join(models_dir, 'ocsvm.pkl'))
        models['scaler'] = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        models['ae_threshold'] = np.load(os.path.join(models_dir, 'ae_threshold.npy'))
        print("    All models loaded successfully.")
    except Exception as e:
        print(f"    ERROR LOADING MODELS: {e}")
        return

    # 2. Load Real Data
    print("\n[2] Loading Test Data (creditcard.csv)...")
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'creditcard.csv')
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("    Data file not found. Skipping validation on real data.")
        return

    # Select Samples
    # High Value Fraud (likely easy)
    fraud_samples = df[df['Class'] == 1].sample(n=5, random_state=42)
    # Legitimate
    legit_samples = df[df['Class'] == 0].sample(n=5, random_state=42)
    
    print("\n[3] Running Inference Tests")
    print("-" * 100)
    print(f"{'Type':<10} | {'Amount':<10} | {'Ensemble':<10} | {'Result':<10} | {'XGB':<6} {'LSTM':<6} {'AE':<6} {'IF':<6} {'SVM':<6}")
    print("-" * 100)

    correct_predictions = 0
    total_predictions = 0

    # Test Fraud
    for _, row in fraud_samples.iterrows():
        # Preprocess
        # Extract features manually to match app input structure
        vs = [row[f'V{i}'] for i in range(1, 29)]
        features = np.array(vs + [row['Time'], row['Amount']]).reshape(1, 30)
        
        processed = preprocess_transaction(features, models['scaler'])
        score, details = predict_fraud_ensemble_test(processed, models)
        
        # Classification
        is_fraud = score > 0.50
        result = "✅ DETECTED" if is_fraud else "❌ MISSED"
        if is_fraud: correct_predictions += 1
        total_predictions += 1
        
        print(f"{'FRAUD':<10} | ${row['Amount']:<9.2f} | {score:<10.4f} | {result:<10} | {details['XGB']:.2f}   {details['LSTM']:.2f}   {details['AE']:.2f}   {details['IF']:.2f}   {details['OCSVM']:.2f}")

    print("-" * 100)

    # Test Legit
    for _, row in legit_samples.iterrows():
        # Preprocess
        vs = [row[f'V{i}'] for i in range(1, 29)]
        features = np.array(vs + [row['Time'], row['Amount']]).reshape(1, 30)
        
        processed = preprocess_transaction(features, models['scaler'])
        score, details = predict_fraud_ensemble_test(processed, models)
        
        # Classification
        is_legit = score <= 0.50
        result = "✅ CLEARED" if is_legit else "❌ FALSE POS"
        if is_legit: correct_predictions += 1
        total_predictions += 1
        
        print(f"{'LEGIT':<10} | ${row['Amount']:<9.2f} | {score:<10.4f} | {result:<10} | {details['XGB']:.2f}   {details['LSTM']:.2f}   {details['AE']:.2f}   {details['IF']:.2f}   {details['OCSVM']:.2f}")

    print("-" * 100)
    acc = (correct_predictions/total_predictions) * 100
    print(f"\nTEST ACCURACY ON RANDOM SAMPLE: {acc}% ({correct_predictions}/{total_predictions})")
    print("="*80)

if __name__ == "__main__":
    verify_system()
