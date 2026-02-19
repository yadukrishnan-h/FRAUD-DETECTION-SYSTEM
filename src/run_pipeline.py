import sys
import os
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
import time

# Add src to path
sys.path.append(os.path.abspath(os.path.dirname(__file__) + '/..'))

from src.preprocessing import DataPreprocessor, apply_smote, create_sequences
from src.models.xgboost_model import train_xgboost
from src.models.lstm import build_lstm_model
from src.models.autoencoder import build_autoencoder
from src.models.anomaly_detectors import train_isolation_forest, train_ocsvm
from src.evaluation import evaluate_model

def run_pipeline():
    print("="*60)
    print("STARTING FRAUD DETECTION PIPELINE")
    print("="*60)

    # 1. Load Data
    print("\n[Step 1] Loading Data...")
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'creditcard.csv')
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {df.shape}")

    # 2. Preprocessing
    print("\n[Step 2] Preprocessing...")
    preprocessor = DataPreprocessor()
    df_scaled = preprocessor.fit_transform_scaler(df, columns=['Amount', 'Time'])
    
    # Save Scaler
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    preprocessor.save_scaler(os.path.join(models_dir, 'scaler.pkl'))
    print("Scaler saved.")

    # Split
    X = df_scaled.drop('Class', axis=1)
    y = df_scaled['Class']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # SMOTE
    print("Applying SMOTE to training data (this may take a while)...")
    X_train_smote, y_train_smote = apply_smote(X_train, y_train)
    print(f"SMOTE complete. New training shape: {X_train_smote.shape}")

    # Sequences for LSTM
    print("Creating sequences for LSTM...")
    # Sort for temporal consistency
    X_train_smote_with_y = X_train_smote.copy()
    X_train_smote_with_y['Class'] = y_train_smote
    X_train_sorted = X_train_smote_with_y.sort_values('Time').reset_index(drop=True)
    y_train_sorted = X_train_sorted['Class']
    X_train_sorted = X_train_sorted.drop('Class', axis=1)

    X_train_seq, y_train_seq = create_sequences(X_train_sorted, y_train_sorted, lookback=5)
    
    # Test sequences
    X_test_with_y = X_test.copy()
    X_test_with_y['Class'] = y_test
    X_test_sorted = X_test_with_y.sort_values('Time').reset_index(drop=True)
    y_test_sorted = X_test_sorted['Class']
    X_test_sorted = X_test_sorted.drop('Class', axis=1)
    
    X_test_seq, y_test_seq = create_sequences(X_test_sorted, y_test_sorted, lookback=5)
    print(f"Sequences created. Train: {X_train_seq.shape}, Test: {X_test_seq.shape}")

    # 3. Model Training
    print("\n[Step 3] Training Models...")

    # XGBoost
    print("--- Training XGBoost ---")
    xgb_model = train_xgboost(X_train_smote, y_train_smote)
    joblib.dump(xgb_model, os.path.join(models_dir, 'xgboost_model.pkl'))
    
    # LSTM
    print("--- Training LSTM ---")
    lstm_model = build_lstm_model(lookback=5, n_features=30)
    lstm_model.fit(
        X_train_seq, y_train_seq,
        epochs=3, # Low epochs for pipeline speed
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )
    lstm_model.save(os.path.join(models_dir, 'lstm_model.h5'))

    # Autoencoder
    print("--- Training Autoencoder ---")
    X_train_legit = X_train_smote[y_train_smote == 0]
    ae_model = build_autoencoder(input_dim=30)
    ae_model.fit(
        X_train_legit, X_train_legit,
        epochs=3,
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )
    ae_model.save(os.path.join(models_dir, 'autoencoder.h5'))
    
    # Calculate AE Threshold
    reconstructions = ae_model.predict(X_train_legit, verbose=0)
    mse = np.mean(np.power(X_train_legit - reconstructions, 2), axis=1)
    threshold = np.percentile(mse, 95)
    np.save(os.path.join(models_dir, 'ae_threshold.npy'), threshold)
    print(f"AE Threshold: {threshold}")

    # Isolation Forest
    print("--- Training Isolation Forest ---")
    iso_forest = train_isolation_forest(X_train_smote)
    joblib.dump(iso_forest, os.path.join(models_dir, 'isolation_forest.pkl'))

    # One-Class SVM
    print("--- Training One-Class SVM (Subsampled) ---")
    # Subsample to keep it fast
    X_train_legit_subset = X_train_legit.sample(n=5000, random_state=42) # 5000 samples for speed
    ocsvm = train_ocsvm(X_train_legit_subset)
    joblib.dump(ocsvm, os.path.join(models_dir, 'ocsvm.pkl'))

    # 4. Evaluation
    print("\n[Step 4] Evaluation on Test Set...")
    
    # XGB
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    evaluate_model(y_test, xgb_proba, "XGBoost")
    
    # LSTM
    lstm_proba = lstm_model.predict(X_test_seq, verbose=0)[:, 0]
    evaluate_model(y_test_seq, lstm_proba, "LSTM") # Note targets are for sequences

    # Autoencoder
    print("\nEvaluating Autoencoder...")
    reconstructions_test = ae_model.predict(X_test, verbose=0)
    mse_test = np.mean(np.power(X_test - reconstructions_test, 2), axis=1)
    ae_proba = 1 / (1 + np.exp(-(mse_test - threshold) / (threshold/5)))
    evaluate_model(y_test, ae_proba, "Autoencoder")

    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*60)

if __name__ == "__main__":
    run_pipeline()
