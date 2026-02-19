import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import joblib

class DataPreprocessor:
    def __init__(self):
        self.scaler = RobustScaler()
        
    def fit_transform_scaler(self, df, columns=['Amount', 'Time']):
        """
        Fit and transform specific columns using RobustScaler.
        """
        # Fit on selected columns together
        scaled_data = self.scaler.fit_transform(df[columns])
        df_scaled = df.copy()
        df_scaled[columns] = scaled_data
        return df_scaled

    def transform_scaler(self, df, columns=['Amount', 'Time']):
        """
        Transform specific columns using the fitted RobustScaler.
        """
        # Transform selected columns together
        scaled_data = self.scaler.transform(df[columns])
        df_scaled = df.copy()
        df_scaled[columns] = scaled_data
        return df_scaled
    
    def save_scaler(self, filepath='scaler.pkl'):
        joblib.dump(self.scaler, filepath)
        
    def load_scaler(self, filepath='scaler.pkl'):
        self.scaler = joblib.load(filepath)

def apply_smote(X, y, random_state=42):
    """
    Apply SMOTE to balance the dataset.
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled

def create_sequences(data, labels=None, lookback=5):
    """
    Create sequences for LSTM training.
    
    Args:
        data: Feature matrix (n_samples, n_features)
        labels: Target vector (n_samples,) or None
        lookback: Number of previous timesteps to use as input
    
    Returns:
        X_sequences: (n_sequences, lookback, n_features)
        y_sequences: (n_sequences,) if labels provided
    """
    X_sequences = []
    y_sequences = []
    
    # Ensure data is numpy array
    if isinstance(data, pd.DataFrame):
        data = data.values
    if labels is not None and isinstance(labels, pd.Series):
        labels = labels.values
        
    for i in range(len(data) - lookback):
        # Create a window of 'lookback' transactions
        window = data[i:i + lookback]
        X_sequences.append(window)
        if labels is not None:
            # Label is the target of the final transaction in the window
            y_sequences.append(labels[i + lookback])
    
    if labels is not None:
        return np.array(X_sequences), np.array(y_sequences)
    else:
        return np.array(X_sequences)

def preprocess_transaction(transaction, scaler):
    """
    Preprocess a single transaction for inference.
    Args:
        transaction: numpy array of shape (1, 30). 
                     Columns 0-27: V1-V28
                     Column 28: Time
                     Column 29: Amount
        scaler: Fitted RobustScaler object
    """
    # Extract features
    v_features = transaction[:, :28]
    time = transaction[:, 28:29]
    amount = transaction[:, 29:30]
    
    # Create array for scaling [Amount, Time] matching the training fitting order
    # Note: In fit_transform_scaler default is ['Amount', 'Time']
    # So we stack [Amount, Time]
    to_scale = np.concatenate([amount, time], axis=1)
    
    # Scale
    scaled_features = scaler.transform(to_scale)
    
    # Extract back
    amount_scaled = scaled_features[:, 0:1]
    time_scaled = scaled_features[:, 1:2]
    
    # Recombine: Time_scaled, V1..V28, Amount_scaled to match training order [Time, V1..V28, Amount]
    processed = np.concatenate([time_scaled, v_features, amount_scaled], axis=1)
    
    return processed
