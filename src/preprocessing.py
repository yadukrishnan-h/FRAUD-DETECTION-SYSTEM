import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
import joblib
from typing import List, Tuple, Optional, Union

class DataPreprocessor:
    def __init__(self):
        self.scaler = RobustScaler()
        
    def fit_transform_scaler(self, df: pd.DataFrame, columns: List[str] = ['Amount', 'Time']) -> pd.DataFrame:
        """
        Fit and transform specific columns using RobustScaler.
        """
        scaled_data = self.scaler.fit_transform(df[columns])
        df_scaled = df.copy()
        df_scaled[columns] = scaled_data
        return df_scaled

    def transform_scaler(self, df: pd.DataFrame, columns: List[str] = ['Amount', 'Time']) -> pd.DataFrame:
        """
        Transform specific columns using the fitted RobustScaler.
        """
        scaled_data = self.scaler.transform(df[columns])
        df_scaled = df.copy()
        df_scaled[columns] = scaled_data
        return df_scaled
    
    def save_scaler(self, filepath: str = 'scaler.pkl') -> None:
        joblib.dump(self.scaler, filepath)
        
    def load_scaler(self, filepath: str = 'scaler.pkl') -> None:
        self.scaler = joblib.load(filepath)

def apply_smote(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to balance the dataset.
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled

def create_sequences(data: Union[np.ndarray, pd.DataFrame], 
                     labels: Optional[Union[np.ndarray, pd.Series]] = None, 
                     lookback: int = 5) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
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
    
    if isinstance(data, pd.DataFrame):
        data = data.values
    if labels is not None and isinstance(labels, pd.Series):
        labels = labels.values
        
    for i in range(len(data) - lookback):
        window = data[i:i + lookback]
        X_sequences.append(window)
        if labels is not None:
            y_sequences.append(labels[i + lookback])
    
    if labels is not None:
        return np.array(X_sequences), np.array(y_sequences)
    else:
        return np.array(X_sequences)

def preprocess_transaction(transaction: np.ndarray, scaler: RobustScaler) -> np.ndarray:
    """
    Preprocess a single transaction for inference.
    Args:
        transaction: numpy array of shape (1, 30). 
                     Columns 0-27: V1-V28
                     Column 28: Time
                     Column 29: Amount
        scaler: Fitted RobustScaler object
    """
    if transaction.ndim == 1:
        transaction = transaction.reshape(1, -1)
        
    v_features = transaction[:, :28]
    time = transaction[:, 28:29]
    amount = transaction[:, 29:30]
    
    to_scale = np.concatenate([amount, time], axis=1)
    scaled_features = scaler.transform(to_scale)
    
    amount_scaled = scaled_features[:, 0:1]
    time_scaled = scaled_features[:, 1:2]
    
    processed = np.concatenate([time_scaled, v_features, amount_scaled], axis=1)
    return processed
