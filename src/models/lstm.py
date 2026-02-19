from tensorflow.keras.layers import LSTM, Dropout, Dense
from tensorflow.keras.models import Sequential
import tensorflow.keras as keras

def build_lstm_model(lookback=5, n_features=30):
    """
    Build LSTM model for sequential fraud detection
    
    Args:
        lookback: Number of timesteps in sequence
        n_features: Number of features per timestep
    
    Returns:
        model: Compiled Keras LSTM model
    """
    model = Sequential([
        LSTM(
            64,
            activation='relu',
            input_shape=(lookback, n_features),
            return_sequences=True
        ),
        Dropout(0.2),
        LSTM(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['AUC', 'Precision', 'Recall']
    )
    
    return model
