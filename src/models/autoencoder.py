import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

def build_autoencoder(input_dim=30):
    """
    Build an Autoencoder for anomaly detection
    
    Args:
        input_dim: Number of input features
    
    Returns:
        model: Compiled Keras autoencoder
    """
    
    # Encoder
    encoder_input = layers.Input(shape=(input_dim,))
    encoded = layers.Dense(14, activation='relu')(encoder_input)
    encoded = layers.Dense(7, activation='relu')(encoded)
    
    # Decoder
    decoded = layers.Dense(14, activation='relu')(encoded)
    decoded = layers.Dense(input_dim, activation='linear')(decoded)
    
    # Autoencoder model
    autoencoder = keras.Model(encoder_input, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    
    return autoencoder
