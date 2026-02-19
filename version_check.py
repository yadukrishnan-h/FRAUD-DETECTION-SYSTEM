import sys
import tensorflow as tf
try:
    import keras
    print(f"Keras: {keras.__version__}")
except:
    print("Keras: Not found directly")

print(f"Python: {sys.version}")
print(f"TensorFlow: {tf.__version__}")
print(f"Keras (tf): {tf.keras.__version__}")
