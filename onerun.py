import tensorflow as tf
import os

# --- GPU CONFIGURATION ---
# Correct way to call the device list
gpus = tf.config.list_physical_devices('GPU')

if gpus:
    try:
        # Currently, memory growth needs to be the same across GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"✅ GPU Detected: {len(gpus)} Physical GPUs, {len(logical_gpus)} Logical GPUs")
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(f"❌ GPU Error: {e}")
else:
    print("ℹ️ No GPU detected. TensorFlow will default to CPU.")

# --- REST OF YOUR CODE ---
# (Keep the DATA_DIR, MODEL_PATHS, and loop as provided in the previous full copy-paste)