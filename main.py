import tensorflow as tf

# Get list of GPUs
gpus = tf.config.list_physical_devices('GPU')

if gpus:
    try:
        # Usually, GPU:0 is the integrated one and GPU:1 is the dedicated one.
        # This forces the script to only 'see' the powerful one.
        tf.config.set_visible_devices(gpus[1], 'GPU') 
        print("✅ Using dedicated GPU for training.")
    except RuntimeError as e:
        print(e)