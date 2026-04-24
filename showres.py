import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

# --- 1. SETTINGS & PATHS ---
# Using your specific directory path
DATA_DIR = r"C:\Kaustubh\Projects\Diet_plan\food-101\images"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 1  # 1 Epoch for quick results; increase to 3-5 for a final project
MODELS_TO_TEST = ["MobileNetV3Small", "EfficientNetB0", "ResNet50V2"]

# Ensure output directory exists
os.makedirs('exports', exist_ok=True)

# --- 2. DATA PIPELINE ---
print("📂 Initializing Data Pipeline...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False # Crucial for metric alignment
)

class_names = train_ds.class_names

# Optimization for RTX A6000 (Caching to 64GB RAM)
train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# --- 3. TRAINING & EVALUATION LOOP ---
all_metrics = []

for name in MODELS_TO_TEST:
    print(f"\n" + "="*30)
    print(f"🔥 STARTING: {name}")
    print("="*30)
    
    # Build Model Architecture
    base_model = getattr(tf.keras.applications, name)(
        weights='imagenet', 
        include_top=False, 
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )
    base_model.trainable = False # Feature Extraction mode for speed
    
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(len(class_names), activation='softmax')
    ])
    
    model.compile(
        optimizer='adam', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    # ⚡ Training
    print(f"🚀 Training {name} on GPU...")
    model.fit(train_ds, epochs=EPOCHS)
    
    # 🔮 Prediction (Bypassing .save() to avoid EagerTensor error)
    print(f"🔮 Analyzing validation set with {name}...")
    y_true = np.concatenate([y for x, y in val_ds], axis=0)
    y_probs = model.predict(val_ds)
    y_pred = np.argmax(y_probs, axis=1)
    
    # 📏 Calculate Scientific Metrics
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    acc = np.mean(y_true == y_pred)
    
    all_metrics.append({
        "Model": name, 
        "Accuracy": acc, 
        "Precision": precision, 
        "Recall": recall, 
        "F1-Score": f1
    })
    
    # 📊 Confusion Matrix (Professional White-Masked Version)
    print(f"🎨 Plotting Heatmap for {name}...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(18, 15))
    sns.heatmap(
        cm, 
        annot=False, 
        cmap="Blues", 
        mask=(cm == 0), # 0 errors show as white for readability
        xticklabels=False, 
        yticklabels=False
    )
    plt.title(f"Confusion Matrix: {name}\n(Colored dots = Misclassifications)", fontsize=16)
    plt.savefig(f"exports/{name}_confusion_matrix.png", dpi=300)
    plt.close()
    
    # 🧹 RAM Cleanup
    print(f"✅ Finished {name}. Clearing VRAM...")
    del model
    tf.keras.backend.clear_session()

# --- 4. FINAL EXPORT ---
df_metrics = pd.DataFrame(all_metrics)
df_metrics.to_csv("exports/model_performance_report.csv", index=False)

print("\n" + "!"*50)
print("FINAL PERFORMANCE SUMMARY")
print("!"*50)
print(df_metrics.to_string(index=False))
print("\n✨ All assets (CSV and Heatmaps) are ready in the 'exports/' folder.")