"""
AI-Based Garbage Detection and Classification System
CNN Training Pipeline
B.Tech AI Club Project
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import cv2
import json

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
DATASET_DIR   = "dataset"
MODEL_PATH    = "models/garbage_cnn_model.h5"
ASSETS_DIR    = "assets"
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS        = 30
LEARNING_RATE = 0.001
CLASSES       = ["glass", "metal", "organic", "paper", "plastic"]
NUM_CLASSES   = len(CLASSES)

os.makedirs("models", exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
def load_dataset(dataset_dir):
    images, labels = [], []
    for class_idx, class_name in enumerate(CLASSES):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.exists(class_path):
            print(f"[WARNING] Class folder not found: {class_path}")
            continue
        files = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg",".jpeg",".png",".webp"))]
        print(f"  Loading [{class_name}] → {len(files)} images")
        for fname in files:
            img_path = os.path.join(class_path, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE)
            images.append(img)
            labels.append(class_idx)
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)

# ─────────────────────────────────────────────────────────────
# BUILD CNN MODEL
# ─────────────────────────────────────────────────────────────
def build_cnn_model(input_shape=(224, 224, 3), num_classes=5):
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3,3), padding="same", activation="relu", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.30),

        # Block 4
        layers.Conv2D(256, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.30),

        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name="GarbageCNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ─────────────────────────────────────────────────────────────
# PLOT HELPERS
# ─────────────────────────────────────────────────────────────
def plot_accuracy_loss(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Model Training Performance", fontsize=16, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", color="#4CAF50", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", color="#2196F3", linewidth=2, linestyle="--")
    axes[0].set_title("Model Accuracy", fontsize=13)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Train Loss", color="#F44336", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss", color="#FF9800", linewidth=2, linestyle="--")
    axes[1].set_title("Model Loss", fontsize=13)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "accuracy_graph.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {path}")

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES,
                linewidths=0.5)
    plt.title("Confusion Matrix", fontsize=15, fontweight="bold")
    plt.ylabel("Actual Class"); plt.xlabel("Predicted Class")
    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {path}")

# ─────────────────────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("   Garbage Detection & Classification – Training Pipeline")
    print("=" * 60)

    # 1. Load data
    print("\n[1/6] Loading dataset …")
    X, y = load_dataset(DATASET_DIR)
    if len(X) == 0:
        print("\n[ERROR] No images found in dataset/. Please populate the dataset folders.")
        print("  Run:  python download_dataset.py   (or add images manually)")
        return

    print(f"  Total images: {len(X)} | Classes: {CLASSES}")

    # 2. Normalize & encode
    print("\n[2/6] Preprocessing …")
    X = X / 255.0
    y_cat = to_categorical(y, NUM_CLASSES)

    # 3. Split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y_cat, test_size=0.2, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 4. Augmentation
    print("\n[3/6] Setting up data augmentation …")
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest"
    )
    datagen.fit(X_train)

    # 5. Build model
    print("\n[4/6] Building CNN model …")
    model = build_cnn_model()
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    # 6. Train
    print("\n[5/6] Training …")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # 7. Evaluate
    print("\n[6/6] Evaluating …")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  Test Accuracy : {acc*100:.2f}%")
    print(f"  Test Loss     : {loss:.4f}")

    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    precision = precision_score(y_true, y_pred, average="weighted")
    recall    = recall_score(y_true, y_pred, average="weighted")
    f1        = f1_score(y_true, y_pred, average="weighted")

    print(f"\n  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    # Save metrics
    metrics = {
        "test_accuracy": float(acc),
        "test_loss": float(loss),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classes": CLASSES
    }
    with open(os.path.join(ASSETS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Plots
    plot_accuracy_loss(history)
    plot_confusion_matrix(y_true, y_pred)

    print(f"\n✅ Model saved  → {MODEL_PATH}")
    print(f"✅ Assets saved → {ASSETS_DIR}/")
    print("=" * 60)

if __name__ == "__main__":
    main()
