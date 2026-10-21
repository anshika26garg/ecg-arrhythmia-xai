"""
Model Training and Comprehensive Clinical Evaluation Module.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import optimizers, callbacks
from sklearn.metrics import classification_report, confusion_matrix
from src.data_loader import CLASS_SHORT_NAMES

def train_arrhythmia_model(model: tf.keras.Model,
                           X_train: np.ndarray, y_train: np.ndarray,
                           X_test: np.ndarray, y_test: np.ndarray,
                           class_weights: dict,
                           epochs: int = 5,
                           batch_size: int = 32):
    """
    Compiles and trains the hybrid model.
    Default configuration: Quick-start (epochs=5, batch_size=32).
    """
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print(f"\n[*] Training Model (Epochs: {epochs}, Batch Size: {batch_size})...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1
    )
    return history


def evaluate_and_plot(model: tf.keras.Model,
                      X_test: np.ndarray, y_test: np.ndarray,
                      history, save_prefix: str = "eval"):
    """
    Computes performance metrics and generates:
    1. Training & Validation Loss/Accuracy Curves.
    2. Normalized Confusion Matrix Heatmap.
    3. Classification Report with Sensitivity/Recall per class.
    """
    # 1. Training Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, len(history.history['loss']) + 1)

    axes[0].plot(epochs_range, history.history['loss'], 'b-o', label='Training Loss', lw=1.8)
    axes[0].plot(epochs_range, history.history['val_loss'], 'r--s', label='Validation Loss', lw=1.8)
    axes[0].set_title('Sparse Categorical Cross-Entropy Loss', fontweight='bold')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].legend()

    axes[1].plot(epochs_range, history.history['accuracy'], 'b-o', label='Training Accuracy', lw=1.8)
    axes[1].plot(epochs_range, history.history['val_accuracy'], 'r--s', label='Validation Accuracy', lw=1.8)
    axes[1].set_title('Arrhythmia Classification Accuracy', fontweight='bold')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    curves_path = f"{save_prefix}_learning_curves.png"
    plt.savefig(curves_path, dpi=300)
    print(f"[*] Saved Learning Curves to '{curves_path}'")
    plt.close()

    # 2. Prediction & Evaluation
    print("\n[*] Evaluating Performance on Test Dataset...")
    y_pred_probs = model.predict(X_test, batch_size=256, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=-1)

    print("\n" + "="*85)
    print("                            CLASSIFICATION REPORT")
    print("="*85)
    print(classification_report(y_test, y_pred, target_names=CLASS_SHORT_NAMES, digits=4, zero_division=0))
    print("="*85)

    # 3. Normalized Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        xticklabels=CLASS_SHORT_NAMES,
        yticklabels=CLASS_SHORT_NAMES,
        cbar_kws={'label': 'Normalized Sensitivity / Recall'}
    )
    plt.title("Normalized Arrhythmia Confusion Matrix", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Predicted Class", fontsize=11, fontweight='bold')
    plt.ylabel("Ground Truth Class", fontsize=11, fontweight='bold')
    plt.tight_layout()
    cm_path = f"{save_prefix}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    print(f"[*] Saved Confusion Matrix Heatmap to '{cm_path}'")
    plt.close()

    return y_pred, y_pred_probs
