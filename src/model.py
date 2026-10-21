"""
Hybrid 1D-CNN + BiLSTM Model Architecture for Electrocardiogram Classification.
Combines spatial morphological feature extraction (1D-CNN) with temporal
sequential modeling (Bidirectional LSTM).
"""

import tensorflow as tf
from tensorflow.keras import layers, models

def build_hybrid_model(input_shape=(187, 1), num_classes: int = 5) -> tf.keras.Model:
    """
    Constructs the hybrid 1D-CNN + BiLSTM architecture.
    
    Architecture Breakdown:
    1. Conv1D Block 1: 32 filters, kernel_size 5 (40 ms receptive field), captures local wave gradients.
    2. Conv1D Block 2: 64 filters, kernel_size 5, captures higher-order morphology (QRS width, ST elevation).
    3. Bidirectional LSTM: 64 hidden units per direction (total 128), encodes bidirectional rhythm context.
    4. Dropout (0.3) + Dense(64, ReLU) + Dense(5, Softmax).
    """
    inputs = layers.Input(shape=input_shape, name="ecg_input")

    # --- Feature Extraction Stage 1 ---
    x = layers.Conv1D(filters=32, kernel_size=5, padding="same", activation="relu", name="conv1d_1")(inputs)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_1")(x)

    # --- Feature Extraction Stage 2 (Primary target for 1D Grad-CAM) ---
    x = layers.Conv1D(filters=64, kernel_size=5, padding="same", activation="relu", name="conv1d_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_2")(x)

    # --- Bidirectional Temporal Modeling ---
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False),
        name="bilstm_temporal"
    )(x)

    # --- Regularized Classification Head ---
    x = layers.Dropout(0.3, name="dropout_reg")(x)
    x = layers.Dense(64, activation="relu", name="dense_features")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="arrhythmia_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Hybrid_1DCNN_BiLSTM_Arrhythmia")
    return model
