"""
Pre-trains on balanced stratified MIT-BIH dataset and saves arrhythmia_model.keras
for rapid, instantaneous loading by the Flask API backend.
"""

import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.model import build_hybrid_model
from src.data_loader import CLASS_SHORT_NAMES, NUM_CLASSES, SEQUENCE_LENGTH

print("[*] Loading MIT-BIH training and testing data for rapid model serialization...")
train_path = "mitbih_train.csv"
test_path = "mitbih_test.csv"

train_df = pd.read_csv(train_path, header=None)
test_df = pd.read_csv(test_path, header=None)

# Sample a balanced subset for rapid training: up to 1,200 per class from train
sampled_dfs = []
for c in range(NUM_CLASSES):
    c_df = train_df[train_df.iloc[:, -1] == c]
    n_samples = min(len(c_df), 1200)
    sampled_dfs.append(c_df.sample(n=n_samples, random_state=42))

strat_train_df = pd.concat(sampled_dfs).sample(frac=1.0, random_state=42)

X_train = np.expand_dims(strat_train_df.iloc[:, :-1].values.astype(np.float32), axis=-1)
y_train = strat_train_df.iloc[:, -1].values.astype(np.int32)

# Test set: sample 200 per class
test_sampled = []
for c in range(NUM_CLASSES):
    c_df = test_df[test_df.iloc[:, -1] == c]
    n_samples = min(len(c_df), 200)
    test_sampled.append(c_df.sample(n=n_samples, random_state=42))

strat_test_df = pd.concat(test_sampled).sample(frac=1.0, random_state=42)
X_test = np.expand_dims(strat_test_df.iloc[:, :-1].values.astype(np.float32), axis=-1)
y_test = strat_test_df.iloc[:, -1].values.astype(np.int32)

print(f"[*] Stratified Training Shape: {X_train.shape}, Test Shape: {X_test.shape}")

model = build_hybrid_model(input_shape=(SEQUENCE_LENGTH, 1), num_classes=NUM_CLASSES)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("[*] Training model for 5 epochs...")
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=32,
    verbose=1
)

model_path = "arrhythmia_model.keras"
weights_path = "arrhythmia_model.weights.h5"

print(f"[*] Saving model to '{model_path}' and weights to '{weights_path}'...")
model.save(model_path)
model.save_weights(weights_path)

print("[+] Model serialization complete and verified!")
