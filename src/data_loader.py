"""
Data Ingestion, Preprocessing, and Exploratory Data Analysis (EDA) Module
for the MIT-BIH Arrhythmia Dataset (AAMI EC57 standard).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

# Clinical nomenclature conforming to the ANSI/AAMI EC57 standard
CLASS_NAMES = [
    "Non-Ectopic (N / Normal)",
    "Supraventricular Ectopic (S)",
    "Ventricular Ectopic (V / PVC)",
    "Fusion Beat (F)",
    "Unknown / Unclassifiable (Q)"
]
CLASS_SHORT_NAMES = ["N (Normal)", "S (SVEB)", "V (VEB/PVC)", "F (Fusion)", "Q (Unknown)"]
NUM_CLASSES = len(CLASS_NAMES)
SAMPLING_RATE_HZ = 125
SEQUENCE_LENGTH = 187


def generate_synthetic_ecg(num_samples: int = 1000):
    """
    Generates physiologically grounded synthetic ECG waveforms across all 5 classes
    for instant end-to-end pipeline verification when raw CSVs are not present.
    """
    t = np.linspace(0, 1.5, SEQUENCE_LENGTH)
    signals = []
    labels = []

    for idx in range(num_samples):
        cls = idx % NUM_CLASSES
        # Normal beat has sharp QRS and standard T-wave
        # Class 2 (PVC) has widened, bizarre QRS and inverted T-wave
        # Class 1 (SVEB) has normal QRS with shifted premature timing
        # Class 3 (Fusion) has blended intermediate QRS width
        # Class 4 (Unknown/Paced) has high-frequency pacing spike
        qrs_center = 0.4 if cls != 1 else 0.32
        qrs_width = 0.025 if cls == 2 else (0.015 if cls == 3 else 0.006)
        qrs = np.exp(-((t - qrs_center) ** 2) / qrs_width)
        
        t_center = 0.72
        t_polarity = -1.0 if cls == 2 else 1.0
        t_wave = 0.28 * np.exp(-((t - t_center) ** 2) / 0.025) * t_polarity
        
        p_wave = 0.15 * np.exp(-((t - (qrs_center - 0.16)) ** 2) / 0.005) if cls != 2 else 0.0
        pacing_spike = 0.4 * np.exp(-((t - (qrs_center - 0.03)) ** 2) / 0.0005) if cls == 4 else 0.0

        noise = np.random.normal(0, 0.015, SEQUENCE_LENGTH)
        waveform = (p_wave + pacing_spike + qrs + t_wave + noise).astype(np.float32)
        # Normalize to [0, 1]
        waveform = (waveform - waveform.min()) / (waveform.max() - waveform.min() + 1e-8)

        signals.append(waveform)
        labels.append(cls)

    return np.array(signals), np.array(labels, dtype=np.int32)


def load_dataset(train_path: str = "mitbih_train.csv", test_path: str = "mitbih_test.csv"):
    """
    Loads raw MIT-BIH CSV files, parses continuous waveform amplitudes and integer labels,
    reshapes X for 1D convolution (N, 187, 1), and computes balanced class weights.
    Falls back to physiological synthetic simulation if files are not detected.
    """
    if not os.path.exists(train_path):
        alt_train = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), train_path)
        if os.path.exists(alt_train):
            train_path = alt_train

    if not os.path.exists(test_path):
        alt_test = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), test_path)
        if os.path.exists(alt_test):
            test_path = alt_test

    if os.path.exists(train_path) and os.path.exists(test_path):
        print(f"[*] Loading training dataset from: {train_path}")
        train_df = pd.read_csv(train_path, header=None)
        print(f"[*] Loading testing dataset from:  {test_path}")
        test_df = pd.read_csv(test_path, header=None)

        X_train_raw = train_df.iloc[:, :-1].values.astype(np.float32)
        y_train = train_df.iloc[:, -1].values.astype(np.int32)

        X_test_raw = test_df.iloc[:, :-1].values.astype(np.float32)
        y_test = test_df.iloc[:, -1].values.astype(np.int32)
    else:
        print(f"[!] CSV files ('{train_path}', '{test_path}') not detected.")
        print("[!] Generating synthetic electrophysiological waveforms for pipeline execution...")
        X_train_raw, y_train = generate_synthetic_ecg(num_samples=2500)
        X_test_raw, y_test = generate_synthetic_ecg(num_samples=500)

    # Reshape features to (N, 187, 1) for 1D Conv and LSTM tensor layers
    X_train = np.expand_dims(X_train_raw, axis=-1)
    X_test = np.expand_dims(X_test_raw, axis=-1)

    print(f"    Train Features Shape: {X_train.shape} | Train Labels Shape: {y_train.shape}")
    print(f"    Test Features Shape:  {X_test.shape}  | Test Labels Shape:  {y_test.shape}")

    # Compute balanced class weights to resolve severe class imbalance
    unique_classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=unique_classes, y=y_train)
    class_weight_dict = {int(cls): float(w) for cls, w in zip(unique_classes, weights)}

    print("[*] Balanced Class Weights:")
    for cls, weight in class_weight_dict.items():
        print(f"    Class {cls} ({CLASS_SHORT_NAMES[cls]}): {weight:.4f}")

    return X_train, y_train, X_test, y_test, class_weight_dict


def display_eda_summary(y_train: np.ndarray, y_test: np.ndarray):
    """Prints frequency counts and percentage distribution across all 5 classes."""
    train_counts = pd.Series(y_train).value_counts().sort_index()
    test_counts = pd.Series(y_test).value_counts().sort_index()

    dist_df = pd.DataFrame({
        "Class ID": range(NUM_CLASSES),
        "Clinical Name": CLASS_NAMES,
        "Train Count": [train_counts.get(i, 0) for i in range(NUM_CLASSES)],
        "Train Pct (%)": [train_counts.get(i, 0) / len(y_train) * 100 for i in range(NUM_CLASSES)],
        "Test Count": [test_counts.get(i, 0) for i in range(NUM_CLASSES)],
        "Test Pct (%)": [test_counts.get(i, 0) / len(y_test) * 100 for i in range(NUM_CLASSES)],
    })
    print("\n" + "="*85)
    print("                      MIT-BIH CLASS DISTRIBUTION SUMMARY")
    print("="*85)
    print(dist_df.to_string(index=False))
    print("="*85 + "\n")
    return dist_df


def plot_sample_beats(X: np.ndarray, y: np.ndarray, save_path: str = "eda_sample_heartbeats.png"):
    """
    Plots a 5-panel figure showing one sample heartbeat from each class with clinical axes.
    """
    time_axis = np.arange(SEQUENCE_LENGTH) / SAMPLING_RATE_HZ
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    palette = ['#1f77b4', '#ff7f0e', '#d62728', '#9467bd', '#2ca02c']

    for i in range(NUM_CLASSES):
        indices = np.where(y == i)[0]
        idx = indices[0] if len(indices) > 0 else 0
        signal = X[idx, :, 0]

        axes[i].plot(time_axis, signal, color=palette[i], lw=2.0, label=CLASS_NAMES[i])
        axes[i].set_title(f"Class {i}: {CLASS_NAMES[i]} (Sample #{idx})", fontsize=11, fontweight='bold', loc='left')
        axes[i].set_ylabel("Norm Amp", fontsize=9)
        axes[i].grid(True, linestyle='--', alpha=0.6)
        axes[i].legend(loc='upper right')

    axes[-1].set_xlabel("Time (seconds) [Sampling Rate = 125 Hz]", fontsize=11, fontweight='bold')
    plt.suptitle("Representative ECG Morphologies per Arrhythmia Class (AAMI EC57)", fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"[*] Saved EDA heartbeat morphology figure to '{save_path}'")
    plt.close()
