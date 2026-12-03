"""
Flask REST API Backend for Explainable Arrhythmia Classification
Serves model inference and computes dynamic XAI attribution heatmaps (1D Grad-CAM & Integrated Gradients).
"""

import os
import sys
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf

# Include parent directory for model and xai utilities
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.model import build_hybrid_model
from src.data_loader import CLASS_NAMES, CLASS_SHORT_NAMES, NUM_CLASSES, SEQUENCE_LENGTH, SAMPLING_RATE_HZ
from src.explain import compute_1d_gradcam, compute_integrated_gradients

app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing for React frontend

# Global model holder
model = None

def get_or_load_model():
    global model
    if model is not None:
        return model

    model_keras_path = os.path.join(BASE_DIR, "arrhythmia_model.keras")
    weights_path = os.path.join(BASE_DIR, "arrhythmia_model.weights.h5")

    try:
        if os.path.exists(model_keras_path):
            print(f"[*] Loading serialized model from: {model_keras_path}")
            model = tf.keras.models.load_model(model_keras_path)
        else:
            print(f"[*] Constructing model and loading weights from: {weights_path}")
            model = build_hybrid_model(input_shape=(SEQUENCE_LENGTH, 1), num_classes=NUM_CLASSES)
            model.load_weights(weights_path)
    except Exception as e:
        print(f"[!] Warning on load_model: {e}, falling back to build_hybrid_model + load_weights")
        model = build_hybrid_model(input_shape=(SEQUENCE_LENGTH, 1), num_classes=NUM_CLASSES)
        model.load_weights(weights_path)

    # Warm-up inference
    dummy = np.zeros((1, SEQUENCE_LENGTH, 1), dtype=np.float32)
    _ = model(dummy)
    print("[+] Model loaded and warmed up successfully!")
    return model


# Preload representative clinical samples from test set
PRELOADED_SAMPLES = []

def initialize_sample_library():
    global PRELOADED_SAMPLES
    test_csv = os.path.join(BASE_DIR, "mitbih_test.csv")
    if os.path.exists(test_csv):
        print(f"[*] Preloading representative samples from {test_csv}...")
        df = pd.read_csv(test_csv, header=None)
        samples = []
        for c in range(NUM_CLASSES):
            class_df = df[df.iloc[:, -1] == c]
            if len(class_df) > 0:
                row = class_df.iloc[0]
                sig = row.iloc[:-1].values.tolist()
                samples.append({
                    "id": f"sample-class-{c}",
                    "classId": int(c),
                    "clinicalName": CLASS_NAMES[c],
                    "shortName": CLASS_SHORT_NAMES[c],
                    "signal": [float(v) for v in sig]
                })
        PRELOADED_SAMPLES = samples
    else:
        # Fallback simulation
        print("[!] Generating synthetic preset samples...")
        t = np.linspace(0, 1.5, SEQUENCE_LENGTH)
        samples = []
        for c in range(NUM_CLASSES):
            qrs_w = 0.025 if c == 2 else 0.007
            qrs = np.exp(-((t - 0.4) ** 2) / qrs_w)
            t_wave = 0.25 * np.exp(-((t - 0.72) ** 2) / 0.025) * (-1.0 if c == 2 else 1.0)
            p_wave = 0.15 * np.exp(-((t - 0.24) ** 2) / 0.005) if c != 2 else 0.0
            sig = (p_wave + qrs + t_wave).tolist()
            samples.append({
                "id": f"synthetic-{c}",
                "classId": int(c),
                "clinicalName": CLASS_NAMES[c],
                "shortName": CLASS_SHORT_NAMES[c],
                "signal": [float(v) for v in sig]
            })
        PRELOADED_SAMPLES = samples


def generate_clinical_explanation(pred_class: int, peak_time_ms: float, max_score: float) -> str:
    """Provides automated clinical reasoning aligned with electrophysiological guidelines."""
    if pred_class == 0:
        return (
            "Normal Sinus Rhythm (N). Physiological P-wave, normal narrow QRS duration (<100 ms), "
            "and concordant T-wave. No pathological ectopic excitation detected across the 1.5-second beat window."
        )
    elif pred_class == 1:
        return (
            f"Supraventricular Ectopic Beat (SVEB). Ectopic pacemaker triggered prematurely in the atria. "
            f"The QRS complex remains narrow, but premature activation and subtle morphological distortion "
            f"detected near {peak_time_ms:.1f} ms."
        )
    elif pred_class == 2:
        return (
            f"Ventricular Ectopic Beat (VEB / PVC). Hallmarks: Wide and bizarre QRS complex (>120 ms) "
            f"with discordant repolarization (ST depression/T-wave inversion). Max XAI attribution ({max_score:.2f}) "
            f"peaks at {peak_time_ms:.1f} ms, directly localizing abnormal slow myocyte-to-myocyte ventricular conduction."
        )
    elif pred_class == 3:
        return (
            f"Fusion Beat (F). Hybrid morphology produced when supraventricular and ventricular impulses "
            f"coincide, depolarizing different myocardial regions simultaneously. Elevated attribution at {peak_time_ms:.1f} ms."
        )
    else:
        return (
            f"Unclassifiable / Paced Beat (Q). High-frequency pacing spike or atypical morphology detected "
            f"near {peak_time_ms:.1f} ms, differing markedly from normal sinus depolarization."
        )


initialize_sample_library()

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "online", "message": "CardioXAI Backend is running"})

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "service": "Explainable Arrhythmia Classification API",
        "model_loaded": model is not None,
        "classes": CLASS_NAMES
    })


@app.route("/api/samples", methods=["GET"])
def get_preset_samples():
    return jsonify({
        "status": "success",
        "samples": PRELOADED_SAMPLES,
        "samplingRateHz": SAMPLING_RATE_HZ,
        "sequenceLength": SEQUENCE_LENGTH
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data or "signal" not in data:
            return jsonify({"error": "Missing 'signal' parameter in request body"}), 400

        signal_raw = data["signal"]
        if len(signal_raw) != SEQUENCE_LENGTH:
            return jsonify({
                "error": f"Invalid sequence length. Expected {SEQUENCE_LENGTH} float values, received {len(signal_raw)}"
            }), 400

        signal = np.array(signal_raw, dtype=np.float32).reshape(187, 1)

        # Run model inference
        mdl = get_or_load_model()
        input_tensor = signal[np.newaxis, ...]  # Shape: (1, 187, 1)
        pred_probs = mdl(input_tensor, training=False).numpy()[0]

        pred_class = int(np.argmax(pred_probs))
        confidence = float(pred_probs[pred_class])

        # Compute XAI 1D Grad-CAM
        gradcam_scores = compute_1d_gradcam(
            model=mdl,
            signal=signal,
            target_class=pred_class,
            last_conv_layer_name="conv1d_2"
        ).tolist()

        # Compute Integrated Gradients
        ig_scores = compute_integrated_gradients(
            model=mdl,
            signal=signal,
            target_class=pred_class,
            num_steps=30
        ).tolist()

        # Calculate time axis in milliseconds
        time_ms = [round(float((i / SAMPLING_RATE_HZ) * 1000.0), 2) for i in range(SEQUENCE_LENGTH)]

        # Determine peak attribution landmark
        peak_idx = int(np.argmax(gradcam_scores))
        peak_time = time_ms[peak_idx]
        max_score = float(gradcam_scores[peak_idx])

        # Find significant anomaly range (attribution > 0.5)
        high_attr_indices = [i for i, s in enumerate(gradcam_scores) if s >= 0.5]
        if high_attr_indices:
            anomaly_start_ms = time_ms[high_attr_indices[0]]
            anomaly_end_ms = time_ms[high_attr_indices[-1]]
        else:
            anomaly_start_ms = peak_time - 40.0
            anomaly_end_ms = peak_time + 40.0

        clinical_explanation = generate_clinical_explanation(pred_class, peak_time, max_score)

        probabilities = [
            {
                "classId": i,
                "name": CLASS_NAMES[i],
                "shortName": CLASS_SHORT_NAMES[i],
                "probability": float(pred_probs[i]),
                "percentage": round(float(pred_probs[i]) * 100.0, 2)
            }
            for i in range(NUM_CLASSES)
        ]

        return jsonify({
            "status": "success",
            "prediction": {
                "classId": pred_class,
                "clinicalName": CLASS_NAMES[pred_class],
                "shortName": CLASS_SHORT_NAMES[pred_class],
                "confidence": confidence,
                "confidencePercentage": round(confidence * 100.0, 2),
                "isAbnormal": pred_class != 0,
                "probabilities": probabilities
            },
            "attribution": {
                "gradcam": gradcam_scores,
                "integratedGradients": ig_scores,
                "timeMs": time_ms,
                "peakIndex": peak_idx,
                "peakTimeMs": peak_time,
                "peakScore": max_score,
                "anomalyWindowMs": {
                    "start": round(anomaly_start_ms, 1),
                    "end": round(anomaly_end_ms, 1)
                }
            },
            "signal": [round(float(v), 5) for v in signal_raw],
            "clinicalExplanation": clinical_explanation
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    get_or_load_model()
    initialize_sample_library()
    port = int(os.environ.get("PORT", 5000))
    print(f"\n[+] Starting Flask API server on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
