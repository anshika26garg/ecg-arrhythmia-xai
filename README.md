# Explainable Arrhythmia Classification from ECG Signals

This repository contains an end-to-end, reproducible deep learning project for classifying cardiac arrhythmias from single-lead ECG signals using a hybrid **1D-CNN + BiLSTM** architecture, paired with **1D Grad-CAM (Gradient-weighted Class Activation Mapping)** for clinical interpretability.

## Dataset
- **Database:** MIT-BIH Arrhythmia Database (AAMI EC57 standard).
- **Format:** Kaggle preprocessed CSV (`shayanfazeli/heartbeat`):
  - `mitbih_train.csv`: 87,554 heartbeats.
  - `mitbih_test.csv`: 21,892 heartbeats.
- **Sampling Rate:** 125 Hz (187 time steps ~ 1.5 seconds per beat).
- **Classes:**
  0. **N:** Non-Ectopic / Normal Beat (~82.8%)
  1. **S:** Supraventricular Ectopic Beat (~2.5%)
  2. **V:** Ventricular Ectopic Beat / PVC (~6.6%)
  3. **F:** Fusion Beat (~0.7%)
  4. **Q:** Unknown / Unclassifiable Beat (~7.4%)

## Quickstart

```bash
# 1. Setup Environment
pip install -r requirements.txt

# 2. Download Dataset
kaggle datasets download -d shayanfazeli/heartbeat
unzip heartbeat.zip

# 3. Run Pipeline
python arrhythmia_xai_pipeline.py
```

## Generated Outputs
- `eda_sample_heartbeats.png`: 5-panel morphological comparison across all 5 classes.
- `eval_learning_curves.png`: Training & validation loss and accuracy curves.
- `eval_confusion_matrix.png`: Normalized confusion matrix with clinical recall rates.
- `xai_ecg_gradcam.png`: 1D Grad-CAM attribution overlay highlighting salient segments (QRS / T-wave).
