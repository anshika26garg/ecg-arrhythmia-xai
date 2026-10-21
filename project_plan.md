# Project Initialization Plan

This artifact outlines the next steps to flesh out the ML project skeleton. It includes a set of configurable choices that we need your input on before generating the remaining source files.

## Choices to Make

1. **Primary Dataset** – Which dataset should be set as the default for the training pipeline?
   - PTB‑XL (12‑lead, 10‑second recordings, multi‑label diagnosis)
   - MIT‑BIH Arrhythmia Database (2‑lead, variable‑length recordings)

2. **Explainability Method** – Which XAI technique would you like to integrate as the default?
   - SHAP (DeepExplainer) – provides per‑time‑step attribution heat‑maps.
   - Integrated Gradients – gradient‑based, generally faster.

3. **Training Configuration** – Do you want a quick‑start configuration (few epochs, small batch) for prototyping, or a full‑scale training setup?
   - Quick‑start (5 epochs, batch size 32)
   - Full‑scale (30+ epochs, batch size 64, learning‑rate scheduler)

4. **Demo Format** – Would you like a Jupyter notebook that walks through data loading, model training, and explanation generation?
   - Yes, include a notebook.
   - No, stick to CLI scripts only.

Please select one option for each bullet point. Your selections will guide the creation of `config.yaml`, the data loader implementation, training script, and optional notebook.
