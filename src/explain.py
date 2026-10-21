"""
Explainable AI (XAI) Attribution Module for 1D Cardiac Time Series.
Implements:
1. 1D Grad-CAM (Gradient-Weighted Class Activation Mapping)
2. Integrated Gradients (Path integral of gradients w.r.t baseline)
Native TensorFlow/Keras implementation without third-party dependencies.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.collections as mcoll
import tensorflow as tf
from src.data_loader import CLASS_NAMES, CLASS_SHORT_NAMES, SAMPLING_RATE_HZ


def compute_1d_gradcam(model: tf.keras.Model, signal: np.ndarray, target_class: int,
                       last_conv_layer_name: str = "conv1d_2") -> np.ndarray:
    """
    Computes 1D Grad-CAM attribution scores using native TensorFlow GradientTape:
    1. Extracts activations from the last 1D Convolutional layer.
    2. Calculates the gradient of the predicted target class score w.r.t the feature maps.
    3. Global-average-pools the gradients over the temporal axis to compute channel importance weights.
    4. Computes the weighted combination of forward activation maps.
    5. Applies Rectified Linear Unit (ReLU) to isolate features positively contributing to the class.
    6. Interpolates the CAM back to the original input resolution (187 points).
    """
    conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output]
    )

    input_tensor = tf.convert_to_tensor(signal[np.newaxis, ...], dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor)
        target_score = predictions[:, target_class]

    grads = tape.gradient(target_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=1)  # Temporal pooling -> shape (1, filters)

    cam = tf.reduce_sum(conv_outputs * pooled_grads[:, tf.newaxis, :], axis=-1)  # shape (1, L_conv)
    cam = tf.maximum(cam, 0.0)  # ReLU
    cam_np = cam.numpy()[0]

    max_val = np.max(cam_np)
    if max_val > 0:
        cam_np = cam_np / max_val

    # Interpolate from downsampled length back to original sequence length (187)
    orig_length = signal.shape[0]
    cam_interpolated = np.interp(
        x=np.linspace(0, len(cam_np) - 1, orig_length),
        xp=np.arange(len(cam_np)),
        fp=cam_np
    )
    return cam_interpolated


def compute_integrated_gradients(model: tf.keras.Model, signal: np.ndarray, target_class: int,
                                 baseline: np.ndarray = None, num_steps: int = 50) -> np.ndarray:
    """
    Computes Integrated Gradients attribution along the linear path between baseline and input:
    IG_i(x) = (x_i - x'_i) * integral_0^1 (d F(x' + alpha*(x - x')) / d x_i) d alpha
    Baseline defaults to an all-zeros signal (representing the isoelectric zero potential).
    """
    if baseline is None:
        baseline = np.zeros_like(signal)

    # Generate alphas linearly spaced between 0 and 1
    alphas = np.linspace(0.0, 1.0, num_steps + 1)
    # Shape: (num_steps + 1, 187, 1)
    interpolated_inputs = [baseline + alpha * (signal - baseline) for alpha in alphas]
    interpolated_inputs = tf.convert_to_tensor(np.array(interpolated_inputs), dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(interpolated_inputs)
        predictions = model(interpolated_inputs)
        target_scores = predictions[:, target_class]

    grads = tape.gradient(target_scores, interpolated_inputs)  # Shape: (num_steps + 1, 187, 1)
    # Riemann sum approximation
    avg_grads = tf.reduce_mean(grads[:-1] + grads[1:], axis=0) / 2.0  # Shape: (187, 1)

    integrated_grads = (signal - baseline) * avg_grads.numpy()
    ig_attribution = np.maximum(integrated_grads.squeeze(), 0.0)  # Positive attributions

    max_val = np.max(ig_attribution)
    if max_val > 0:
        ig_attribution = ig_attribution / max_val

    return ig_attribution


def plot_explainable_ecg(signal: np.ndarray, attribution_scores: np.ndarray,
                         true_class: int, pred_class: int, pred_prob: float,
                         method_name: str = "1D Grad-CAM",
                         save_path: str = "xai_ecg_attribution.png"):
    """
    Visualizes the ECG signal with an integrated explainability heatmap overlay.
    - Top Panel: ECG waveform rendered as a multi-colored LineCollection, smoothly transitioning
      from low attribution (yellow) to high attribution (crimson red), plus shaded background spans.
    - Bottom Panel: 1D Attribution profile bar chart across time with peak morphological landmark annotation.
    """
    time_ms = (np.arange(len(signal)) / SAMPLING_RATE_HZ) * 1000.0  # Milliseconds
    raw_signal = signal.flatten()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [2.5, 1.2]})

    # Top Panel: Multi-Colored LineCollection
    points = np.array([time_ms, raw_signal]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    norm = plt.Normalize(0.0, 1.0)
    cmap = plt.get_cmap("YlOrRd")

    lc = mcoll.LineCollection(segments, cmap=cmap, norm=norm, linewidth=2.8, zorder=3)
    lc.set_array(attribution_scores[:-1])
    line = ax1.add_collection(lc)

    for t_idx in range(len(time_ms) - 1):
        ax1.axvspan(
            time_ms[t_idx], time_ms[t_idx+1],
            facecolor=cmap(attribution_scores[t_idx]),
            alpha=0.25 * attribution_scores[t_idx],
            zorder=1
        )

    ax1.set_xlim(time_ms[0], time_ms[-1])
    ax1.set_ylim(raw_signal.min() - 0.08, raw_signal.max() + 0.12)
    ax1.set_ylabel("Normalized Amplitude", fontsize=11, fontweight='bold')
    ax1.set_title(
        f"Explainable AI ({method_name}): {CLASS_NAMES[pred_class]}\n"
        f"Ground Truth: {CLASS_SHORT_NAMES[true_class]} | Prediction: {CLASS_SHORT_NAMES[pred_class]} "
        f"(Confidence: {pred_prob*100:.2f}%)",
        fontsize=12, fontweight='bold', pad=10
    )
    ax1.grid(True, linestyle='--', alpha=0.5, zorder=0)

    # Highlight peak activation landmark
    peak_idx = np.argmax(attribution_scores)
    ax1.annotate(
        f'Critical Morphological Region\n(Time: {time_ms[peak_idx]:.1f} ms, Score: {attribution_scores[peak_idx]:.2f})',
        xy=(time_ms[peak_idx], raw_signal[peak_idx]),
        xytext=(time_ms[peak_idx] - 320, raw_signal.max() * 0.85),
        arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=8),
        fontsize=10, fontweight='bold',
        bbox=dict(boxstyle="round,pad=0.4", fc="yellow", alpha=0.85, ec="black")
    )

    cbar = fig.colorbar(line, ax=ax1, orientation='vertical', pad=0.02)
    cbar.set_label(f"{method_name} Attribution Score", fontsize=10, fontweight='bold')

    # Bottom Panel: Attribution Bar Chart
    ax2.bar(time_ms, attribution_scores, width=7.0, color='crimson', alpha=0.75, label='Attribution Weight')
    ax2.plot(time_ms, attribution_scores, color='darkred', lw=1.5)
    ax2.set_xlabel("Time (milliseconds) [Sampling Rate = 125 Hz]", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Attribution", fontsize=10, fontweight='bold')
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"[*] Saved XAI Waveform Attribution Figure to '{save_path}'")
    plt.close()
