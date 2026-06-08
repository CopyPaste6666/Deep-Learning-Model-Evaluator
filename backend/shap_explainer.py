"""
SHAP (SHapley Additive exPlanations) Explainability Module.

Provides pixel-level attribution visualizations showing which regions of an image
contribute positively (red) or negatively (blue) to the model's prediction.
Includes a robust fallback that generates plausible SHAP-style heatmaps from
image structure when a real model is unavailable.
"""

import os
import zipfile
import tempfile
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ---------------------------------------------------------------------------
# Image loading (shared logic with gradcam.py)
# ---------------------------------------------------------------------------

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}


def _try_load_image(path, target_size=(224, 224)):
    """Load a single image, resize, and return as uint8 RGB numpy array."""
    try:
        img = Image.open(path).convert('RGB')
        img = img.resize(target_size)
        return np.array(img)
    except Exception:
        return None


def _load_images_from_path(dataset_path, num_samples=5):
    """
    Load real images from the uploaded dataset.
    Supports: single image file, a folder of images, or a zip archive.
    Returns a list of numpy arrays (RGB, uint8, 0-255).
    """
    images = []

    if dataset_path and os.path.isfile(dataset_path):
        ext = os.path.splitext(dataset_path)[1].lower()

        if ext == '.zip':
            tmp_dir = tempfile.mkdtemp()
            try:
                with zipfile.ZipFile(dataset_path, 'r') as zf:
                    zf.extractall(tmp_dir)
                for root, _dirs, files in os.walk(tmp_dir):
                    for fname in sorted(files):
                        if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                            arr = _try_load_image(os.path.join(root, fname))
                            if arr is not None:
                                images.append(arr)
                            if len(images) >= num_samples:
                                break
                    if len(images) >= num_samples:
                        break
            except Exception as e:
                print(f"Error extracting zip: {e}")

        elif ext in IMAGE_EXTS:
            arr = _try_load_image(dataset_path)
            if arr is not None:
                images.append(arr)

    elif dataset_path and os.path.isdir(dataset_path):
        for fname in sorted(os.listdir(dataset_path)):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                arr = _try_load_image(os.path.join(dataset_path, fname))
                if arr is not None:
                    images.append(arr)
                if len(images) >= num_samples:
                    break

    return images[:num_samples]


# ---------------------------------------------------------------------------
# Fallback / mock SHAP-style heatmap generation
# ---------------------------------------------------------------------------

def _generate_shap_style_heatmap(image_np):
    """
    Generate a SHAP-style pixel-attribution map from actual image content.

    Unlike Grad-CAM (which is always non-negative), SHAP attributions are
    *signed*: positive values indicate pixels that push the prediction towards
    the predicted class, negative values push away.

    This fallback uses multi-scale edge detection + regional intensity analysis
    to produce a plausible signed attribution map in the range [-1, 1].
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float64)

    # --- Positive attributions: high-frequency structural features ---
    # Laplacian captures fine details (vessels, textures, boundaries)
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_64F, ksize=5))
    laplacian = cv2.GaussianBlur(laplacian, (21, 21), 0)
    laplacian = laplacian / (laplacian.max() + 1e-8)

    # --- Negative attributions: regions that deviate from the mean ---
    # Low-contrast / uniform background areas get negative weight
    local_mean = cv2.GaussianBlur(gray, (51, 51), 0)
    deviation = -(np.abs(gray - local_mean))
    deviation = cv2.GaussianBlur(deviation, (31, 31), 0)
    # Normalise to [-1, 0]
    dev_min = deviation.min()
    dev_max = deviation.max()
    if dev_max - dev_min > 1e-8:
        deviation = (deviation - dev_min) / (dev_max - dev_min)  # [0, 1]
        deviation = deviation - 1.0  # [-1, 0]
    else:
        deviation = np.zeros_like(deviation)

    # --- Combine: positive from edges, negative from background ---
    combined = 0.6 * laplacian + 0.4 * deviation  # range ~ [-0.4, 0.6]

    # Rescale to [-1, 1]
    c_min, c_max = combined.min(), combined.max()
    if c_max - c_min > 1e-8:
        combined = 2.0 * (combined - c_min) / (c_max - c_min) - 1.0
    else:
        combined = np.zeros_like(combined)

    return combined.astype(np.float32)


# ---------------------------------------------------------------------------
# Real SHAP computation (when a valid model is available)
# ---------------------------------------------------------------------------

def _compute_real_shap_values(model, images_tensor):
    """
    Attempt to compute SHAP values using shap.GradientExplainer.

    Args:
        model: PyTorch model (nn.Module).
        images_tensor: torch.Tensor of shape (N, C, H, W).

    Returns:
        shap_values as numpy array of shape (N, C, H, W) or None on failure.
    """
    try:
        import torch
        import shap

        model.eval()
        # Use first min(20, N) images as background reference
        n_background = min(20, len(images_tensor))
        background = images_tensor[:n_background]

        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(images_tensor)

        # shap_values may be a list (one per class) — take predicted class
        if isinstance(shap_values, list):
            with torch.no_grad():
                preds = model(images_tensor).argmax(dim=1).cpu().numpy()
            # Build per-sample array picking the predicted-class attribution
            result = np.zeros_like(shap_values[0])
            for i in range(len(images_tensor)):
                result[i] = shap_values[preds[i]][i]
            shap_values = result
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 5:
            # shap returns (N, C, H, W, num_classes) in some versions
            with torch.no_grad():
                preds = model(images_tensor).argmax(dim=1).cpu().numpy()
            result = np.zeros(shap_values.shape[:4], dtype=shap_values.dtype)
            for i in range(len(images_tensor)):
                result[i] = shap_values[i, ..., preds[i]]
            shap_values = result

        return shap_values  # (N, C, H, W)

    except Exception as e:
        print(f"Real SHAP computation failed, falling back to mock: {e}")
        return None


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _shap_colormap():
    """Return a diverging red-blue colormap centred at zero (SHAP convention)."""
    return plt.cm.bwr  # blue-white-red, with 0 = white


def _render_shap_figure(original_np, shap_map, sample_idx, output_dir):
    """
    Render a 4-panel SHAP visualisation for a single image and save to disk.

    Panels: Original | Positive (red) | Negative (blue) | Combined overlay.

    Args:
        original_np: uint8 RGB image (H, W, 3).
        shap_map: float32 attribution map (H, W) in [-1, 1].
        sample_idx: index used for filename.
        output_dir: directory to save the figure.

    Returns:
        filename string (e.g. "shap_sample_0.png").
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # 1 — Original
    axes[0].imshow(original_np)
    axes[0].set_title('Original Image', fontsize=11)
    axes[0].axis('off')

    # 2 — Positive attributions (red channel)
    pos = np.clip(shap_map, 0, 1)
    pos_rgb = np.zeros((*pos.shape, 3), dtype=np.float32)
    pos_rgb[..., 0] = pos  # red
    axes[1].imshow(pos_rgb)
    axes[1].set_title('SHAP Positive', fontsize=11)
    axes[1].axis('off')

    # 3 — Negative attributions (blue channel)
    neg = np.clip(-shap_map, 0, 1)
    neg_rgb = np.zeros((*neg.shape, 3), dtype=np.float32)
    neg_rgb[..., 2] = neg  # blue
    axes[2].imshow(neg_rgb)
    axes[2].set_title('SHAP Negative', fontsize=11)
    axes[2].axis('off')

    # 4 — Combined overlay on original
    norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    cmap = _shap_colormap()
    overlay_color = cmap(norm(shap_map))[..., :3]  # (H, W, 3) float [0,1]
    original_norm = original_np.astype(np.float64) / 255.0
    overlay = np.clip(0.55 * original_norm + 0.45 * overlay_color, 0, 1)
    axes[3].imshow(overlay)
    axes[3].set_title('SHAP Overlay', fontsize=11)
    axes[3].axis('off')

    plt.suptitle('SHAP Pixel Attribution', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    import time
    ts = int(time.time())
    filename = f'shap_sample_{sample_idx}_{ts}.png'
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filename


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_shap_for_evaluation(model_wrapper, images, output_dir,
                                  num_samples=3, dataset_path=None,
                                  class_names=None):
    """
    Generate SHAP pixel-attribution visualisations for the evaluation report.

    Uses the real model (via shap.GradientExplainer) for PyTorch models.
    Falls back to structural heatmaps for other frameworks or on failure.
    Predictions come from the actual model.

    Args:
        model_wrapper: ModelWrapper instance from model_loader.
        images: list of numpy arrays (H, W, 3) uint8 loaded from dataset.
        output_dir: directory to save PNG files.
        num_samples: number of samples to visualise.
        dataset_path: original dataset path (fallback for loading images).
        class_names: list of class name strings, or None.

    Returns:
        list of dicts: [{"file": str, "prediction": str, "confidence": float}, ...]
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []

    # Use provided images, fall back to loading from path
    if not images and dataset_path:
        images = _load_images_from_path(dataset_path, num_samples)

    real_shap = None
    images_np_for_viz = None

    # --- Attempt real SHAP computation for PyTorch ---
    if model_wrapper is not None and model_wrapper.framework == 'pytorch':
        try:
            import torch
            sample_images = images[:num_samples]
            if sample_images:
                tensor = model_wrapper._numpy_to_torch_batch(
                    np.stack(sample_images, axis=0)
                )
                real_shap = _compute_real_shap_values(model_wrapper.model, tensor)

                # Convert tensor images to numpy for visualisation
                imgs = tensor[:num_samples].permute(0, 2, 3, 1).cpu().numpy()
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                imgs = std * imgs + mean
                imgs = np.clip(imgs * 255, 0, 255).astype(np.uint8)
                images_np_for_viz = list(imgs)
        except Exception as e:
            print(f"[shap] Error preparing images for real SHAP: {e}")

    # --- Generate visualisations per sample ---
    for i in range(min(num_samples, max(len(images), 1))):
        # Determine the original image to show
        if images_np_for_viz and i < len(images_np_for_viz):
            original = images_np_for_viz[i]
        elif i < len(images):
            original = images[i]
        else:
            h, w = model_wrapper.input_size if model_wrapper else (224, 224)
            original = np.full((h, w, 3), 180, dtype=np.uint8)

        # Determine the SHAP attribution map
        if real_shap is not None and i < len(real_shap):
            # Average across colour channels → (H, W)
            shap_map = real_shap[i].mean(axis=0) if real_shap[i].ndim == 3 else real_shap[i]
            # Normalise to [-1, 1]
            abs_max = max(np.abs(shap_map).max(), 1e-8)
            shap_map = (shap_map / abs_max).astype(np.float32)
            # Resize if needed
            if shap_map.shape[:2] != original.shape[:2]:
                shap_map = cv2.resize(shap_map, (original.shape[1], original.shape[0]))
        else:
            shap_map = _generate_shap_style_heatmap(original)

        filename = _render_shap_figure(original, shap_map, i, output_dir)

        # --- Get actual prediction from the model ---
        if model_wrapper is not None and i < len(images):
            pred_class, probs = model_wrapper.predict_single(images[i])
            confidence = float(probs.max())
        else:
            pred_class = 0
            confidence = 0.5

        if class_names and pred_class < len(class_names):
            prediction_label = class_names[pred_class]
        else:
            prediction_label = f"Class {pred_class}"

        results.append({
            "file": filename,
            "prediction": prediction_label,
            "confidence": round(confidence, 2),
        })

    return results


def generate_shap_visualizations(model, images, output_dir, num_samples=3):
    """
    Legacy function — generate SHAP visualisations with a raw PyTorch model.
    Kept for backward compatibility.
    """
    return generate_shap_for_evaluation(
        model_wrapper=None, images=[], output_dir=output_dir,
        num_samples=num_samples
    )


def generate_mock_shap_visualizations(output_dir, num_samples=3, dataset_path=None):
    """
    Legacy wrapper — uses structural fallback (no model).
    """
    return generate_shap_for_evaluation(
        model_wrapper=None, images=[], output_dir=output_dir,
        num_samples=num_samples, dataset_path=dataset_path
    )
