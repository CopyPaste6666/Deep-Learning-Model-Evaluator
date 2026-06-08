"""
Unified Model Loader & Dataset Loader.

Supports loading models from:
  - PyTorch (.pt, .pth)
  - Keras / TensorFlow (.h5, .keras)
  - ONNX (.onnx)

Provides a uniform ModelWrapper with a .predict() interface regardless of
the underlying framework.
"""

import os
import zipfile
import tempfile
import numpy as np
from PIL import Image

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}


# ---------------------------------------------------------------------------
# Model Wrapper
# ---------------------------------------------------------------------------

class ModelWrapper:
    """
    Uniform wrapper around a loaded model (PyTorch, Keras, or ONNX).

    Attributes:
        framework (str): 'pytorch', 'keras', or 'onnx'
        model: The raw underlying model object.
        num_classes (int): Number of output classes (inferred after first predict).
        input_size (tuple): Expected (H, W) input size. Defaults to (224, 224).
    """

    def __init__(self, model, framework, input_size=(224, 224)):
        self.model = model
        self.framework = framework
        self.input_size = input_size
        self.num_classes = None
        self._onnx_input_name = None

        if framework == 'onnx':
            self._onnx_input_name = model.get_inputs()[0].name

    # ---- Public API --------------------------------------------------------

    def predict(self, images_np):
        """
        Run inference on a batch of images.

        Args:
            images_np: list of numpy arrays (H, W, 3) uint8 [0-255],
                       OR a single numpy array (N, H, W, 3) uint8.

        Returns:
            predicted_classes: np.ndarray of shape (N,)  — class indices
            probabilities:     np.ndarray of shape (N, C) — softmax probs
        """
        if isinstance(images_np, list):
            images_np = np.stack(images_np, axis=0)

        if self.framework == 'pytorch':
            return self._predict_pytorch(images_np)
        elif self.framework == 'keras':
            return self._predict_keras(images_np)
        elif self.framework == 'onnx':
            return self._predict_onnx(images_np)
        else:
            raise ValueError(f"Unknown framework: {self.framework}")

    def predict_single(self, image_np):
        """Convenience: predict a single image. Returns (class_idx, probs_1d)."""
        classes, probs = self.predict([image_np])
        return int(classes[0]), probs[0]

    # ---- PyTorch -----------------------------------------------------------

    def _predict_pytorch(self, images_np):
        import torch
        import torch.nn.functional as F

        tensor = self._numpy_to_torch_batch(images_np)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()

        self.num_classes = probs.shape[1]
        return probs.argmax(axis=1), probs

    def _numpy_to_torch_batch(self, images_np):
        """Convert (N, H, W, 3) uint8 array to (N, 3, H, W) normalised float tensor."""
        import torch
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        tensors = [transform(img) for img in images_np]
        return torch.stack(tensors)

    # ---- Keras / TensorFlow ------------------------------------------------

    def _predict_keras(self, images_np):
        from tensorflow.keras.applications.imagenet_utils import preprocess_input
        import cv2

        batch = []
        for img in images_np:
            resized = cv2.resize(img, self.input_size)
            batch.append(resized.astype(np.float32))
        batch = np.stack(batch, axis=0)
        batch = preprocess_input(batch, mode='tf')  # scale to [-1, 1]

        probs = self.model.predict(batch, verbose=0)

        # Some Keras models output (N,1) for binary — expand to (N,2)
        if probs.ndim == 2 and probs.shape[1] == 1:
            probs = np.hstack([1 - probs, probs])

        self.num_classes = probs.shape[1]
        return probs.argmax(axis=1), probs

    # ---- ONNX --------------------------------------------------------------

    def _predict_onnx(self, images_np):
        import cv2

        batch = []
        for img in images_np:
            resized = cv2.resize(img, self.input_size).astype(np.float32) / 255.0
            # Normalise with ImageNet stats
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            resized = (resized - mean) / std
            # HWC -> CHW
            resized = resized.transpose(2, 0, 1)
            batch.append(resized)
        batch = np.stack(batch, axis=0).astype(np.float32)

        outputs = self.model.run(None, {self._onnx_input_name: batch})
        logits = outputs[0]

        # Apply softmax if not already probabilities
        if logits.min() < 0 or logits.max() > 1.01:
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
        else:
            probs = logits

        if probs.ndim == 2 and probs.shape[1] == 1:
            probs = np.hstack([1 - probs, probs])

        self.num_classes = probs.shape[1]
        return probs.argmax(axis=1), probs


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_model(model_path):
    """
    Load a model from disk and return a ModelWrapper.

    Supported formats:
        .pt, .pth   → PyTorch
        .h5, .keras → Keras / TensorFlow
        .onnx       → ONNX Runtime

    Raises:
        ValueError: If the file extension is not supported.
        RuntimeError: If the model fails to load.
    """
    ext = os.path.splitext(model_path)[1].lower()

    if ext in ('.pt', '.pth'):
        return _load_pytorch(model_path)
    elif ext in ('.h5', '.keras'):
        return _load_keras(model_path)
    elif ext == '.onnx':
        return _load_onnx(model_path)
    else:
        raise ValueError(
            f"Unsupported model format '{ext}'. "
            f"Supported: .pt, .pth, .h5, .keras, .onnx"
        )


def _load_pytorch(path):
    import torch

    try:
        # Try loading as TorchScript first (preferred)
        model = torch.jit.load(path, map_location='cpu')
        model.eval()
        print(f"[model_loader] Loaded PyTorch TorchScript model from {path}")
        return ModelWrapper(model, 'pytorch')
    except Exception:
        pass

    try:
        # Try loading as a full model (pickle-based)
        model = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(model, dict):
            # It's a state_dict, try to auto-detect architecture
            if 'features.0.0.weight' in model and 'classifier.1.weight' in model:
                try:
                    from torchvision import models
                    num_classes = model['classifier.1.weight'].shape[0]
                    
                    try_models = [
                        models.efficientnet_b0,
                        models.efficientnet_b1,
                        models.efficientnet_b2,
                        models.efficientnet_b3,
                        models.efficientnet_b4,
                        models.efficientnet_b5,
                        models.efficientnet_b6,
                        models.efficientnet_b7,
                        models.efficientnet_v2_s,
                        models.efficientnet_v2_m,
                        models.efficientnet_v2_l,
                    ]
                    
                    base_model = None
                    for model_fn in try_models:
                        try:
                            candidate = model_fn(num_classes=num_classes)
                            candidate.load_state_dict(model)
                            base_model = candidate
                            print(f"[model_loader] Successfully auto-detected and loaded {model_fn.__name__}")
                            break
                        except Exception:
                            continue
                            
                    if base_model is None:
                        raise RuntimeError("Could not match the state_dict to any EfficientNet variant.")
                        
                    base_model.eval()
                    return ModelWrapper(base_model, 'pytorch')
                except Exception as e:
                    print(f"Failed to auto-load EfficientNet: {e}")

            raise RuntimeError(
                "The uploaded .pt/.pth file contains only model weights (state_dict), "
                "not a full model architecture. Please save your model using "
                "torch.save(model, 'model.pt') instead of "
                "torch.save(model.state_dict(), 'model.pt')."
            )
        model.eval()
        print(f"[model_loader] Loaded PyTorch model from {path}")
        return ModelWrapper(model, 'pytorch')
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to load PyTorch model: {e}")


def _load_keras(path):
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(path, compile=False)
        print(f"[model_loader] Loaded Keras model from {path}")
        
        # Try to dynamically detect the input shape
        input_size = (224, 224)
        try:
            if hasattr(model, 'input_shape') and len(model.input_shape) >= 3:
                shape = model.input_shape
                if shape[1] is not None and shape[2] is not None:
                    input_size = (shape[1], shape[2])
                    print(f"[model_loader] Auto-detected Keras input size: {input_size}")
        except Exception as e:
            print(f"[model_loader] Could not auto-detect input size, using default {input_size}: {e}")

        return ModelWrapper(model, 'keras', input_size=input_size)
    except ImportError:
        raise RuntimeError(
            "TensorFlow is required to load .h5/.keras models. "
            "Install it with: pip install tensorflow"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load Keras model: {e}")


def _load_onnx(path):
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(path)
        print(f"[model_loader] Loaded ONNX model from {path}")
        return ModelWrapper(session, 'onnx')
    except ImportError:
        raise RuntimeError(
            "ONNX Runtime is required to load .onnx models. "
            "Install it with: pip install onnxruntime"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load ONNX model: {e}")


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------

def load_dataset(dataset_path, max_images=50, target_size=(224, 224)):
    """
    Load images from the uploaded dataset.

    Supports:
        - Single image file
        - Directory of images
        - Zip archive (flat or with class subfolders)

    Returns:
        images:      list of numpy arrays (H, W, 3) uint8
        labels:      list of int labels (if class subfolders found), or None
        class_names: list of class name strings, or None
    """
    images = []
    labels = []
    class_names = None

    if not dataset_path or not os.path.exists(dataset_path):
        return images, None, None

    # If it's a zip, extract to temp dir first
    actual_path = dataset_path
    tmp_dir = None
    if os.path.isfile(dataset_path) and dataset_path.lower().endswith('.zip'):
        tmp_dir = tempfile.mkdtemp()
        try:
            with zipfile.ZipFile(dataset_path, 'r') as zf:
                zf.extractall(tmp_dir)
            actual_path = tmp_dir
        except Exception as e:
            print(f"[model_loader] Error extracting zip: {e}")
            return images, None, None

    if os.path.isfile(actual_path):
        # Single image file
        ext = os.path.splitext(actual_path)[1].lower()
        if ext in IMAGE_EXTS:
            img = _load_single_image(actual_path, target_size)
            if img is not None:
                images.append(img)
        return images, None, None

    if os.path.isdir(actual_path):
        # Check for class subfolders
        subdirs = [d for d in sorted(os.listdir(actual_path))
                   if os.path.isdir(os.path.join(actual_path, d))
                   and not d.startswith('.') and not d.startswith('__')]

        # Check if subdirs contain images (class-based structure)
        has_class_structure = False
        if subdirs:
            for sd in subdirs:
                sd_path = os.path.join(actual_path, sd)
                has_images = any(
                    os.path.splitext(f)[1].lower() in IMAGE_EXTS
                    for f in os.listdir(sd_path)
                    if os.path.isfile(os.path.join(sd_path, f))
                )
                if has_images:
                    has_class_structure = True
                    break

        if has_class_structure:
            # Load with labels from subfolders
            class_names = sorted(subdirs)
            class_to_idx = {name: idx for idx, name in enumerate(class_names)}

            for cls_name in class_names:
                cls_dir = os.path.join(actual_path, cls_name)
                for fname in sorted(os.listdir(cls_dir)):
                    if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                        img = _load_single_image(os.path.join(cls_dir, fname), target_size)
                        if img is not None:
                            images.append(img)
                            labels.append(class_to_idx[cls_name])
                        if len(images) >= max_images:
                            break
                if len(images) >= max_images:
                    break

            return images, labels if labels else None, class_names
        else:
            # Flat directory — walk recursively for images
            for root, dirs, files in os.walk(actual_path):
                for fname in sorted(files):
                    if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                        img = _load_single_image(os.path.join(root, fname), target_size)
                        if img is not None:
                            images.append(img)
                        if len(images) >= max_images:
                            break
                if len(images) >= max_images:
                    break
            return images, None, None

    return images, None, None


def _load_single_image(path, target_size=(224, 224)):
    """Load and resize a single image to (H, W, 3) uint8."""
    try:
        img = Image.open(path).convert('RGB')
        img = img.resize(target_size)
        return np.array(img)
    except Exception:
        return None
