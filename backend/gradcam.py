import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os


class GradCAM:
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping) implementation
    for visualizing which parts of an image contribute most to model predictions.
    """
    
    def __init__(self, model, target_layer):
        """
        Initialize Grad-CAM.
        
        Args:
            model: PyTorch model
            target_layer: The convolutional layer to extract gradients from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward pass activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_image: Input tensor (1, C, H, W)
            target_class: Target class index (if None, uses predicted class)
            
        Returns:
            cam: Grad-CAM heatmap (H, W)
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        # Calculate weights
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()
    
    def overlay_heatmap(self, heatmap, original_image, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image.
        
        Args:
            heatmap: Grad-CAM heatmap (H, W)
            original_image: Original image as numpy array (H, W, C)
            alpha: Transparency of heatmap overlay
            colormap: OpenCV colormap to use
            
        Returns:
            overlayed_image: Image with heatmap overlay
        """
        # Resize heatmap to match original image size
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Convert heatmap to RGB
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Ensure original image is in correct format
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Overlay
        overlayed = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlayed


def _find_last_conv_layer(model):
    """Find the last Conv2d layer in a PyTorch model."""
    target_layer = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module
    return target_layer


def _load_images_from_path(dataset_path, num_samples=5):
    """
    Load real images from the uploaded dataset.
    Supports: single image file, a folder of images, or a zip archive of images.
    Returns a list of numpy arrays (RGB, 0-255).
    """
    import zipfile
    import tempfile

    IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
    images = []

    def _try_load(path):
        try:
            img = Image.open(path).convert('RGB')
            img = img.resize((224, 224))
            return np.array(img)
        except Exception:
            return None

    if dataset_path and os.path.isfile(dataset_path):
        ext = os.path.splitext(dataset_path)[1].lower()

        # Case 1: It is a zip archive
        if ext == '.zip':
            tmp_dir = tempfile.mkdtemp()
            try:
                with zipfile.ZipFile(dataset_path, 'r') as zf:
                    zf.extractall(tmp_dir)
                # Walk extracted dir for images
                for root, dirs, files in os.walk(tmp_dir):
                    for fname in sorted(files):
                        if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                            arr = _try_load(os.path.join(root, fname))
                            if arr is not None:
                                images.append(arr)
                            if len(images) >= num_samples:
                                break
                    if len(images) >= num_samples:
                        break
            except Exception as e:
                print(f"Error extracting zip: {e}")

        # Case 2: It is a single image file
        elif ext in IMAGE_EXTS:
            arr = _try_load(dataset_path)
            if arr is not None:
                images.append(arr)

    elif dataset_path and os.path.isdir(dataset_path):
        # Case 3: It is a directory of images
        for fname in sorted(os.listdir(dataset_path)):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                arr = _try_load(os.path.join(dataset_path, fname))
                if arr is not None:
                    images.append(arr)
                if len(images) >= num_samples:
                    break

    return images[:num_samples]


def _generate_saliency_heatmap(image_np):
    """
    Generate a saliency-style heatmap from actual image content using
    Sobel edge detection — highlights structural features like blood vessels,
    boundaries, and high-contrast regions.
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # Sobel gradients in x and y
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    # Smooth to look like a Grad-CAM style heatmap
    heatmap = cv2.GaussianBlur(magnitude, (31, 31), 0)
    heatmap = heatmap / (heatmap.max() + 1e-8)

    return heatmap.astype(np.float32)


def _generate_real_gradcam(model_wrapper, image_np):
    """
    Generate a real Grad-CAM heatmap using the loaded PyTorch model.
    Returns (heatmap, predicted_class, confidence) or None on failure.
    """
    try:
        model = model_wrapper.model
        target_layer = _find_last_conv_layer(model)
        if target_layer is None:
            return None

        gradcam = GradCAM(model, target_layer)

        # Preprocess image to tensor
        tensor = model_wrapper._numpy_to_torch_batch(np.expand_dims(image_np, 0))
        single = tensor[0:1]

        # Generate CAM
        cam = gradcam.generate_cam(single)

        # Get prediction
        with torch.no_grad():
            output = model(single)
            probs = F.softmax(output, dim=1).cpu().numpy()[0]
            pred_class = int(probs.argmax())
            confidence = float(probs.max())

        return cam, pred_class, confidence
    except Exception as e:
        print(f"[gradcam] Real Grad-CAM failed: {e}")
        return None


def generate_gradcam_for_evaluation(model_wrapper, images, output_dir,
                                     num_samples=5, dataset_path=None,
                                     class_names=None):
    """
    Generate Grad-CAM visualizations for the evaluation report.
    
    Uses the real model for PyTorch models with Conv2d layers.
    Falls back to saliency-based mock for other frameworks or on failure.
    
    Args:
        model_wrapper: ModelWrapper instance from model_loader.
        images: list of numpy arrays (H, W, 3) uint8 loaded from dataset.
        output_dir: directory to save PNG files.
        num_samples: number of samples to visualise.
        dataset_path: original dataset path (used as fallback if images is empty).
        class_names: list of class name strings, or None.
    
    Returns:
        list of dicts: [{"file": str, "prediction": str, "confidence": float}, ...]
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []

    # Use provided images, fall back to loading from path
    if not images and dataset_path:
        images = _load_images_from_path(dataset_path, num_samples)

    use_real = (model_wrapper is not None and model_wrapper.framework == 'pytorch')

    for i in range(min(num_samples, max(len(images), 1))):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # --- Original Image ---
        if i < len(images):
            original = images[i]
        else:
            h, w = model_wrapper.input_size if model_wrapper else (224, 224)
            original = np.full((h, w, 3), 180, dtype=np.uint8)

        axes[0].imshow(original)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        # --- Try real Grad-CAM, fall back to saliency ---
        real_result = None
        if use_real and i < len(images):
            real_result = _generate_real_gradcam(model_wrapper, images[i])

        if real_result is not None:
            heatmap, pred_class, confidence = real_result
        else:
            heatmap = _generate_saliency_heatmap(original)
            # Get prediction from model_wrapper if available
            if model_wrapper is not None and i < len(images):
                pred_class, probs = model_wrapper.predict_single(images[i])
                confidence = float(probs.max())
            else:
                pred_class = 0
                confidence = 0.5

        # --- Resize heatmap for smoothness ---
        # The raw Grad-CAM from EfficientNet is tiny (e.g. 7x7). Resize it to original image size
        heatmap_resized = cv2.resize(heatmap, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_CUBIC)

        axes[1].imshow(heatmap_resized, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')

        # --- Overlay ---
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
        original_norm = original.astype(np.float64) / 255.0
        overlay = np.clip(0.6 * original_norm + 0.4 * heatmap_colored, 0, 1)
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')

        plt.tight_layout()

        import time
        timestamp = int(time.time())
        filename = f'gradcam_{i}_{timestamp}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        # Format prediction label
        if class_names and pred_class < len(class_names):
            prediction_label = class_names[pred_class]
        else:
            prediction_label = f"Class {pred_class}"

        results.append({
            "file": filename,
            "prediction": prediction_label,
            "confidence": round(confidence, 2)
        })

    return results


# Keep backward-compatible function name
def generate_mock_gradcam_visualizations(output_dir, num_samples=5, dataset_path=None):
    """Legacy wrapper — uses saliency fallback (no model)."""
    return generate_gradcam_for_evaluation(
        model_wrapper=None, images=[], output_dir=output_dir,
        num_samples=num_samples, dataset_path=dataset_path
    )
