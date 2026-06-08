import os
import time
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, roc_curve, confusion_matrix,
    accuracy_score
)
from model_loader import load_model, load_dataset
from gradcam import generate_gradcam_for_evaluation
from shap_explainer import generate_shap_for_evaluation
from trust_safety import TrustSafetyEvaluator


def sanitize_for_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    elif isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    return obj


def generate_confusion_matrix_plot(y_true, y_pred, output_path, class_names=None):
    """Generate and save confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    labels = class_names if class_names else 'auto'
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return os.path.basename(output_path)


def generate_roc_curve_plot(y_true, y_scores, output_path):
    """Generate and save ROC curve visualization."""
    try:
        # For binary classification
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        auc_score = roc_auc_score(y_true, y_scores)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return os.path.basename(output_path), auc_score
    except Exception as e:
        print(f"Error generating ROC curve: {e}")
        return None, None


def generate_confidence_distribution_plot(confidences, output_path):
    """Generate a histogram of prediction confidence scores."""
    plt.figure(figsize=(8, 6))
    plt.hist(confidences, bins=20, color='#3498db', edgecolor='white', alpha=0.8)
    plt.axvline(x=np.mean(confidences), color='#e74c3c', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(confidences):.3f}')
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Count')
    plt.title('Prediction Confidence Distribution')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return os.path.basename(output_path)


def generate_prediction_distribution_plot(predicted_classes, output_path, class_names=None):
    """Generate a bar chart of predicted class distribution."""
    unique, counts = np.unique(predicted_classes, return_counts=True)
    labels = [class_names[u] if class_names and u < len(class_names) else f"Class {u}"
              for u in unique]

    plt.figure(figsize=(8, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique)))
    plt.bar(labels, counts, color=colors, edgecolor='white')
    plt.xlabel('Predicted Class')
    plt.ylabel('Count')
    plt.title('Prediction Distribution Across Classes')

    for i, (lbl, cnt) in enumerate(zip(labels, counts)):
        plt.text(i, cnt + 0.5, str(cnt), ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return os.path.basename(output_path)


def generate_metrics_summary_plot(metrics, output_path):
    """Generate a bar chart summarizing key metrics."""
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    plt.figure(figsize=(10, 6))
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
    bars = plt.bar(metric_names, metric_values, color=colors[:len(metric_names)])
    plt.ylim([0, 1.0])
    plt.ylabel('Score')
    plt.title('Model Performance Metrics')
    plt.xticks(rotation=45, ha='right')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return os.path.basename(output_path)


def calculate_comprehensive_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate comprehensive evaluation metrics (requires ground truth)."""
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # AUC-ROC (if probabilities available)
    if y_pred_proba is not None:
        try:
            if len(np.unique(y_true)) == 2:  # Binary classification
                if len(y_pred_proba.shape) > 1:
                    metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                else:
                    metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
            else:  # Multi-class
                metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba, 
                                                   average='weighted', multi_class='ovr')
        except Exception as e:
            print(f"Could not calculate AUC-ROC: {e}")
            metrics['auc_roc'] = None
    
    return metrics


def calculate_inference_metrics(predicted_classes, probabilities):
    """
    Calculate metrics when no ground truth is available.
    Based on prediction confidence and distribution analysis.
    """
    metrics = {}

    confidences = probabilities.max(axis=1)
    metrics['mean_confidence'] = float(np.mean(confidences))
    metrics['min_confidence'] = float(np.min(confidences))
    metrics['max_confidence'] = float(np.max(confidences))
    metrics['confidence_std'] = float(np.std(confidences))

    # Prediction diversity: entropy of the class distribution
    unique, counts = np.unique(predicted_classes, return_counts=True)
    n_classes_predicted = len(unique)
    total = len(predicted_classes)
    class_probs = counts / total
    entropy = -np.sum(class_probs * np.log2(class_probs + 1e-10))
    max_entropy = np.log2(max(n_classes_predicted, 2))
    metrics['prediction_diversity'] = float(entropy / max_entropy) if max_entropy > 0 else 0.0

    return metrics


def calculate_robustness_score(model_wrapper, images, num_test=10):
    """
    Compute robustness by applying small perturbations to images
    and checking if predictions remain stable.
    """
    if not images:
        return 0.5

    test_images = images[:min(num_test, len(images))]
    original_classes, _ = model_wrapper.predict(test_images)
    
    perturbation_types = [
        ('gaussian_noise', lambda img: np.clip(
            img.astype(np.float32) + np.random.normal(0, 10, img.shape), 0, 255
        ).astype(np.uint8)),
        ('brightness', lambda img: np.clip(
            img.astype(np.float32) * 1.15, 0, 255
        ).astype(np.uint8)),
        ('contrast', lambda img: np.clip(
            (img.astype(np.float32) - 128) * 1.1 + 128, 0, 255
        ).astype(np.uint8)),
    ]

    stability_scores = []
    for name, perturb_fn in perturbation_types:
        perturbed = [perturb_fn(img) for img in test_images]
        perturbed_classes, _ = model_wrapper.predict(perturbed)
        agreement = np.mean(original_classes == perturbed_classes)
        stability_scores.append(agreement)

    return float(np.mean(stability_scores))


def calculate_explainability_consistency(model_wrapper, images, num_test=5):
    """
    Measure how consistent model explanations are across similar inputs.
    Uses prediction variance across small perturbations as a proxy.
    """
    if not images or len(images) < 2:
        return 0.5

    test_images = images[:min(num_test, len(images))]
    
    # Get predictions for slightly different versions of each image
    consistency_scores = []
    for img in test_images:
        variants = [img]
        # Create small variants
        for _ in range(3):
            noise = np.random.normal(0, 3, img.shape).astype(np.float32)
            variant = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            variants.append(variant)

        _, probs = model_wrapper.predict(variants)
        # Consistency = 1 - mean std of probabilities across variants
        prob_std = np.std(probs, axis=0).mean()
        consistency_scores.append(1.0 - min(prob_std * 5, 1.0))

    return float(np.mean(consistency_scores))


def compute_bias_metrics_from_predictions(predicted_classes, probabilities):
    """
    Compute bias-related metrics from actual predictions.
    When no protected attributes are available, we analyse the model's
    prediction distribution for signs of systematic bias.
    """
    confidences = probabilities.max(axis=1)
    unique_classes, counts = np.unique(predicted_classes, return_counts=True)
    n_total = len(predicted_classes)

    # Disparate impact: ratio of smallest to largest class prediction rate
    if len(counts) >= 2:
        min_rate = counts.min() / n_total
        max_rate = counts.max() / n_total
        disparate_impact = float(min_rate / max_rate) if max_rate > 0 else 0.0
    else:
        disparate_impact = 0.0  # Only predicting one class = high bias

    # Demographic parity: how evenly distributed predictions are
    if len(counts) >= 2:
        expected_rate = 1.0 / len(unique_classes)
        actual_rates = counts / n_total
        parity = 1.0 - np.mean(np.abs(actual_rates - expected_rate))
    else:
        parity = 0.0

    # Equal opportunity proxy: consistency of high-confidence predictions
    high_conf_mask = confidences > 0.8
    if high_conf_mask.sum() > 0:
        hc_classes = predicted_classes[high_conf_mask]
        hc_unique, hc_counts = np.unique(hc_classes, return_counts=True)
        if len(hc_counts) >= 2:
            equal_opp = float(hc_counts.min() / hc_counts.max())
        else:
            equal_opp = 0.0
    else:
        equal_opp = 0.5

    return {
        "disparate_impact": round(disparate_impact, 3),
        "demographic_parity": round(parity, 3),
        "equal_opportunity": round(equal_opp, 3),
    }


def generate_report(results, output_path, visualizations=None):
    """Generate comprehensive PDF report with visualizations."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', size=20)
    
    # Title
    pdf.cell(0, 15, txt="Model Evaluation Report", ln=1, align='C')
    pdf.ln(5)
    
    # Timestamp
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 5, txt=f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ln=1, align='C')
    pdf.ln(3)

    # Evaluation mode
    mode = results.get('evaluation_mode', 'inference_only')
    pdf.set_font("Arial", 'I', size=10)
    pdf.cell(0, 5, txt=f"Mode: {'Full (with labels)' if mode == 'full' else 'Inference Only (no labels)'}", ln=1, align='C')
    pdf.ln(10)
    
    # === DEPLOYMENT READINESS SCORE ===
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(0, 10, txt="Deployment Readiness Score", ln=1)
    pdf.set_font("Arial", size=14)
    pdf.set_text_color(0, 128, 0)
    pdf.cell(0, 10, txt=f"{results['deployment_readiness_score']}/100", ln=1)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(5)
    
    # === TRUST & SAFETY SCORE ===
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(0, 10, txt="Trust & Safety Analysis", ln=1)
    pdf.set_font("Arial", size=12)
    
    trust_safety = results.get('trust_safety', {})
    pdf.cell(0, 8, txt=f"Overall Score: {trust_safety.get('overall_score', 'N/A')}", ln=1)
    pdf.cell(0, 8, txt=f"Safety Level: {trust_safety.get('safety_level', 'N/A')}", ln=1)
    pdf.ln(3)
    
    # Component scores
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 8, txt="Component Scores:", ln=1)
    pdf.set_font("Arial", size=11)
    component_scores = trust_safety.get('component_scores', {})
    for key, value in component_scores.items():
        pdf.cell(0, 6, txt=f"  - {key.replace('_', ' ').title()}: {value}", ln=1)
    pdf.ln(5)
    
    # === PERFORMANCE METRICS ===
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(0, 10, txt="Performance Metrics", ln=1)
    pdf.set_font("Arial", size=12)
    
    metrics = results.get('performance_metrics', {})
    for key, value in metrics.items():
        if value is not None:
            if isinstance(value, float):
                pdf.cell(0, 7, txt=f"{key.replace('_', ' ').title()}: {value:.4f}", ln=1)
            else:
                pdf.cell(0, 7, txt=f"{key.replace('_', ' ').title()}: {value}", ln=1)
    pdf.ln(5)
    
    # === BIAS METRICS ===
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(0, 10, txt="Bias & Fairness Metrics", ln=1)
    pdf.set_font("Arial", size=12)
    bias = results.get('bias_metrics', {})
    for k, v in bias.items():
        pdf.cell(0, 7, txt=f"{k.replace('_', ' ').title()}: {v}", ln=1)
    pdf.ln(5)
    
    # === ROBUSTNESS ===
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(0, 10, txt="Robustness Analysis", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 7, txt=f"Robustness Score: {results.get('robustness_score', 'N/A')}", ln=1)
    pdf.ln(5)
    
    # === EXPLAINABILITY ===
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(0, 10, txt="Explainability Analysis", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 7, txt=f"Consistency Score: {results.get('explainability_consistency', 'N/A')}", ln=1)
    pdf.ln(10)
    
    # === VISUALIZATIONS ===
    if visualizations:
        pdf.add_page()
        pdf.set_font("Arial", 'B', size=16)
        pdf.cell(0, 10, txt="Visualizations", ln=1)
        pdf.ln(5)
        
        reports_dir = os.path.dirname(output_path)
        
        # Separate SHAP items from other visualizations
        shap_keys = {'shap_samples', 'shap_predictions'}
        other_viz = {k: v for k, v in visualizations.items() if k not in shap_keys}
        shap_viz = {k: v for k, v in visualizations.items() if k in shap_keys}
        
        # Add non-SHAP visualizations first
        for viz_name, viz_file in other_viz.items():
            if viz_file:
                files_to_process = viz_file if isinstance(viz_file, list) else [viz_file]
                
                for idx, single_file in enumerate(files_to_process):
                    if not isinstance(single_file, str):
                        continue
                    viz_path = os.path.join(reports_dir, single_file)
                    if os.path.exists(viz_path):
                        pdf.set_font("Arial", 'B', size=12)
                        title = viz_name.replace('_', ' ').title()
                        if len(files_to_process) > 1:
                            title = f"{title} - Sample {idx + 1}"
                        pdf.cell(0, 8, txt=title, ln=1)
                        try:
                            pdf.image(viz_path, x=10, w=190)
                            pdf.ln(5)
                        except Exception as e:
                            pdf.set_font("Arial", size=10)
                            pdf.cell(0, 6, txt=f"Error loading image: {e}", ln=1)
        
        # === SHAP EXPLAINABILITY ANALYSIS SECTION ===
        if shap_viz.get('shap_samples'):
            pdf.add_page()
            pdf.set_font("Arial", 'B', size=16)
            pdf.cell(0, 10, txt="SHAP Explainability Analysis", ln=1)
            pdf.set_font("Arial", size=11)
            pdf.multi_cell(0, 6, txt=(
                "SHAP (SHapley Additive exPlanations) assigns each pixel a signed attribution value. "
                "Red regions contribute positively toward the predicted class; blue regions push away from it."
            ))
            pdf.ln(5)
            
            shap_files = shap_viz['shap_samples']
            files_to_process = shap_files if isinstance(shap_files, list) else [shap_files]
            for idx, single_file in enumerate(files_to_process):
                if not isinstance(single_file, str):
                    continue
                viz_path = os.path.join(reports_dir, single_file)
                if os.path.exists(viz_path):
                    pdf.set_font("Arial", 'B', size=12)
                    pdf.cell(0, 8, txt=f"SHAP Sample {idx + 1}", ln=1)
                    try:
                        pdf.image(viz_path, x=10, w=190)
                        pdf.ln(5)
                    except Exception as e:
                        pdf.set_font("Arial", size=10)
                        pdf.cell(0, 6, txt=f"Error loading image: {e}", ln=1)
    
    # === RECOMMENDATIONS ===
    pdf.add_page()
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(0, 10, txt="Recommendations", ln=1)
    pdf.set_font("Arial", size=11)
    
    recommendations = trust_safety.get('recommendations', [])
    for i, rec in enumerate(recommendations, 1):
        pdf.multi_cell(0, 6, txt=f"{i}. {rec}")
        pdf.ln(2)
    
    pdf.output(output_path)


def evaluate_model(model_path, dataset_path):
    """
    Comprehensive model evaluation with real inference.
    
    Loads the actual model and dataset, runs real predictions,
    and computes genuine metrics.
    """
    # Ensure reports directory exists
    reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    # -----------------------------------------------------------------------
    # 1. Load Model
    # -----------------------------------------------------------------------
    print(f"[evaluator] Loading model from: {model_path}")
    model_wrapper = load_model(model_path)
    print(f"[evaluator] Model loaded successfully (framework: {model_wrapper.framework})")

    # -----------------------------------------------------------------------
    # 2. Load Dataset
    # -----------------------------------------------------------------------
    print(f"[evaluator] Loading dataset from: {dataset_path}")
    images, labels, class_names = load_dataset(dataset_path, target_size=model_wrapper.input_size)
    print(f"[evaluator] Loaded {len(images)} images, "
          f"labels={'yes' if labels else 'no'}, "
          f"classes={class_names}")

    if not images:
        raise ValueError("No images found in the uploaded dataset. "
                         "Supported formats: .png, .jpg, .jpeg, .bmp, .tiff, .zip")

    # -----------------------------------------------------------------------
    # 3. Run Inference
    # -----------------------------------------------------------------------
    print(f"[evaluator] Running inference on {len(images)} images...")
    predicted_classes, probabilities = model_wrapper.predict(images)
    confidences = probabilities.max(axis=1)
    print(f"[evaluator] Inference complete. "
          f"Predicted classes: {np.unique(predicted_classes, return_counts=True)}")

    # -----------------------------------------------------------------------
    # 4. Determine evaluation mode & compute metrics
    # -----------------------------------------------------------------------
    has_labels = labels is not None and len(labels) == len(images)
    evaluation_mode = 'full' if has_labels else 'inference_only'

    if has_labels:
        y_true = np.array(labels)
        performance_metrics = calculate_comprehensive_metrics(
            y_true, predicted_classes, probabilities
        )
    else:
        performance_metrics = calculate_inference_metrics(predicted_classes, probabilities)

    # -----------------------------------------------------------------------
    # 5. Bias metrics from actual predictions
    # -----------------------------------------------------------------------
    bias_metrics = compute_bias_metrics_from_predictions(predicted_classes, probabilities)

    # -----------------------------------------------------------------------
    # 6. Robustness score from actual perturbation testing
    # -----------------------------------------------------------------------
    print("[evaluator] Computing robustness score...")
    robustness_score = calculate_robustness_score(model_wrapper, images)
    print(f"[evaluator] Robustness score: {robustness_score:.3f}")

    # -----------------------------------------------------------------------
    # 7. Explainability consistency
    # -----------------------------------------------------------------------
    print("[evaluator] Computing explainability consistency...")
    explainability = calculate_explainability_consistency(model_wrapper, images)
    print(f"[evaluator] Explainability consistency: {explainability:.3f}")

    # -----------------------------------------------------------------------
    # 8. Trust & Safety score
    # -----------------------------------------------------------------------
    trust_evaluator = TrustSafetyEvaluator()

    if has_labels:
        trust_safety_results = trust_evaluator.calculate_trust_safety_score(
            predictions=predicted_classes,
            y=np.array(labels),
            confidences=confidences,
            bias_metrics=bias_metrics
        )
    else:
        trust_safety_results = trust_evaluator.calculate_trust_safety_score(
            predictions=predicted_classes,
            y=predicted_classes,  # self-comparison as proxy
            confidences=confidences,
            bias_metrics=bias_metrics
        )

    # -----------------------------------------------------------------------
    # 9. Generate visualizations
    # -----------------------------------------------------------------------
    visualizations = {}
    ts = int(time.time())

    if has_labels:
        # Confusion Matrix
        cm_path = os.path.join(reports_dir, f"confusion_matrix_{ts}.png")
        visualizations['confusion_matrix'] = generate_confusion_matrix_plot(
            np.array(labels), predicted_classes, cm_path, class_names
        )

        # ROC Curve (binary only)
        if len(np.unique(labels)) == 2:
            roc_path = os.path.join(reports_dir, f"roc_curve_{ts}.png")
            roc_file, auc_score = generate_roc_curve_plot(
                np.array(labels), probabilities[:, 1], roc_path
            )
            if roc_file:
                visualizations['roc_curve'] = roc_file
                if auc_score:
                    performance_metrics['auc_roc'] = auc_score

    # Confidence Distribution (always)
    conf_path = os.path.join(reports_dir, f"confidence_dist_{ts}.png")
    visualizations['calibration_curve'] = generate_confidence_distribution_plot(
        confidences, conf_path
    )

    # Prediction Distribution (always)
    pred_dist_path = os.path.join(reports_dir, f"pred_distribution_{ts}.png")
    visualizations['prediction_distribution'] = generate_prediction_distribution_plot(
        predicted_classes, pred_dist_path, class_names
    )

    # Metrics Summary
    summary_metrics = {}
    if has_labels:
        summary_metrics = {
            'Accuracy': performance_metrics['accuracy'],
            'Precision': performance_metrics['precision'],
            'Recall': performance_metrics['recall'],
            'F1-Score': performance_metrics['f1_score']
        }
    else:
        summary_metrics = {
            'Mean Conf.': performance_metrics['mean_confidence'],
            'Min Conf.': performance_metrics['min_confidence'],
            'Max Conf.': performance_metrics['max_confidence'],
            'Diversity': performance_metrics['prediction_diversity'],
        }
    metrics_path = os.path.join(reports_dir, f"metrics_summary_{ts}.png")
    visualizations['metrics_summary'] = generate_metrics_summary_plot(
        summary_metrics, metrics_path
    )

    # Grad-CAM visualizations (using real model for PyTorch)
    print("[evaluator] Generating Grad-CAM visualizations...")
    gradcam_results = generate_gradcam_for_evaluation(
        model_wrapper, images, reports_dir,
        num_samples=3, dataset_path=dataset_path, class_names=class_names
    )
    visualizations['gradcam_samples'] = [r['file'] for r in gradcam_results]
    visualizations['gradcam_predictions'] = gradcam_results

    # SHAP explainability visualizations
    print("[evaluator] Generating SHAP visualizations...")
    shap_results = generate_shap_for_evaluation(
        model_wrapper, images, reports_dir,
        num_samples=3, dataset_path=dataset_path, class_names=class_names
    )
    visualizations['shap_samples'] = [r['file'] for r in shap_results]
    visualizations['shap_predictions'] = shap_results

    # -----------------------------------------------------------------------
    # 10. Deployment readiness score
    # -----------------------------------------------------------------------
    if has_labels:
        deployment_score = int(
            performance_metrics['accuracy'] * 30 +
            performance_metrics['f1_score'] * 20 +
            trust_safety_results['overall_score'] * 30 +
            robustness_score * 10 +
            explainability * 10
        )
    else:
        # Inference-only scoring (no accuracy/F1 available)
        # Weight: confidence quality 25, diversity 15, trust 30, robustness 20, explainability 10
        conf_quality = performance_metrics['mean_confidence']
        # Penalise overconfidence (>0.98 is suspicious)
        if conf_quality > 0.98:
            conf_quality = conf_quality * 0.85
        diversity = performance_metrics['prediction_diversity']

        deployment_score = int(
            conf_quality * 25 +
            diversity * 15 +
            trust_safety_results['overall_score'] * 30 +
            robustness_score * 20 +
            explainability * 10
        )

    deployment_score = max(0, min(100, deployment_score))

    # -----------------------------------------------------------------------
    # 11. Compile results
    # -----------------------------------------------------------------------
    results = {
        "deployment_readiness_score": deployment_score,
        "evaluation_mode": evaluation_mode,
        "trust_safety": trust_safety_results,
        "performance_metrics": performance_metrics,
        "bias_metrics": bias_metrics,
        "robustness_score": round(robustness_score, 3),
        "explainability_consistency": round(explainability, 3),
        "visualizations": visualizations,
        "num_images": len(images),
        "num_classes_predicted": len(np.unique(predicted_classes)),
    }

    # Generate PDF report
    filename = f"report_{ts}.pdf"
    file_path = os.path.join(reports_dir, filename)
    generate_report(results, file_path, visualizations)

    results["report_url"] = f"http://localhost:8000/reports/{filename}"

    print(f"[evaluator] Evaluation complete. Deployment score: {deployment_score}/100")
    return sanitize_for_json(results)
