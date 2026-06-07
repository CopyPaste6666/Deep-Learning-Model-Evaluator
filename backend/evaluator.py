import os
import time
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
from gradcam import generate_mock_gradcam_visualizations
from shap_explainer import generate_mock_shap_visualizations
from trust_safety import TrustSafetyEvaluator


def generate_confusion_matrix_plot(y_true, y_pred, output_path):
    """Generate and save confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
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


def generate_calibration_plot(y_true, y_pred_proba, output_path, n_bins=10):
    """Generate and save calibration curve (reliability diagram)."""
    try:
        # Get predicted probabilities for positive class
        if len(y_pred_proba.shape) > 1:
            y_scores = y_pred_proba[:, 1]
        else:
            y_scores = y_pred_proba
        
        # Create bins
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        # Calculate empirical probabilities
        empirical_probs = []
        for i in range(n_bins):
            mask = (y_scores >= bin_edges[i]) & (y_scores < bin_edges[i + 1])
            if mask.sum() > 0:
                empirical_probs.append(y_true[mask].mean())
            else:
                empirical_probs.append(0)
        
        # Plot
        plt.figure(figsize=(8, 6))
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
        plt.plot(bin_centers, empirical_probs, 'o-', label='Model Calibration')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Empirical Probability')
        plt.title('Calibration Curve (Reliability Diagram)')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return os.path.basename(output_path)
    except Exception as e:
        print(f"Error generating calibration plot: {e}")
        return None


def generate_metrics_summary_plot(metrics, output_path):
    """Generate a bar chart summarizing key metrics."""
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metric_names, metric_values, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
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
    """Calculate comprehensive evaluation metrics."""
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
            pdf.cell(0, 7, txt=f"{key.replace('_', ' ').title()}: {value:.4f}", ln=1)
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
    Comprehensive model evaluation with Grad-CAM, trust & safety, and advanced metrics.
    """
    # Ensure reports directory exists
    reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    # Generate mock data for demonstration
    # In production, load actual model and dataset
    np.random.seed(42)
    n_samples = 100
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = y_true.copy()
    # Add some errors
    error_indices = np.random.choice(n_samples, size=15, replace=False)
    y_pred[error_indices] = 1 - y_pred[error_indices]
    
    # Generate predicted probabilities
    y_pred_proba = np.zeros((n_samples, 2))
    for i in range(n_samples):
        if y_pred[i] == 1:
            y_pred_proba[i] = [0.3 + np.random.rand() * 0.2, 0.7 + np.random.rand() * 0.3]
        else:
            y_pred_proba[i] = [0.7 + np.random.rand() * 0.3, 0.3 + np.random.rand() * 0.2]
    # Normalize
    y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)
    
    # Calculate comprehensive metrics
    performance_metrics = calculate_comprehensive_metrics(y_true, y_pred, y_pred_proba)
    
    # Calculate bias metrics (mock)
    bias_metrics = {
        "disparate_impact": 0.82,
        "demographic_parity": 0.91,
        "equal_opportunity": 0.87
    }
    
    # Calculate trust & safety score
    trust_evaluator = TrustSafetyEvaluator()
    confidences = y_pred_proba.max(axis=1)
    trust_safety_results = trust_evaluator.calculate_trust_safety_score(
        predictions=y_pred,
        y=y_true,
        confidences=confidences,
        bias_metrics=bias_metrics
    )
    
    # Generate visualizations
    visualizations = {}
    
    # 1. Confusion Matrix
    cm_path = os.path.join(reports_dir, f"confusion_matrix_{int(time.time())}.png")
    visualizations['confusion_matrix'] = generate_confusion_matrix_plot(y_true, y_pred, cm_path)
    
    # 2. ROC Curve
    roc_path = os.path.join(reports_dir, f"roc_curve_{int(time.time())}.png")
    roc_file, auc_score = generate_roc_curve_plot(y_true, y_pred_proba[:, 1], roc_path)
    if roc_file:
        visualizations['roc_curve'] = roc_file
        if auc_score:
            performance_metrics['auc_roc'] = auc_score
    
    # 3. Calibration Plot
    cal_path = os.path.join(reports_dir, f"calibration_{int(time.time())}.png")
    cal_file = generate_calibration_plot(y_true, y_pred_proba, cal_path)
    if cal_file:
        visualizations['calibration_curve'] = cal_file
    
    # 4. Metrics Summary
    summary_metrics = {
        'Accuracy': performance_metrics['accuracy'],
        'Precision': performance_metrics['precision'],
        'Recall': performance_metrics['recall'],
        'F1-Score': performance_metrics['f1_score']
    }
    metrics_path = os.path.join(reports_dir, f"metrics_summary_{int(time.time())}.png")
    visualizations['metrics_summary'] = generate_metrics_summary_plot(summary_metrics, metrics_path)
    
    # 5. Grad-CAM visualizations
    gradcam_results = generate_mock_gradcam_visualizations(reports_dir, num_samples=3, dataset_path=dataset_path)
    # For the PDF report: just the filenames
    visualizations['gradcam_samples'] = [r['file'] for r in gradcam_results]
    # For the frontend: full prediction data
    visualizations['gradcam_predictions'] = gradcam_results
    
    # 6. SHAP explainability visualizations
    shap_results = generate_mock_shap_visualizations(reports_dir, num_samples=3, dataset_path=dataset_path)
    visualizations['shap_samples'] = [r['file'] for r in shap_results]
    visualizations['shap_predictions'] = shap_results
    
    # Calculate deployment readiness score
    deployment_score = int(
        performance_metrics['accuracy'] * 30 +
        performance_metrics['f1_score'] * 20 +
        trust_safety_results['overall_score'] * 30 +
        0.94 * 10 +  # robustness
        0.88 * 10    # explainability
    )
    
    # Compile results
    results = {
        "deployment_readiness_score": deployment_score,
        "trust_safety": trust_safety_results,
        "performance_metrics": performance_metrics,
        "bias_metrics": bias_metrics,
        "robustness_score": 0.94,
        "explainability_consistency": 0.88,
        "visualizations": visualizations
    }
    
    # Generate PDF report
    filename = f"report_{int(time.time())}.pdf"
    file_path = os.path.join(reports_dir, filename)
    generate_report(results, file_path, visualizations)
    
    results["report_url"] = f"http://localhost:8000/reports/{filename}"
    
    return results
