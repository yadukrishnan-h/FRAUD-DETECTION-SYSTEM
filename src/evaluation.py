from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    precision_recall_curve, auc,
    confusion_matrix, roc_auc_score
)
import numpy as np

def evaluate_model(y_true, y_pred_proba, model_name, threshold=0.5):
    """
    Comprehensive evaluation of binary fraud detection model
    """
    # Convert probabilities to binary predictions
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Basic metrics
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    # AUPRC
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_proba)
    auprc = auc(recall_curve, precision_curve)
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    # Confusion Matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    results = {
        'model': model_name,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auprc': auprc,
        'roc_auc': roc_auc,
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
        'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0
    }
    
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"AUPRC:     {auprc:.4f}")
    
    return results
