"""
Comprehensive Model Performance Evaluation
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import cross_val_score, validation_curve
import warnings
warnings.filterwarnings('ignore')

def load_model_and_data():
    """
    Load the trained model and test data
    """
    print("📊 LOADING MODEL AND DATA")
    print("=" * 50)
    
    try:
        # Load the best model
        model_data = joblib.load('/Users/m.w.zahoor/Desktop/email spam/spam_model.pkl')
        print(f"✅ Model loaded: {model_data['model_name']}")
        print(f"📈 Training accuracy: {model_data['accuracy']:.4f}")
        
        # Load the processed dataset
        df = pd.read_csv('/Users/m.w.zahoor/Desktop/email spam/spambase_processed.csv')
        print(f"✅ Dataset loaded: {df.shape}")
        
        return model_data, df
        
    except FileNotFoundError as e:
        print(f"❌ Error loading files: {e}")
        return None, None

def basic_metrics_evaluation(model, X_test, y_test):
    """
    Calculate basic performance metrics
    """
    print("\n📊 BASIC PERFORMANCE METRICS")
    print("=" * 50)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"🎯 Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"🎯 Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"🎯 Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"🎯 F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"🎯 AUC-ROC:   {auc:.4f} ({auc*100:.2f}%)")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

def confusion_matrix_analysis(y_test, y_pred):
    """
    Detailed confusion matrix analysis
    """
    print("\n🔍 CONFUSION MATRIX ANALYSIS")
    print("=" * 50)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"Confusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Ham  Spam")
    print(f"Actual Ham    {tn:4d}  {fp:4d}")
    print(f"       Spam   {fn:4d}  {tp:4d}")
    print()
    
    # Calculate additional metrics
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    print(f"📈 True Negatives (Ham correctly classified):  {tn}")
    print(f"📈 True Positives (Spam correctly classified): {tp}")
    print(f"📈 False Negatives (Spam missed):              {fn}")
    print(f"📈 False Positives (Ham misclassified as spam): {fp}")
    print()
    print(f"🎯 Specificity (True Negative Rate): {specificity:.4f}")
    print(f"🎯 Sensitivity (True Positive Rate): {sensitivity:.4f}")
    print(f"🎯 False Positive Rate:              {false_positive_rate:.4f}")
    print(f"🎯 False Negative Rate:              {false_negative_rate:.4f}")
    
    return cm

def classification_report_detailed(y_test, y_pred):
    """
    Detailed classification report
    """
    print("\n📋 DETAILED CLASSIFICATION REPORT")
    print("=" * 50)
    
    report = classification_report(y_test, y_pred, target_names=['Ham', 'Spam'])
    print(report)

def roc_curve_analysis(y_test, y_pred_proba):
    """
    ROC curve and AUC analysis
    """
    print("\n📈 ROC CURVE ANALYSIS")
    print("=" * 50)
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"🎯 AUC-ROC Score: {auc:.4f}")
    
    # Find optimal threshold
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    optimal_tpr = tpr[optimal_idx]
    optimal_fpr = fpr[optimal_idx]
    
    print(f"🎯 Optimal Threshold: {optimal_threshold:.4f}")
    print(f"🎯 Optimal TPR: {optimal_tpr:.4f}")
    print(f"🎯 Optimal FPR: {optimal_fpr:.4f}")
    
    return fpr, tpr, auc, optimal_threshold

def precision_recall_analysis(y_test, y_pred_proba):
    """
    Precision-Recall curve analysis
    """
    print("\n📊 PRECISION-RECALL ANALYSIS")
    print("=" * 50)
    
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    avg_precision = average_precision_score(y_test, y_pred_proba)
    
    print(f"🎯 Average Precision: {avg_precision:.4f}")
    
    # Find optimal threshold for precision-recall
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_precision = precision[optimal_idx]
    optimal_recall = recall[optimal_idx]
    optimal_f1 = f1_scores[optimal_idx]
    
    print(f"🎯 Optimal F1 Threshold: {optimal_threshold:.4f}")
    print(f"🎯 Optimal Precision: {optimal_precision:.4f}")
    print(f"🎯 Optimal Recall: {optimal_recall:.4f}")
    print(f"🎯 Optimal F1-Score: {optimal_f1:.4f}")
    
    return precision, recall, avg_precision

def create_evaluation_plots(y_test, y_pred, y_pred_proba, fpr, tpr, auc, precision, recall, avg_precision):
    """
    Create comprehensive evaluation plots
    """
    print("\n📊 CREATING EVALUATION PLOTS")
    print("=" * 50)
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Predicted')
    axes[0, 0].set_ylabel('Actual')
    
    # 2. ROC Curve
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc:.3f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve', fontsize=14, fontweight='bold')
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Precision-Recall Curve
    axes[0, 2].plot(recall, precision, color='darkorange', lw=2, label=f'PR Curve (AP = {avg_precision:.3f})')
    axes[0, 2].set_xlim([0.0, 1.0])
    axes[0, 2].set_ylim([0.0, 1.05])
    axes[0, 2].set_xlabel('Recall')
    axes[0, 2].set_ylabel('Precision')
    axes[0, 2].set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    axes[0, 2].legend(loc="lower left")
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Prediction Distribution
    axes[1, 0].hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, label='Ham', color='blue')
    axes[1, 0].hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, label='Spam', color='red')
    axes[1, 0].set_xlabel('Predicted Probability')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Prediction Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Metrics Comparison
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    values = [
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred),
        recall_score(y_test, y_pred),
        f1_score(y_test, y_pred),
        auc
    ]
    
    bars = axes[1, 1].bar(metrics, values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum'])
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].set_title('Performance Metrics', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                       f'{value:.3f}', ha='center', va='bottom')
    
    # 6. Threshold Analysis
    thresholds = np.linspace(0, 1, 100)
    accuracies = []
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        accuracies.append(accuracy_score(y_test, y_pred_thresh))
    
    axes[1, 2].plot(thresholds, accuracies, color='purple', lw=2)
    axes[1, 2].set_xlabel('Threshold')
    axes[1, 2].set_ylabel('Accuracy')
    axes[1, 2].set_title('Accuracy vs Threshold', fontsize=14, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/Users/m.w.zahoor/Desktop/email spam/model_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Evaluation plots saved as 'model_evaluation.png'")

def cross_validation_analysis(model, X, y):
    """
    Cross-validation analysis
    """
    print("\n🔄 CROSS-VALIDATION ANALYSIS")
    print("=" * 50)
    
    # Perform 5-fold cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    
    print(f"🎯 5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"🎯 Individual CV scores: {cv_scores}")
    
    # Additional CV metrics
    cv_precision = cross_val_score(model, X, y, cv=5, scoring='precision')
    cv_recall = cross_val_score(model, X, y, cv=5, scoring='recall')
    cv_f1 = cross_val_score(model, X, y, cv=5, scoring='f1')
    
    print(f"🎯 CV Precision: {cv_precision.mean():.4f} (+/- {cv_precision.std() * 2:.4f})")
    print(f"🎯 CV Recall: {cv_recall.mean():.4f} (+/- {cv_recall.std() * 2:.4f})")
    print(f"🎯 CV F1-Score: {cv_f1.mean():.4f} (+/- {cv_f1.std() * 2:.4f})")
    
    return cv_scores

def model_interpretation(model, feature_names):
    """
    Model interpretation and feature importance
    """
    print("\n🔍 MODEL INTERPRETATION")
    print("=" * 50)
    
    if hasattr(model, 'feature_importances_'):
        # Random Forest feature importance
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        print("🎯 Top 20 Most Important Features:")
        for i in range(min(20, len(importances))):
            idx = indices[i]
            print(f"{i+1:2d}. {feature_names[idx]:30s} {importances[idx]:.4f}")
    
    elif hasattr(model, 'coef_'):
        # Logistic Regression coefficients
        coef = model.coef_[0]
        indices = np.argsort(np.abs(coef))[::-1]
        
        print("🎯 Top 20 Most Important Features (by coefficient magnitude):")
        for i in range(min(20, len(coef))):
            idx = indices[i]
            print(f"{i+1:2d}. {feature_names[idx]:30s} {coef[idx]:.4f}")

def main():
    """
    Main evaluation function
    """
    print("🎯 COMPREHENSIVE MODEL EVALUATION")
    print("=" * 60)
    
    # Load model and data
    model_data, df = load_model_and_data()
    if model_data is None or df is None:
        return
    
    # Prepare data
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Split data (same as training)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = model_data['model']
    
    # Basic metrics
    metrics = basic_metrics_evaluation(model, X_test, y_test)
    
    # Confusion matrix analysis
    cm = confusion_matrix_analysis(y_test, metrics['predictions'])
    
    # Detailed classification report
    classification_report_detailed(y_test, metrics['predictions'])
    
    # ROC curve analysis
    fpr, tpr, auc, optimal_threshold = roc_curve_analysis(y_test, metrics['probabilities'])
    
    # Precision-recall analysis
    precision, recall, avg_precision = precision_recall_analysis(y_test, metrics['probabilities'])
    
    # Create evaluation plots
    create_evaluation_plots(y_test, metrics['predictions'], metrics['probabilities'], 
                           fpr, tpr, auc, precision, recall, avg_precision)
    
    # Cross-validation analysis
    cv_scores = cross_validation_analysis(model, X, y)
    
    # Model interpretation
    feature_names = X.columns.tolist()
    model_interpretation(model, feature_names)
    
    # Summary
    print("\n🏆 EVALUATION SUMMARY")
    print("=" * 50)
    print(f"✅ Model: {model_data['model_name']}")
    print(f"✅ Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"✅ Test F1-Score: {metrics['f1_score']:.4f}")
    print(f"✅ Test AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"✅ CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"✅ Optimal Threshold: {optimal_threshold:.4f}")
    print(f"📊 Evaluation plots saved as 'model_evaluation.png'")

if __name__ == "__main__":
    main()
