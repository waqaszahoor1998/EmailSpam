"""
Quick Model Performance Evaluation

This script provides a fast and comprehensive evaluation of the trained
spam classification model. It loads the model, tests it on the dataset,
and displays key performance metrics in an easy-to-read format.

Features:
    - Loads the best trained model (Random Forest, 94.6% accuracy)
    - Tests on 20% of the dataset (921 emails)
    - Calculates key performance metrics
    - Shows confusion matrix analysis
    - Provides performance interpretation

Usage:
    python3 quick_eval.py

Output:
    - Accuracy, Precision, Recall, F1-Score
    - Confusion matrix with detailed breakdown
    - Error analysis (false positives/negatives)
    - Performance grade and interpretation
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def quick_evaluation():
    """
    Perform a quick but comprehensive evaluation of the spam classification model
    
    This function:
    1. Loads the trained model and dataset
    2. Splits data into train/test sets (same as training)
    3. Makes predictions on test set
    4. Calculates key performance metrics
    5. Analyzes confusion matrix
    6. Provides performance interpretation
    
    Returns:
        dict: Performance metrics and confusion matrix
        None: If model or data files are not found
    """
    print("QUICK MODEL EVALUATION")
    print("=" * 40)
    
    try:
        # Load model
        model_data = joblib.load('/Users/m.w.zahoor/Desktop/email spam/spam_model.pkl')
        print(f"Model: {model_data['model_name']}")
        
        # Load data
        df = pd.read_csv('/Users/m.w.zahoor/Desktop/email spam/spambase_processed.csv')
        print(f"Dataset: {df.shape}")
        
        # Prepare data
        X = df.drop('label', axis=1)
        y = df['label']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Make predictions
        model = model_data['model']
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\nPERFORMANCE METRICS:")
        print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.1f}%)")
        print(f"Precision: {precision:.4f} ({precision*100:.1f}%)")
        print(f"Recall:    {recall:.4f} ({recall*100:.1f}%)")
        print(f"F1-Score:  {f1:.4f} ({f1*100:.1f}%)")
        
        print(f"\nCONFUSION MATRIX:")
        print(f"                 Predicted")
        print(f"                 Ham  Spam")
        print(f"Actual Ham    {tn:4d}  {fp:4d}")
        print(f"       Spam   {fn:4d}  {tp:4d}")
        
        print(f"\nDETAILED ANALYSIS:")
        print(f"Correctly classified: {tn + tp}")
        print(f"Misclassified: {fp + fn}")
        print(f"Spam missed (False Negatives): {fn}")
        print(f"Ham flagged as spam (False Positives): {fp}")
        
        # Performance interpretation
        print(f"\nPERFORMANCE INTERPRETATION:")
        if accuracy >= 0.95:
            print("EXCELLENT: Model performs exceptionally well!")
        elif accuracy >= 0.90:
            print("VERY GOOD: Model performs very well!")
        elif accuracy >= 0.85:
            print("GOOD: Model performs well!")
        elif accuracy >= 0.80:
            print("FAIR: Model performs adequately!")
        else:
            print("NEEDS IMPROVEMENT: Model needs better training!")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure you have trained the model first!")
        return None

if __name__ == "__main__":
    quick_evaluation()
