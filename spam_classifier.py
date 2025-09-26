"""
Email Spam Classification System
===============================

This script implements a comprehensive email spam classification system using
multiple machine learning algorithms. It includes data preprocessing, feature
extraction, model training, and evaluation.

Author: AI Assistant
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import re
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class EmailSpamClassifier:
    """
    A comprehensive email spam classification system.
    """
    
    def __init__(self):
        self.vectorizer = None
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """
        Preprocess email text by cleaning, tokenizing, and stemming.
        
        Args:
            text (str): Raw email text
            
        Returns:
            str: Preprocessed text
        """
        if pd.isna(text):
            return ""
            
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and stem
        tokens = [self.stemmer.stem(word) for word in tokens 
                 if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)
    
    def load_data(self, file_path):
        """
        Load email dataset from CSV file.
        
        Args:
            file_path (str): Path to the dataset file
        """
        try:
            self.data = pd.read_csv(file_path)
            print(f"Dataset loaded successfully. Shape: {self.data.shape}")
            print(f"Columns: {self.data.columns.tolist()}")
            return True
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return False
    
    def explore_data(self):
        """
        Perform exploratory data analysis on the dataset.
        """
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic info
        print(f"Dataset shape: {self.data.shape}")
        print(f"Missing values:\n{self.data.isnull().sum()}")
        
        # Class distribution
        if 'label' in self.data.columns:
            class_counts = self.data['label'].value_counts()
            print(f"\nClass distribution:\n{class_counts}")
            print(f"Spam percentage: {class_counts.get(1, 0) / len(self.data) * 100:.2f}%")
        
        # Text length analysis
        if 'text' in self.data.columns:
            self.data['text_length'] = self.data['text'].str.len()
            print(f"\nText length statistics:")
            print(self.data['text_length'].describe())
    
    def prepare_data(self, text_col='text', label_col='label'):
        """
        Prepare data for training by preprocessing text and splitting features/labels.
        
        Args:
            text_col (str): Name of the text column
            label_col (str): Name of the label column
        """
        print("\n" + "="*50)
        print("DATA PREPARATION")
        print("="*50)
        
        # Preprocess text
        print("Preprocessing text data...")
        self.data['processed_text'] = self.data[text_col].apply(self.preprocess_text)
        
        # Remove empty texts
        self.data = self.data[self.data['processed_text'].str.len() > 0]
        
        # Prepare features and labels
        self.X = self.data['processed_text']
        self.y = self.data[label_col]
        
        print(f"Final dataset shape: {self.data.shape}")
        print(f"Class distribution after preprocessing:\n{self.y.value_counts()}")
    
    def extract_features(self, max_features=5000, ngram_range=(1, 2)):
        """
        Extract features using TF-IDF vectorization.
        
        Args:
            max_features (int): Maximum number of features
            ngram_range (tuple): Range of n-grams to consider
        """
        print("\n" + "="*50)
        print("FEATURE EXTRACTION")
        print("="*50)
        
        # TF-IDF Vectorization
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95
        )
        
        print("Extracting TF-IDF features...")
        self.X_vectorized = self.vectorizer.fit_transform(self.X)
        
        print(f"Feature matrix shape: {self.X_vectorized.shape}")
        print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
    
    def split_data(self, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets.
        
        Args:
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
        """
        print("\n" + "="*50)
        print("DATA SPLITTING")
        print("="*50)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_vectorized, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        print(f"Training set class distribution:\n{pd.Series(self.y_train).value_counts()}")
        print(f"Test set class distribution:\n{pd.Series(self.y_test).value_counts()}")
    
    def train_models(self):
        """
        Train multiple machine learning models.
        """
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Define models
        models = {
            'Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'SVM': SVC(random_state=42, probability=True),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
        }
        
        # Train and evaluate each model
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            auc_score = roc_auc_score(self.y_test, y_pred_proba) if y_pred_proba is not None else None
            
            # Store model and results
            self.models[name] = {
                'model': model,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, AUC: {auc_score:.4f}" if auc_score else f"{name} - Accuracy: {accuracy:.4f}")
            
            # Update best model
            if accuracy > self.best_score:
                self.best_score = accuracy
                self.best_model = name
    
    def evaluate_models(self):
        """
        Evaluate all trained models with detailed metrics.
        """
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        for name, model_info in self.models.items():
            print(f"\n{name} Performance:")
            print("-" * 30)
            
            # Classification report
            print(classification_report(self.y_test, model_info['predictions']))
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test, model_info['predictions'])
            print(f"Confusion Matrix:\n{cm}")
            
            # Additional metrics
            tn, fp, fn, tp = cm.ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
    
    def plot_results(self):
        """
        Create visualizations for model comparison and analysis.
        """
        print("\n" + "="*50)
        print("CREATING VISUALIZATIONS")
        print("="*50)
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Model Accuracy Comparison
        model_names = list(self.models.keys())
        accuracies = [self.models[name]['accuracy'] for name in model_names]
        
        axes[0, 0].bar(model_names, accuracies, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(accuracies):
            axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # 2. ROC Curves
        for name, model_info in self.models.items():
            if model_info['probabilities'] is not None:
                fpr, tpr, _ = roc_curve(self.y_test, model_info['probabilities'])
                auc_score = model_info['auc_score']
                axes[0, 1].plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
        
        axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC Curves', fontsize=14, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Confusion Matrix for Best Model
        best_model_info = self.models[self.best_model]
        cm = confusion_matrix(self.y_test, best_model_info['predictions'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
        axes[1, 0].set_title(f'Confusion Matrix - {self.best_model}', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        
        # 4. Feature Importance (for Random Forest)
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']['model']
            feature_importance = rf_model.feature_importances_
            
            # Get top 20 features
            top_indices = np.argsort(feature_importance)[-20:]
            top_features = [self.vectorizer.get_feature_names_out()[i] for i in top_indices]
            top_importance = feature_importance[top_indices]
            
            axes[1, 1].barh(range(len(top_features)), top_importance, color='lightcoral', alpha=0.7)
            axes[1, 1].set_yticks(range(len(top_features)))
            axes[1, 1].set_yticklabels(top_features)
            axes[1, 1].set_xlabel('Feature Importance')
            axes[1, 1].set_title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('/Users/m.w.zahoor/Desktop/email spam/spam_classification_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualizations saved as 'spam_classification_results.png'")
    
    def save_model(self, filepath='/Users/m.w.zahoor/Desktop/email spam/best_spam_model.pkl'):
        """
        Save the best performing model and vectorizer.
        
        Args:
            filepath (str): Path to save the model
        """
        import joblib
        
        best_model_info = self.models[self.best_model]
        model_data = {
            'model': best_model_info['model'],
            'vectorizer': self.vectorizer,
            'model_name': self.best_model,
            'accuracy': self.best_score
        }
        
        joblib.dump(model_data, filepath)
        print(f"\nBest model ({self.best_model}) saved to {filepath}")
    
    def predict_spam(self, email_text):
        """
        Predict if an email is spam or not.
        
        Args:
            email_text (str): Email text to classify
            
        Returns:
            dict: Prediction results
        """
        if self.best_model is None:
            print("No model trained yet!")
            return None
        
        # Preprocess the text
        processed_text = self.preprocess_text(email_text)
        
        # Vectorize
        text_vectorized = self.vectorizer.transform([processed_text])
        
        # Make prediction
        best_model_info = self.models[self.best_model]
        prediction = best_model_info['model'].predict(text_vectorized)[0]
        probability = best_model_info['model'].predict_proba(text_vectorized)[0]
        
        result = {
            'is_spam': bool(prediction),
            'spam_probability': probability[1],
            'ham_probability': probability[0],
            'confidence': max(probability)
        }
        
        return result

def main():
    """
    Main function to run the email spam classification pipeline.
    """
    print("Email Spam Classification System")
    print("=" * 50)
    
    # Initialize classifier
    classifier = EmailSpamClassifier()
    
    # For demonstration, we'll create a sample dataset
    # In practice, you would load your actual dataset here
    print("Creating sample dataset for demonstration...")
    
    # Sample spam and ham emails
    sample_emails = [
        # Spam emails
        ("Congratulations! You've won $1000! Click here to claim your prize!", 1),
        ("URGENT: Your account will be closed. Verify your information now!", 1),
        ("Free money! No strings attached. Reply with your bank details.", 1),
        ("You've been selected for a special offer. Limited time only!", 1),
        ("Make money fast! Work from home and earn $5000 per week!", 1),
        ("Your computer has a virus. Download our antivirus software now!", 1),
        ("You've won a free iPhone! Click the link to claim it.", 1),
        ("Act now! 50% off all products. Limited time offer!", 1),
        ("You have unclaimed money waiting. Click here to claim it.", 1),
        ("Free gift card! Just provide your email and phone number.", 1),
        
        # Ham emails
        ("Hi John, thanks for the meeting yesterday. Let's schedule a follow-up.", 0),
        ("The project deadline has been extended to next Friday.", 0),
        ("Please find attached the quarterly report for your review.", 0),
        ("Meeting reminder: Team standup at 9 AM tomorrow.", 0),
        ("Thanks for your help with the presentation. It went well!", 0),
        ("Can you please review the code changes I made?", 0),
        ("The client meeting has been rescheduled to next week.", 0),
        ("Please update your timesheet by end of day Friday.", 0),
        ("Great job on the project! The client was very satisfied.", 0),
        ("Don't forget about the team lunch this Friday at 12 PM.", 0),
        ("The new software update is available for download.", 0),
        ("Please submit your expense report by the end of the month.", 0),
        ("The conference call is scheduled for 2 PM today.", 0),
        ("Thanks for your feedback on the proposal.", 0),
        ("The training session has been moved to next Tuesday.", 0),
        ("Please confirm your attendance for the company event.", 0),
        ("The quarterly review meeting is next Monday at 10 AM.", 0),
        ("Thanks for your hard work on this project.", 0),
        ("The new employee orientation is scheduled for next week.", 0),
        ("Please review the attached document and provide feedback.", 0)
    ]
    
    # Create DataFrame
    classifier.data = pd.DataFrame(sample_emails, columns=['text', 'label'])
    
    # Run the complete pipeline
    classifier.explore_data()
    classifier.prepare_data()
    classifier.extract_features()
    classifier.split_data()
    classifier.train_models()
    classifier.evaluate_models()
    classifier.plot_results()
    classifier.save_model()
    
    # Test prediction
    print("\n" + "="*50)
    print("TESTING PREDICTIONS")
    print("="*50)
    
    test_emails = [
        "Congratulations! You've won a free vacation! Click here now!",
        "Hi, can we schedule a meeting for tomorrow?",
        "URGENT: Your account will be suspended. Verify now!",
        "Thanks for the great work on the project."
    ]
    
    for email in test_emails:
        result = classifier.predict_spam(email)
        print(f"\nEmail: {email}")
        print(f"Prediction: {'SPAM' if result['is_spam'] else 'HAM'}")
        print(f"Spam Probability: {result['spam_probability']:.3f}")
        print(f"Confidence: {result['confidence']:.3f}")

if __name__ == "__main__":
    main()
