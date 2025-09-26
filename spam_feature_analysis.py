"""
Feature Extraction and Analysis for Email Spam Classification

This script provides comprehensive feature extraction and analysis capabilities
for email spam classification. It can analyze both the Spambase dataset and
extract features from raw email text.

Features:
    - Analyzes Spambase dataset features (57 pre-extracted features)
    - Extracts features from raw email text
    - Shows feature importance from trained model
    - Creates visualizations of feature analysis
    - Demonstrates text preprocessing pipeline

Usage:
    python3 extract_features.py

Output:
    - Feature importance analysis
    - Feature correlation heatmaps
    - Feature distribution plots
    - Text feature extraction examples
    - feature_analysis.png visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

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

class FeatureExtractor:
    """
    Extract and analyze features from email text
    """
    
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """
        Preprocess email text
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
    
    def extract_text_features(self, email_text):
        """
        Extract features from email text
        """
        features = {}
        
        # Basic text features
        features['text_length'] = len(email_text)
        features['word_count'] = len(email_text.split())
        features['sentence_count'] = len(email_text.split('.'))
        features['avg_word_length'] = np.mean([len(word) for word in email_text.split()]) if email_text.split() else 0
        
        # Character features
        features['uppercase_ratio'] = sum(1 for c in email_text if c.isupper()) / len(email_text) if email_text else 0
        features['digit_ratio'] = sum(1 for c in email_text if c.isdigit()) / len(email_text) if email_text else 0
        features['special_char_ratio'] = sum(1 for c in email_text if not c.isalnum() and not c.isspace()) / len(email_text) if email_text else 0
        
        # Spam indicators
        spam_keywords = [
            'congratulations', 'winner', 'won', 'prize', 'free', 'urgent', 'click here',
            'verify', 'account', 'suspended', 'money', 'earn', 'work from home',
            'no strings attached', 'limited time', 'act now', 'expires', 'claim',
            'inherited', 'lottery', 'gift card', 'special offer', 'virus', 'antivirus'
        ]
        
        email_lower = email_text.lower()
        features['spam_keyword_count'] = sum(1 for keyword in spam_keywords if keyword in email_lower)
        features['spam_keyword_ratio'] = features['spam_keyword_count'] / features['word_count'] if features['word_count'] > 0 else 0
        
        # URL and email features
        features['url_count'] = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', email_text))
        features['email_count'] = len(re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', email_text))
        
        # Exclamation and question marks
        features['exclamation_count'] = email_text.count('!')
        features['question_count'] = email_text.count('?')
        features['exclamation_ratio'] = features['exclamation_count'] / features['word_count'] if features['word_count'] > 0 else 0
        
        return features
    
    def analyze_spambase_features(self, df):
        """
        Analyze features from Spambase dataset
        """
        print("ANALYZING SPAMBASE FEATURES")
        print("=" * 50)
        
        # Get feature columns (exclude label)
        feature_cols = [col for col in df.columns if col != 'label']
        
        print(f"Total features: {len(feature_cols)}")
        print(f"Dataset shape: {df.shape}")
        
        # Basic statistics
        print(f"\nDATASET STATISTICS:")
        print(f"Spam emails: {df['label'].sum()}")
        print(f"Ham emails: {len(df) - df['label'].sum()}")
        print(f"Spam percentage: {df['label'].mean() * 100:.1f}%")
        
        # Feature importance (if model available)
        try:
            model_data = joblib.load('/Users/m.w.zahoor/Desktop/email spam/spam_model.pkl')
            model = model_data['model']
            
            if hasattr(model, 'feature_importances_'):
                print(f"\nTOP 20 MOST IMPORTANT FEATURES:")
                print("-" * 50)
                
                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1]
                
                for i in range(min(20, len(importances))):
                    idx = indices[i]
                    print(f"{i+1:2d}. {feature_cols[idx]:30s} {importances[idx]:.4f}")
                
                return importances, feature_cols
            else:
                print("Model doesn't support feature importance")
                return None, feature_cols
                
        except FileNotFoundError:
            print("Model file not found")
            return None, feature_cols
    
    def create_feature_visualization(self, df, importances=None, feature_names=None):
        """
        Create visualizations for feature analysis
        """
        print("\nCREATING FEATURE VISUALIZATIONS")
        print("=" * 50)
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Class distribution
        class_counts = df['label'].value_counts()
        axes[0, 0].pie(class_counts.values, labels=['Ham', 'Spam'], autopct='%1.1f%%', 
                      colors=['lightblue', 'lightcoral'])
        axes[0, 0].set_title('Email Class Distribution', fontsize=14, fontweight='bold')
        
        # 2. Feature correlation heatmap (sample of features)
        if len(df.columns) > 10:
            # Select a sample of features for correlation
            sample_cols = df.columns[1:11]  # Skip first column if it's an index
            corr_matrix = df[sample_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
            axes[0, 1].set_title('Feature Correlation (Sample)', fontsize=14, fontweight='bold')
        else:
            axes[0, 1].text(0.5, 0.5, 'Not enough features for correlation', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Feature Correlation', fontsize=14, fontweight='bold')
        
        # 3. Feature importance (if available)
        if importances is not None and feature_names is not None:
            # Get top 15 features
            top_indices = np.argsort(importances)[-15:]
            top_features = [feature_names[i] for i in top_indices]
            top_importance = importances[top_indices]
            
            axes[1, 0].barh(range(len(top_features)), top_importance, color='skyblue', alpha=0.7)
            axes[1, 0].set_yticks(range(len(top_features)))
            axes[1, 0].set_yticklabels(top_features)
            axes[1, 0].set_xlabel('Feature Importance')
            axes[1, 0].set_title('Top 15 Most Important Features', fontsize=14, fontweight='bold')
        else:
            axes[1, 0].text(0.5, 0.5, 'Feature importance not available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Feature Importance', fontsize=14, fontweight='bold')
        
        # 4. Feature distribution (sample)
        if len(df.columns) > 1:
            # Select a few features to show distribution
            sample_features = df.columns[1:4]  # Skip label column
            for i, feature in enumerate(sample_features):
                if i < 3:  # Only show first 3 features
                    axes[1, 1].hist(df[feature], alpha=0.7, label=feature, bins=20)
            axes[1, 1].set_xlabel('Feature Value')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].set_title('Feature Distribution (Sample)', fontsize=14, fontweight='bold')
            axes[1, 1].legend()
        else:
            axes[1, 1].text(0.5, 0.5, 'Not enough features for distribution', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Feature Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('/Users/m.w.zahoor/Desktop/email spam/feature_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Feature analysis saved as 'feature_analysis.png'")
    
    def extract_text_features_from_sample(self, sample_texts):
        """
        Extract features from sample text data
        """
        print("\nEXTRACTING FEATURES FROM SAMPLE TEXTS")
        print("=" * 50)
        
        features_list = []
        
        for i, text in enumerate(sample_texts):
            print(f"Processing text {i+1}: {text[:50]}...")
            features = self.extract_text_features(text)
            features['text_id'] = i + 1
            features_list.append(features)
        
        # Create DataFrame
        features_df = pd.DataFrame(features_list)
        
        print(f"\nEXTRACTED FEATURES:")
        print(features_df.to_string(index=False))
        
        return features_df

def main():
    """
    Main function for feature extraction and analysis
    """
    print("FEATURE EXTRACTION AND ANALYSIS")
    print("=" * 60)
    
    # Initialize feature extractor
    extractor = FeatureExtractor()
    
    # Load Spambase dataset
    try:
        df = pd.read_csv('/Users/m.w.zahoor/Desktop/email spam/spambase_processed.csv')
        print(f"Spambase dataset loaded: {df.shape}")
        
        # Analyze Spambase features
        importances, feature_names = extractor.analyze_spambase_features(df)
        
        # Create visualizations
        extractor.create_feature_visualization(df, importances, feature_names)
        
    except FileNotFoundError:
        print("Spambase dataset not found. Using sample texts instead.")
        
        # Sample texts for demonstration
        sample_texts = [
            "Congratulations! You've won $1000! Click here to claim your prize!",
            "Hi, can we schedule a meeting for tomorrow?",
            "URGENT: Your account will be suspended. Verify now!",
            "Thanks for the great work on the project.",
            "Free money! No strings attached. Reply with your bank details."
        ]
        
        # Extract features from sample texts
        features_df = extractor.extract_text_features_from_sample(sample_texts)
        
        # Create visualization for sample data
        extractor.create_feature_visualization(features_df)
    
    print("\nFEATURE EXTRACTION COMPLETE!")
    print("=" * 40)
    print("Generated files:")
    print("- feature_analysis.png (feature visualizations)")

if __name__ == "__main__":
    main()
