# Email Spam Classification System

A comprehensive machine learning system for classifying emails as spam or legitimate (ham) using advanced text preprocessing techniques and multiple algorithms.

## Features

- **High Accuracy**: 94.6% accuracy on real-world email data
- **Multiple Interfaces**: Command line, web interface, and API
- **Real-time Detection**: Instant spam classification with confidence scores
- **Feature Analysis**: Comprehensive feature extraction and importance analysis
- **Model Evaluation**: Detailed performance metrics and visualizations
- **Spam Keyword Detection**: Shows specific spam indicators found

## Performance

| Metric | Score | Description |
|--------|-------|-------------|
| **Accuracy** | 94.6% | Overall correctness |
| **Precision** | 94.8% | Low false positive rate |
| **Recall** | 91.2% | Catches 91.2% of spam emails |
| **F1-Score** | 93.0% | Balanced precision-recall |
| **AUC-ROC** | 98.3% | Excellent discrimination |

## Quick Start

### Prerequisites

- Python 3.7+
- Virtual environment (recommended)

### Installation

1. **Navigate to project directory**
   ```bash
   cd "/Users/m.w.zahoor/Desktop/email spam"
   ```

2. **Create and activate virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data (automatic on first run)**
   ```python
   import nltk
   nltk.download('punkt_tab')
   nltk.download('punkt')
   nltk.download('stopwords')
   ```

## Usage

### 1. Demo Script (Recommended for beginners)

Test the system with sample emails:

```bash
python3 spam_demo.py
```

**What it does:**
- Tests 6 sample emails (3 spam, 3 ham)
- Shows spam keywords detected
- Displays confidence scores
- Perfect for understanding how the system works

### 2. Web Interface (User-friendly)

Launch the web application:

```bash
python3 spam_web_app.py
```

Then open your browser and go to: **http://localhost:8080**

**Features:**
- Paste any email text
- Get instant spam/ham classification
- See specific spam keywords found
- Visual confidence indicators

### 3. Model Evaluation

#### Quick Evaluation
```bash
python3 spam_evaluation.py
```

#### Comprehensive Analysis
```bash
python3 spam_model_analysis.py
```

**What you get:**
- Performance metrics
- Confusion matrix
- ROC curves
- Feature importance
- Cross-validation scores

### 4. Feature Analysis

Analyze and extract features from email data:

```bash
python3 spam_feature_analysis.py
```

**Features analyzed:**
- Text length and word count
- Spam keyword detection
- Character frequency analysis
- URL and email detection
- Statistical features

## Project Structure

```
email spam/
├── Core Application
│   ├── spam_classifier.py          # Main classifier class
│   ├── spam_demo.py                # Demo script
│   └── spam_web_app.py             # Web interface
│
├── Evaluation Tools
│   ├── spam_model_analysis.py      # Comprehensive evaluation
│   └── spam_evaluation.py          # Quick performance check
│
├── Feature Analysis
│   └── spam_feature_analysis.py    # Feature extraction
│
├── Data & Models
│   ├── spam_model.pkl              # Trained model (94.6% accuracy)
│   ├── spambase_processed.csv      # Dataset (4,601 emails)
│   └── spambase_results.png        # Performance charts
│
├── Documentation
│   ├── README.md                   # This file
│   └── requirements.txt            # Dependencies
│
└── Utilities
    ├── cleanup.sh                  # Cleanup script
    └── cleanup_final.sh            # Final cleanup script
```

## API Usage

### Web API Endpoint

Send POST request to `http://localhost:8080/api/check`:

```json
{
    "email": "Congratulations! You've won $1000! Click here to claim your prize!"
}
```

**Response:**
```json
{
    "is_spam": true,
    "confidence": 100.0,
    "spam_score": 5,
    "spam_keywords": ["congratulations", "winner", "won", "prize", "free"],
    "email": "Congratulations! You've won $1000! Click here to claim your prize!"
}
```

### Python API

```python
from spam_classifier import EmailSpamClassifier

# Initialize classifier
classifier = EmailSpamClassifier()

# Check if email is spam
result = classifier.predict_spam("Congratulations! You've won $1000!")
print(f"Is spam: {result['is_spam']}")
print(f"Confidence: {result['confidence']:.3f}")
```

## Dataset Information

- **Source**: UCI Spambase Dataset
- **Size**: 4,601 emails
- **Features**: 57 pre-extracted features
- **Distribution**: 39.4% spam, 60.6% ham
- **Features include**:
  - Word frequencies (make, address, free, money, etc.)
  - Character frequencies (!, $, #, etc.)
  - Capital letter patterns
  - Email length statistics

## Spam Detection Features

The system detects spam based on:

### Text Features
- **Length analysis**: Email and word count
- **Character patterns**: Uppercase, digit, special character ratios
- **Sentence structure**: Average word length, sentence count

### Spam Keywords
- **Financial**: money, earn, free, prize, winner
- **Urgency**: urgent, act now, limited time, expires
- **Suspicious**: click here, verify, account suspended
- **Promotional**: special offer, gift card, lottery

### Statistical Features
- **URL detection**: Number of links
- **Email addresses**: Count of email addresses
- **Punctuation**: Exclamation and question mark frequency

## Model Details

- **Algorithm**: Random Forest Classifier
- **Training data**: 3,680 emails (80%)
- **Test data**: 921 emails (20%)
- **Features**: 57 pre-extracted features
- **Cross-validation**: 5-fold CV
- **Hyperparameters**: 100 estimators, default settings

## Performance Analysis

### Confusion Matrix
```
                 Predicted
                 Ham  Spam
Actual Ham     540    18
       Spam     32   331
```

### Error Analysis
- **Correctly classified**: 871 emails (94.6%)
- **Misclassified**: 50 emails (5.4%)
- **Spam missed**: 32 emails (8.8% of spam)
- **Ham flagged as spam**: 18 emails (3.1% of ham)

## Development

### Adding New Features

1. **Modify `spam_feature_analysis.py`**:
   ```python
   def extract_text_features(self, email_text):
       features = {}
       # Add your new feature
       features['your_new_feature'] = calculate_feature(email_text)
       return features
   ```

2. **Update spam keywords in `spam_demo.py` and `spam_web_app.py`**:
   ```python
   spam_keywords = [
       'congratulations', 'winner', 'won', 'prize', 'free',
       # Add your new keywords
       'your_new_keyword'
   ]
   ```

### Retraining the Model

1. **Prepare new data** in CSV format with 'label' column
2. **Modify `spam_classifier.py`** to load your data
3. **Run training**:
   ```bash
   python3 spam_classifier.py
   ```

## Troubleshooting

### Common Issues

1. **Port 8080 already in use**:
   - Change port in `spam_web_app.py` line 197
   - Or kill the process using port 8080

2. **NLTK data not found**:
   - Run the installation commands above
   - Or manually download: `python3 -c "import nltk; nltk.download('all')"`

3. **Model file not found**:
   - Make sure `spam_model.pkl` exists
   - Run `python3 spam_evaluation.py` to check

4. **Permission denied**:
   - Make scripts executable: `chmod +x *.sh`
   - Or run with `bash cleanup.sh`

### Performance Issues

- **Slow predictions**: Reduce feature count in `spam_feature_analysis.py`
- **Memory issues**: Use smaller dataset or reduce features
- **Low accuracy**: Retrain with more data or different features

## Dependencies

- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning
- **nltk**: Natural language processing
- **matplotlib**: Plotting
- **seaborn**: Statistical visualization
- **flask**: Web framework
- **joblib**: Model persistence

## License

This project is open source and available under the MIT License.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For questions or issues:
1. Check the troubleshooting section
2. Review the code comments
3. Run the demo script to test functionality
4. Check the evaluation results

## Acknowledgments

- **UCI Machine Learning Repository** for the Spambase dataset
- **Scikit-learn** for machine learning algorithms
- **NLTK** for natural language processing
- **Matplotlib/Seaborn** for visualizations

---

**Happy spam detecting!**