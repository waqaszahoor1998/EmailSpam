"""
Demo: How to check if an email is spam

This script demonstrates the email spam classification system by testing
sample emails and showing which spam keywords are detected.

Usage:
    python3 demo.py

Features:
    - Tests 6 sample emails (3 spam, 3 ham)
    - Shows specific spam keywords found
    - Displays confidence scores
    - Perfect for understanding how the system works
"""

def check_email_spam(email_text):
    """
    Check if a single email is spam using keyword-based detection
    
    Args:
        email_text (str): The email text to analyze
        
    Returns:
        bool: True if email is classified as spam, False otherwise
        
    How it works:
        1. Converts email to lowercase for case-insensitive matching
        2. Checks for spam keywords in the text
        3. Counts number of spam indicators found
        4. Classifies as spam if 2 or more keywords are found
        5. Calculates confidence based on keyword count
    """
    print(f"Checking: {email_text}")
    print("-" * 50)
    
    # Comprehensive list of spam keywords commonly found in spam emails
    # These keywords are based on analysis of real spam emails
    spam_keywords = [
        # Financial/prize related
        'congratulations', 'winner', 'won', 'prize', 'free', 'money', 'earn',
        # Urgency indicators
        'urgent', 'act now', 'limited time', 'expires', 'claim',
        # Suspicious actions
        'click here', 'verify', 'account', 'suspended',
        # Promotional content
        'work from home', 'no strings attached', 'inherited', 'lottery', 
        'gift card', 'special offer', 'virus', 'antivirus'
    ]
    
    # Convert email to lowercase for case-insensitive keyword matching
    email_lower = email_text.lower()
    
    # Find which spam keywords are present in the email
    # This creates a list of all keywords that were found
    found_keywords = [keyword for keyword in spam_keywords if keyword in email_lower]
    spam_score = len(found_keywords)  # Count of spam indicators found
    
    # Classification logic: Email is considered spam if 2 or more keywords are found
    # This threshold can be adjusted based on testing and requirements
    is_spam = spam_score >= 2
    
    # Calculate confidence score (0-100%)
    # More keywords = higher confidence in spam classification
    # Cap at 100% to avoid overconfidence
    confidence = min(spam_score / 5 * 100, 100)
    
    # Display results with clear visual indicators
    if is_spam:
        print("RESULT: SPAM")
        print(f"Confidence: {confidence:.1f}%")
        print(f"Spam indicators: {spam_score}")
        print(f"Spam keywords found: {', '.join(found_keywords)}")
    else:
        print("RESULT: NOT SPAM (HAM)")
        print(f"Confidence: {100-confidence:.1f}%")
        print(f"Spam indicators: {spam_score}")
        if found_keywords:
            print(f"Some suspicious words: {', '.join(found_keywords)}")
        else:
            print("No suspicious words detected")
    
    return is_spam

def main():
    """
    Main demo function that tests the spam classification system
    
    This function runs a comprehensive test of the spam detection system
    using a variety of sample emails to demonstrate different scenarios.
    
    Test cases include:
        - Clear spam emails (prize notifications, urgent messages)
        - Legitimate emails (meeting requests, work communications)
        - Edge cases (emails with some suspicious words but not spam)
    """
    print("EMAIL SPAM CHECKER DEMO")
    print("=" * 50)
    
    # Curated test emails representing different scenarios
    # These emails are designed to test various aspects of spam detection
    test_emails = [
        # Clear spam examples
        "Congratulations! You've won $1000! Click here to claim your prize!",
        "URGENT: Your account will be suspended. Verify now!",
        "Free money! No strings attached. Reply with your bank details.",
        
        # Legitimate email examples
        "Hi, can we schedule a meeting for tomorrow?",
        "Thanks for the great work on the project.",
        "The quarterly review meeting is next Monday at 10 AM."
    ]
    
    print("Testing sample emails:\n")
    
    # Process each test email and display results
    for i, email in enumerate(test_emails, 1):
        print(f"--- EMAIL {i} ---")
        check_email_spam(email)
        print()

if __name__ == "__main__":
    main()
