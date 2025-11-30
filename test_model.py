import joblib
import pandas as pd
import numpy as np
from typing import List

# --- Configuration ---
MODEL_FILE = 'phishing_classifier.joblib'
VECTORIZER_FILE = 'tfidf_vectorizer.joblib'
OPTIMAL_THRESHOLD = 0.25 # The threshold that maximizes Recall while maintaining a reasonable Precision

def classify_new_message(new_messages: List[str]):
    """Loads the model and vectorizer and performs prediction on new messages."""
    try:
        # 1. Load the trained classifier and the TF-IDF vectorizer
        loaded_classifier = joblib.load(MODEL_FILE)
        loaded_vectorizer = joblib.load(VECTORIZER_FILE)
        print("✅ Model and vectorizer loaded successfully.")
        
    except FileNotFoundError:
        # Handle case where the joblib files are missing
        print("🛑 Error: Model or vectorizer file not found. Ensure the joblib files are in the directory.")
        return

    # 2. Prepare the new text data for prediction
    X_new_tfidf = loaded_vectorizer.transform(pd.Series(new_messages))
    print(f"✅ Text vectorized: Matrix shape: {X_new_tfidf.shape}")

    # 3. Get prediction probabilities
    # Get the probability of the message being Phishing (class 1)
    probabilities = loaded_classifier.predict_proba(X_new_tfidf)[:, 1]

    # 4. Apply the optimal threshold
    predictions = (probabilities >= OPTIMAL_THRESHOLD).astype(int)

    # 5. Display the results
    print("\n--- Prediction Results for 20 Sample Messages ---")
    for i, (msg, prob, pred) in enumerate(zip(new_messages, probabilities, predictions), 1):
        status = "❌ Phishing (SPAM)" if pred == 1 else "✅ Legitimate (HAM)"
        print(f"[{i:02d}] Message: '{msg[:45]}...'")
        print(f"  > Phishing Probability: {prob:.4f}")
        print(f"  > Final Status: {status}")
        print("-" * 25)


if __name__ == '__main__':
    # 20 diverse messages for testing (mix of Ham and Spam)
    test_messages = [
        "WINNER: U have been chosen for 5000 pounds prize! To claim, reply YES to 87021.", # SPAM
        "Hey, are you still planning on coming over for dinner tonight?", # HAM
        "Free entry to draw for iPhone 15! Text 'FREE' to 88000. Std rates apply.", # SPAM
        "I'll be late for the meeting, stuck in traffic. Start without me.", # HAM
        "Urgent: Your Netflix account payment failed. Click here to update billing details now: [link]", # SPAM
        "No worries, I can pick up the groceries on my way home.", # HAM
        "We tried to contact you regarding your PPI claim. Call 08712300244 before 5pm.", # SPAM
        "Did you manage to find the keys we were looking for yesterday?", # HAM
        "Get a free gift card worth $100 for your opinion. Visit www.survey-spam.com", # SPAM
        "Just wanted to wish you a very happy birthday! See you soon.", # HAM
        "You have 1 new voicemail. Dial 123 to listen. Cost 20p/min.", # SPAM
        "My flight landed safely. Heading to baggage claim now.", # HAM
        "Final Notice: Your service will be terminated in 2 hours if you don't call 09066601211.", # SPAM
        "Let's reschedule the appointment for next week, Monday works better for me.", # HAM
        "Great news for a valued customer! Claim your bonus now at [short_url]", # SPAM
        "Thanks for sending the file. I'll review it over the weekend.", # HAM
        "Your bank requires immediate action. Log in to [fake_bank_site] to verify your PIN.", # SPAM
        "The weather forecast looks terrible for tomorrow. Should we move the trip?", # HAM
        "We found suspicious activity on your credit card. Reply STOP to cancel or call this number immediately.", # SPAM
        "Can you send me the address for the party tonight?", # HAM
    ]
    
    classify_new_message(test_messages)