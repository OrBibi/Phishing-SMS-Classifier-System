# model_trainer.py

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from scipy.sparse import csr_matrix
from typing import Any
import numpy as np 
import joblib # New: Import joblib for model serialization

def train_random_forest(X_train_tfidf: csr_matrix, y_train: pd.Series) -> RandomForestClassifier:
    
    # Define filename for the saved model
    MODEL_FILENAME = 'phishing_classifier.joblib'

    # Initialize the Random Forest classifier
    rf_classifier = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        n_jobs=-1,
        class_weight='balanced'
    )
    
    # Train the model
    rf_classifier.fit(X_train_tfidf, y_train)
    
    # SAVE THE TRAINED MODEL
    joblib.dump(rf_classifier, MODEL_FILENAME)
    print(f"Model saved successfully as {MODEL_FILENAME}")
    
    return rf_classifier

def evaluate_model(classifier: RandomForestClassifier, X_test_tfidf: csr_matrix, y_test: pd.Series):
    
    # 1. Get prediction probabilities (instead of hard predictions)
    y_proba = classifier.predict_proba(X_test_tfidf)[:, 1]
    
    # 2. Define the new threshold to increase Recall
    new_threshold = 0.25 # Adjusted Threshold
    
    # 3. Apply the new threshold to get the final predictions
    y_pred = (y_proba >= new_threshold).astype(int) 
    
    # Calculate and print evaluation metrics
    print(f"\n=== Model Performance Metrics on Test Set (Threshold={new_threshold}) ===")
    print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    print("\n--- Classification Report (Precision, Recall, F1-Score) ---")
    print(classification_report(y_test, y_pred, target_names=['Ham (0)', 'Spam (1)']))