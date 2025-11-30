# main.py

import os
from data_loader import load_and_split_data
from vectorizer import fit_transform_tfidf, transform_tfidf
from model_trainer import train_random_forest, evaluate_model

# --- Configuration ---
FILE_NAME = 'spam.csv'
TEST_SIZE = 0.3
RANDOM_STATE = 42

def run_pipeline():
    # 1. Load and Split Data
    print("--- 1. Loading and splitting data ---")
    if not os.path.exists(FILE_NAME):
        print(f"Error: File '{FILE_NAME}' not found. Please ensure it is in the same directory.")
        return

    X_train, X_test, y_train, y_test = load_and_split_data(FILE_NAME, TEST_SIZE, RANDOM_STATE)
    print(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")

    # 2. TF-IDF Vectorization
    print("\n--- 2. Vectorization (TF-IDF) ---")
    tfidf_vectorizer, X_train_tfidf = fit_transform_tfidf(X_train)
    X_test_tfidf = transform_tfidf(tfidf_vectorizer, X_test)
    print(f"TF-IDF matrix shape (Training): {X_train_tfidf.shape}")

    # 3. Model Training (Random Forest)
    print("\n--- 3. Training Random Forest Model ---")
    rf_classifier = train_random_forest(X_train_tfidf, y_train)
    print("Model training completed.")

    # 4. Model Evaluation
    print("\n--- 4. Evaluating Model Performance ---")
    evaluate_model(rf_classifier, X_test_tfidf, y_test)
    
    print("\n--- Pipeline finished successfully ---")


if __name__ == '__main__':
    run_pipeline()