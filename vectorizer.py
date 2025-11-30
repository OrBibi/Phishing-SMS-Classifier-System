# vectorizer.py

import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
import joblib # New: Import joblib for serialization

def fit_transform_tfidf(X_train: pd.Series) -> tuple[TfidfVectorizer, csr_matrix]:
    
    # Define filename for the saved vectorizer
    VECTORIZER_FILENAME = 'tfidf_vectorizer.joblib'
    
    # Initialize the TF-IDF Vectorizer
    tfidf_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), 
        stop_words='english', 
        max_features=5000
    )

    # Learn the vocabulary and IDF weights on the training set
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    
    # SAVE THE VECTORIZER
    joblib.dump(tfidf_vectorizer, VECTORIZER_FILENAME)
    print(f"Vectorizer saved successfully as {VECTORIZER_FILENAME}")
    
    return tfidf_vectorizer, X_train_tfidf

def transform_tfidf(vectorizer: TfidfVectorizer, X_data: pd.Series) -> csr_matrix:
    # Apply the learned vocabulary/weights to the new data
    X_tfidf = vectorizer.transform(X_data)
    return X_tfidf