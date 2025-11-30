# data_loader.py

import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data(file_path: str, test_size: float = 0.3, random_state: int = 42):
    # Load the dataset from the CSV file
    df = pd.read_csv(file_path, encoding='latin-1')
    
    # Select only the relevant columns and rename them
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    
    # Convert the target variable 'label' to numerical format: spam=1, ham=0
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Separate features (X) and target (y)
    X = df['message']
    y = df['label']
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    return X_train, X_test, y_train, y_test

# Example of how to use it (for testing purposes)
if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_and_split_data('spam.csv')
    print("Data loaded and split successfully.")