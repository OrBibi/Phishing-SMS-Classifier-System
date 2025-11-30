# 🎣 Phishing SMS Classifier System

## 🎯 Project Goal and Overview

This project develops a machine learning model to classify short text messages (SMS) as **Ham** (legitimate) or **Spam/Phishing**.

The primary objective is **MAXIMIZING RECALL ACROSS ALL CLASSES**, especially focusing on the low-frequency Spam class to ensure security. This model achieves an excellent balance between sensitivity and reliability.

---

## 🛠️ Model Architecture & Key Components

The system is built as a modular pipeline using industry-standard machine learning techniques:

### 1. Data Representation (NLP)

* **Technique:** **TF-IDF Vectorization** (Term Frequency-Inverse Document Frequency).
* **Configuration:** The vectorizer uses `ngram_range=(1, 2)` to capture both single words and two-word phrases (Bi-grams). It is limited to `max_features=5000` to maintain efficiency and reduce noise.
* **Assets:** The final vectorizer is saved as `tfidf_vectorizer.joblib`.

### 2. Classification Model

* **Algorithm:** **Random Forest Classifier**. This ensemble model was selected for its high stability and effectiveness with the sparse (TF-IDF) feature set.
* **Optimization:** The parameter **`class_weight='balanced'`** was applied during training. This technique assigns higher importance (weight) to errors made on the minority class (Spam), a critical step for balancing Recall performance.
* **Assets:** The final trained classifier is saved as `phishing_classifier.joblib`.

### 3. Optimization Strategy: Threshold Tuning

To achieve the best balance in Recall, the standard classification threshold (0.5) was adjusted. The final prediction logic is based on a threshold of **0.25**.

---

## 🏆 Final Performance Summary (Targeted Recall)

The final performance results achieved on the test set (Threshold = 0.25) demonstrate an exceptionally balanced and high-performing model:

| Metric | Value (Test Set) | Implication |
| :--- | :--- | :--- |
| **Macro Avg Recall** | **0.95** | **Core Goal Achieved.** The average Recall across both Ham and Spam classes is excellent, proving balanced performance. |
| **Recall (Spam)** | **0.92** | $\mathbf{92\%}$ of all phishing attacks are successfully detected (low False Negatives). |
| **Recall (Ham)** | **0.99** | $\mathbf{99\%}$ of legitimate messages are correctly identified as safe (low False Positives for Ham). |
| **Accuracy (Overall)** | $0.9767$ | The overall prediction accuracy is nearly $98\%$. |

---

## 📁 Project Structure & Files

| File/Object | Role | Persistence |
| :--- | :--- | :--- |
| **`main.py`** | **Execution Core.** Runs the complete pipeline (load, train, evaluate). | N/A |
| **`data_loader.py`** | Handles data loading, initial cleaning, and `train_test_split`. | N/A |
| **`vectorizer.py`** | Creates and fits the TF-IDF vectorizer; **saves it to disk**. | `tfidf_vectorizer.joblib` |
| **`model_trainer.py`** | Trains the Random Forest model; **saves it to disk**. | `phishing_classifier.joblib` |
| **`test_model.py`** | **Testing Script.** Loads the saved assets and performs live classification on new samples. | N/A |
| **`spam.csv`** | The raw dataset used for training. | Source Data |

---

## 🚀 Usage Instructions

### 1. Prerequisites

Ensure you have the required Python libraries installed:
```bash
pip install pandas scikit-learn joblib
```
### 2. Training and Persistence
To run the full training pipeline and save the model assets (Classifier and Vectorizer):

```bash
python main.py
```
### 3. Prediction on New Data
To verify the saved assets and perform a live prediction using the optimized threshold:

```bash
python test_model.py
```