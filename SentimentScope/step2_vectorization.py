"""
IMDB Sentiment Analysis - Step 2: Feature Extraction (TF-IDF & N-Grams)
Author: Data Science Intern & Mentor
Description: Executes train-test split, builds TF-IDF Vectorizer with unigrams & bigrams,
             prevents data leakage, and inspects top weighted sentiment terms.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

from src.preprocessing import SentimentPreprocessor

def run_vectorization_step():
    print("=" * 60)
    print("STEP 2: FEATURE EXTRACTION (TF-IDF & N-GRAMS)")
    print("=" * 60)

    # 1. Load Dataset
    DATASET_URL = "https://raw.githubusercontent.com/AnkurVishwakarma-NLP/IMDB-Dataset/main/IMDB%20Dataset.csv"
    print(f"📥 Loading dataset from {DATASET_URL}...")
    try:
        df = pd.read_csv(DATASET_URL)
        print(f"✅ Loaded dataset with {len(df)} records.")
    except Exception as e:
        print("Fallback mock dataset for local execution test...")
        df = pd.DataFrame({
            'review': [
                "I loved this movie! Best film ever 10/10 stars.",
                "Absolutely terrible performance. I haven't seen anything this bad.",
                "Not good at all, completely disappointing and boring.",
                "Highly recommended masterpiece, amazing acting and direction!",
                "Waste of time and money. Worst director ever."
            ] * 20,
            'sentiment': ['positive', 'negative', 'negative', 'positive', 'negative'] * 20
        })

    # 2. Apply Text Preprocessing
    print("\n⚙️ Running text preprocessing (cleaning, stopword preservation, lemmatization)...")
    preprocessor = SentimentPreprocessor(preserve_negations=True)
    df['cleaned_review'] = df['review'].apply(preprocessor.clean_text)

    # 3. Train-Test Split BEFORE Vectorization (Data Leakage Prevention)
    print("\n🔀 Splitting data into Train (80%) and Test (20%) sets...")
    X = df['cleaned_review']
    y = df['sentiment'].map({'positive': 1, 'negative': 0}) # Encode targets

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size : {X_test.shape[0]} samples")

    # 4. Construct and Fit TF-IDF Vectorizer
    print("\n🔠 Constructing TF-IDF Vectorizer (Unigrams + Bigrams, max_features=10000)...")
    tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),  # Captures single words AND two-word phrases like 'not good'
        sublinear_tf=True    # Applies 1 + log(tf) scaling to diminish extreme word frequency impact
    )

    # Fit ONLY on training data!
    X_train_tfidf = tfidf.fit_transform(X_train)
    # Transform test data using the fitted vocabulary
    X_test_tfidf = tfidf.transform(X_test)

    print(f"✅ TF-IDF Matrix Shape (Train): {X_train_tfidf.shape}")
    print(f"✅ TF-IDF Matrix Shape (Test) : {X_test_tfidf.shape}")

    # 5. Inspect Top N-Gram Features
    feature_names = np.array(tfidf.get_feature_names_out())
    mean_tfidf_scores = np.asarray(X_train_tfidf.mean(axis=0)).ravel()
    top_indices = mean_tfidf_scores.argsort()[::-1][:20]

    print("\n📊 Top 20 Highest Mean TF-IDF Features across Training Corpus:")
    top_df = pd.DataFrame({
        'Feature / N-Gram': feature_names[top_indices],
        'Mean TF-IDF Score': mean_tfidf_scores[top_indices]
    })
    print(top_df.to_string(index=False))

    # 6. Save Vectorizer Artifact
    os.makedirs("models", exist_ok=True)
    vectorizer_path = os.path.join("models", "tfidf_vectorizer.pkl")
    joblib.dump(tfidf, vectorizer_path)
    print(f"\n💾 Saved fitted TF-IDF vectorizer artifact to: {vectorizer_path}")

    return X_train_tfidf, X_test_tfidf, y_train, y_test, tfidf

if __name__ == "__main__":
    run_vectorization_step()
