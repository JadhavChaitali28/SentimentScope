"""
SentimentScope - End-to-End Pipeline Execution Script
Runs Preprocessing, TF-IDF Vectorization, Model Training, Evaluation,
and serializes the best performing model & vectorizer for Streamlit app deployment.
"""

import os
import sys
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

from src.preprocessing import SentimentPreprocessor
from src.vectorizer import create_tfidf_vectorizer, save_vectorizer
from src.model_trainer import train_and_evaluate_models

def main():
    print("=" * 65)
    print("SENTIMENTSCOPE - END-TO-END NLP TRAINING PIPELINE")
    print("=" * 65)

    # 1. Load Dataset
    DATASET_URL = "https://raw.githubusercontent.com/AnkurVishwakarma-NLP/IMDB-Dataset/main/IMDB%20Dataset.csv"
    print(f"\n[1/7] Loading IMDB dataset from {DATASET_URL}...")
    try:
        df = pd.read_csv(DATASET_URL)
        print(f"[SUCCESS] Loaded dataset: {len(df)} reviews.")
    except Exception as e:
        print("[FALLBACK] Using sample dataset for testing...")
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

    # 2. Text Preprocessing
    print("\n[2/7] Preprocessing reviews (HTML cleaning, contractions, stopwords, lemmatization)...")
    preprocessor = SentimentPreprocessor(preserve_negations=True)
    df['cleaned_review'] = df['review'].apply(preprocessor.clean_text)

    # 3. Train-Test Split
    print("\n[3/7] Performing Train-Test Split (80% Train, 20% Test)...")
    X = df['cleaned_review']
    y = df['sentiment'].map({'positive': 1, 'negative': 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Vectorization
    print("\n[4/7] Fitting TF-IDF Vectorizer (max_features=10000, unigrams+bigrams)...")
    vectorizer = create_tfidf_vectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 5. Train & Evaluate Models
    print("\n[5/7] Training Models & Evaluating Benchmark Metrics...")
    results_df, trained_models = train_and_evaluate_models(
        X_train_tfidf, X_test_tfidf, y_train, y_test
    )

    print("\n" + "=" * 65)
    print("SENTIMENTSCOPE BENCHMARK RESULTS")
    print("=" * 65)
    metrics_display = results_df[["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
    print(metrics_display.to_string(index=False))

    # 6. Select Best Model (based on F1-Score)
    best_row = results_df.sort_values(by="F1-Score", ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]
    print(f"\n[WINNER] Best Model: {best_model_name} (F1-Score: {best_row['F1-Score']})")

    # 7. Save Artifacts for Streamlit App
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "best_model.pkl")
    vectorizer_path = os.path.join("models", "tfidf_vectorizer.pkl")

    joblib.dump(best_model, model_path)
    save_vectorizer(vectorizer, vectorizer_path)

    print(f"\n[SAVED] Best model saved to       : {model_path}")
    print(f"[SAVED] TF-IDF vectorizer saved to : {vectorizer_path}")
    print("\n[COMPLETE] Training complete! Launch SentimentScope Web App with `python -m streamlit run app.py`")

if __name__ == "__main__":
    main()
