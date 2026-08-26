"""
IMDB Sentiment Analysis - Vectorization Module
Handles TF-IDF Vectorization, N-Gram configuration, fitting, and persistence.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def create_tfidf_vectorizer(max_features: int = 10000, ngram_range: tuple = (1, 2)) -> TfidfVectorizer:
    """
    Creates an optimized TF-IDF Vectorizer for Sentiment Analysis.
    
    Parameters:
    - max_features: Limits vocabulary size to top N terms based on frequency across corpus.
    - ngram_range: (1, 2) extracts unigrams ('good', 'bad') and bigrams ('not good', 'highly recommend').
    - sublinear_tf: Scales term frequency logarithmically (1 + log(tf)) to prevent word count dominance.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        norm='l2'
    )

def save_vectorizer(vectorizer: TfidfVectorizer, filepath: str = "models/tfidf_vectorizer.pkl"):
    """Saves fitted vectorizer artifact to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(vectorizer, filepath)

def load_vectorizer(filepath: str = "models/tfidf_vectorizer.pkl") -> TfidfVectorizer:
    """Loads fitted vectorizer artifact from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Vectorizer artifact not found at {filepath}")
    return joblib.load(filepath)
