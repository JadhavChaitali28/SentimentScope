# Google Colab Ready Script for Step 1: EDA & Preprocessing
# Project: Sentiment Analysis on IMDB Movie Reviews

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# ----------------------------------------------------
# 1. DOWNLOAD NLTK DEPENDENCIES
# ----------------------------------------------------
print("--- Downloading NLTK Dependencies ---")
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# ----------------------------------------------------
# 2. LOAD DATASET (IMDB Dataset CSV)
# ----------------------------------------------------
# Replace path with your Google Drive path or local path if needed:
# df = pd.read_csv('/content/IMDB Dataset.csv')
# For demonstration/testing, fallback URL or local path:
DATASET_URL = "https://raw.githubusercontent.com/AnkurVishwakarma-NLP/IMDB-Dataset/main/IMDB%20Dataset.csv"

print(f"Loading dataset from: {DATASET_URL}")
try:
    df = pd.read_csv(DATASET_URL)
    print("Dataset loaded successfully!")
except Exception as e:
    print("Could not load from URL directly. Please ensure IMDB Dataset.csv is uploaded.")
    # Create mock dataframe if offline testing
    df = pd.DataFrame({
        'review': [
            "I loved this movie! Best film ever <br /> <br /> 10/10 stars.",
            "Absolutely terrible performance. I haven't seen anything this bad in a long time.",
            "It wasn't good, but it wasn't the worst either. Decent attempt."
        ],
        'sentiment': ['positive', 'negative', 'negative']
    })

print("\n--- Dataset Overview ---")
print(f"Dataset Shape: {df.shape}")
print(df.head())

# ----------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ----------------------------------------------------
print("\n--- Class Distribution ---")
print(df['sentiment'].value_counts())

# Add feature metrics: character count and word count
df['char_count'] = df['review'].apply(lambda x: len(str(x)))
df['word_count'] = df['review'].apply(lambda x: len(str(x).split()))

print("\n--- Summary Statistics of Review Lengths ---")
print(df[['char_count', 'word_count']].describe())

# ----------------------------------------------------
# 4. ROBUST PREPROCESSING PIPELINE
# ----------------------------------------------------
CONTRACTION_MAP = {
    "can't": "cannot", "won't": "will not", "n't": " not",
    "i'm": "i am", "it's": "it is", "he's": "he is",
    "she's": "she is", "that's": "that is", "what's": "what is",
    "you're": "you are", "they're": "they are", "we're": "we are",
    "i've": "i have", "you've": "you have", "we've": "we have",
    "i'd": "i would", "you'd": "you would", "i'll": "i will", "you'll": "you will"
}

def expand_contractions(text: str, contraction_map=CONTRACTION_MAP) -> str:
    pattern = re.compile(r'\b(' + '|'.join(contraction_map.keys()) + r')\b', re.IGNORECASE)
    def replace(match):
        return contraction_map[match.group(0).lower()]
    return pattern.sub(replace, text)

def get_wordnet_pos(nltk_tag):
    if nltk_tag.startswith('J'):
        return wordnet.ADJ
    elif nltk_tag.startswith('V'):
        return wordnet.VERB
    elif nltk_tag.startswith('N'):
        return wordnet.NOUN
    elif nltk_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

# Custom stop words keeping sentiment-critical negations
base_stopwords = set(stopwords.words('english'))
negation_words = {'no', 'not', 'nor', 'neither', 'never', 'none', 'cannot', 'but', 'however', 'against'}
custom_stopwords = base_stopwords - negation_words

lemmatizer = WordNetLemmatizer()

def preprocess_review(text: str) -> str:
    # Step A: Clean HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Step B: Expand contractions
    text = expand_contractions(text)
    # Step C: Remove non-alphabetic characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Step D: Lowercase & remove extra whitespace
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    
    # Step E: Tokenize & Stopword Removal
    words = text.split()
    words = [w for w in words if w not in custom_stopwords]
    
    # Step F: POS-tagged Lemmatization
    pos_tags = nltk.pos_tag(words)
    cleaned_words = [lemmatizer.lemmatize(w, get_wordnet_pos(pos)) for w, pos in pos_tags]
    
    return ' '.join(cleaned_words)

print("\n--- Testing Preprocessing Engine ---")
sample_raw = df['review'].iloc[0]
sample_clean = preprocess_review(sample_raw)
print("RAW REVIEW    :", sample_raw)
print("CLEANED REVIEW:", sample_clean)

# Apply preprocessing to dataset
print("\nCleaning reviews dataset (this may take 1-2 mins on 50k dataset)...")
df['cleaned_review'] = df['review'].apply(preprocess_review)
print("Preprocessing complete!")
print(df[['review', 'cleaned_review', 'sentiment']].head())
