"""
IMDB Sentiment Analysis - Step 1: EDA & Preprocessing Module
Author: Data Science Intern & Mentor
Description: Production-ready EDA utilities and robust NLP text preprocessing pipeline.
"""

import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Download required NLTK resources gracefully
def download_nltk_deps():
    resources = ['stopwords', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger', 'punkt']
    for res in resources:
        try:
            nltk.download(res, quiet=True)
        except Exception as e:
            print(f"Note: Failed downloading NLTK resource {res}: {e}")

download_nltk_deps()

# Contraction dictionary for normalizing informal English text
CONTRACTION_MAP = {
    "can't": "cannot",
    "won't": "will not",
    "n't": " not",
    "i'm": "i am",
    "it's": "it is",
    "he's": "he is",
    "she's": "she is",
    "that's": "that is",
    "what's": "what is",
    "where's": "where is",
    "there's": "there is",
    "you're": "you are",
    "they're": "they are",
    "we're": "we are",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'd": "i would",
    "you'd": "you would",
    "he'd": "he would",
    "she'd": "she would",
    "we'd": "we would",
    "they'd": "they would",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "we'll": "we will",
    "they'll": "they will"
}

def expand_contractions(text: str, contraction_map: dict = CONTRACTION_MAP) -> str:
    """Expands contractions in text (e.g. won't -> will not)."""
    pattern = re.compile(r'\b(' + '|'.join(contraction_map.keys()) + r')\b', re.IGNORECASE)
    def replace(match):
        return contraction_map[match.group(0).lower()]
    return pattern.sub(replace, text)

def get_wordnet_pos(nltk_tag):
    """Maps NLTK POS tag to WordNet POS tag for accurate lemmatization."""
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

class TextPreprocessor:
    """
    Robust NLP Text Preprocessing Pipeline specifically tuned for Sentiment Analysis.
    """
    def __init__(self, remove_stopwords: bool = True, preserve_negations: bool = True, use_lemmatization: bool = True):
        self.remove_stopwords = remove_stopwords
        self.preserve_negations = preserve_negations
        self.use_lemmatization = use_lemmatization
        self.lemmatizer = WordNetLemmatizer()
        
        # Build custom stopword list
        base_stopwords = set(stopwords.words('english'))
        if preserve_negations:
            # Crucial for sentiment analysis: keep negation and contrast words!
            negation_words = {'no', 'not', 'nor', 'neither', 'never', 'none', 'cannot', 
                              'but', 'however', 'against', 'no one', 'nothing'}
            self.stop_words = base_stopwords - negation_words
        else:
            self.stop_words = base_stopwords

    def clean_text(self, text: str) -> str:
        """
        Executes end-to-end cleaning pipeline on a single string:
        1. Remove HTML tags (<br /> etc.)
        2. Expand contractions (can't -> cannot)
        3. Remove URLs and Email addresses
        4. Remove non-alphabetical characters (punctuation & numbers)
        5. Convert to lower case
        6. Tokenize & remove stop words (preserving negations)
        7. POS-tagged Lemmatization
        """
        if not isinstance(text, str):
            return ""

        # 1. Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # 2. Expand contractions
        text = expand_contractions(text)
        
        # 3. Remove URLs and emails
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        
        # 4. Remove special characters and numbers (keep only letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # 5. Lowercase and collapse redundant spaces
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)

        words = text.split()

        # 6. Stopwords removal
        if self.remove_stopwords:
            words = [w for w in words if w not in self.stop_words]

        # 7. Lemmatization
        if self.use_lemmatization:
            # Get POS tags for more accurate lemmatization
            pos_tags = nltk.pos_tag(words)
            words = [self.lemmatizer.lemmatize(w, get_wordnet_pos(pos)) for w, pos in pos_tags]

        return ' '.join(words)

# EDA Helper Utilities
def perform_eda(df: pd.DataFrame, text_col: str = 'review', label_col: str = 'sentiment'):
    """
    Performs Exploratory Data Analysis on the dataset.
    Returns statistical summary metrics.
    """
    stats = {}
    stats['total_samples'] = len(df)
    stats['class_distribution'] = df[label_col].value_counts().to_dict()
    stats['class_percentage'] = df[label_col].value_counts(normalize=True).to_dict()
    
    # Calculate word and character lengths
    df['char_count'] = df[text_col].apply(lambda x: len(str(x)))
    df['word_count'] = df[text_col].apply(lambda x: len(str(x).split()))
    
    stats['length_summary'] = df[['char_count', 'word_count']].describe()
    
    # Class-wise length summary
    stats['positive_word_count_mean'] = df[df[label_col] == 'positive']['word_count'].mean()
    stats['negative_word_count_mean'] = df[df[label_col] == 'negative']['word_count'].mean()
    
    return stats

if __name__ == "__main__":
    print("Preprocess module test...")
    sample_review = "I haven't seen a movie this bad! <br />It wasn't good at all. 10/10 worst film."
    preprocessor = TextPreprocessor(remove_stopwords=True, preserve_negations=True)
    cleaned = preprocessor.clean_text(sample_review)
    print("Original:", sample_review)
    print("Cleaned: ", cleaned)
