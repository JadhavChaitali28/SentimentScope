"""
IMDB Sentiment Analysis - Preprocessing Module
Tuned for Sentiment Analysis: HTML cleaning, contraction expansion, 
negation-preserving stopword filtering, and POS-tagged lemmatization.
"""

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Gracefully ensure NLTK dependencies are available
def download_nltk_resources():
    resources = [
        'stopwords', 
        'wordnet', 
        'omw-1.4', 
        'averaged_perceptron_tagger', 
        'averaged_perceptron_tagger_eng',
        'punkt'
    ]
    for res in resources:
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass

download_nltk_resources()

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

class SentimentPreprocessor:
    def __init__(self, preserve_negations: bool = True):
        try:
            base_stopwords = set(stopwords.words('english'))
        except Exception:
            nltk.download('stopwords', quiet=True)
            base_stopwords = set(stopwords.words('english'))

        if preserve_negations:
            negations = {'no', 'not', 'nor', 'neither', 'never', 'none', 'cannot', 'but', 'however', 'against'}
            self.stopwords = base_stopwords - negations
        else:
            self.stopwords = base_stopwords
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""

        # 1. HTML stripping
        text = re.sub(r'<[^>]+>', ' ', text)
        # 2. Contraction expansion
        text = expand_contractions(text)
        # 3. URL and Email removal
        text = re.sub(r'http\S+|www\S+|https\S+|\S+@\S+', '', text)
        # 4. Remove special chars & digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # 5. Lowercase and collapse spaces
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)

        words = text.split()
        # 6. Stopword filtering
        words = [w for w in words if w not in self.stopwords]

        # 7. POS-tagged Lemmatization (with fallback if POS tagger fails)
        try:
            pos_tags = nltk.pos_tag(words)
            cleaned = [self.lemmatizer.lemmatize(w, get_wordnet_pos(pos)) for w, pos in pos_tags]
        except Exception:
            cleaned = [self.lemmatizer.lemmatize(w) for w in words]

        return ' '.join(cleaned)
