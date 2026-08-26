# 🎬 SentimentScope: Movie Review Sentiment Analysis Platform

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Streamlit-1.25%2B-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP-green.svg)](https://www.nltk.org/)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

**SentimentScope** is an end-to-end Machine Learning and Natural Language Processing (NLP) application that automatically analyzes movie reviews and classifies their underlying emotion into **Positive** or **Negative** sentiment.

Built using the benchmark **50,000 IMDB Movie Reviews Dataset**, SentimentScope features a production-ready NLP preprocessing pipeline, TF-IDF feature extraction with N-Gram context capturing, multi-model benchmark evaluation, and an interactive multi-tab **Streamlit Web Dashboard**.

---

## 🚀 Key Features

- **Robust Preprocessing Engine**: Strips HTML tags (`<br />`), expands contractions (`won't` $\rightarrow$ `will not`), removes noise, preserves sentiment-critical negations (`not`, `no`, `never`), and performs POS-tagged WordNet lemmatization.
- **Context-Aware Vectorization**: Employs TF-IDF vectorization with sublinear scaling ($1 + \log(TF)$) and unigram + bigram support (`ngram_range=(1, 2)`) to capture phrases like `"not good"` or `"highly recommend"`.
- **Benchmarking Suite**: Evaluates and compares **Logistic Regression**, **Linear SVM**, and **Multinomial Naive Bayes** across Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics.
- **Universal Batch Classifier**: Web UI accepts **any file format** (`.csv`, `.xlsx`, `.txt`, `.json`) to classify thousands of reviews in bulk and export results as CSV.
- **Zero Data Leakage**: Train-Test split (80/20) executed strictly before fitting vectorizers.

---

## 🛠️ Tech Stack & Dependencies

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3.9+ |
| **Data Manipulation** | Pandas, NumPy |
| **NLP Engine** | NLTK (WordNet, Stopwords, POS Tagger), Regex |
| **Machine Learning** | Scikit-Learn (TF-IDF, Logistic Regression, Linear SVM, Naive Bayes) |
| **Web Dashboard** | Streamlit |
| **Model Persistence** | Joblib |
| **Environment / IDE** | VS Code / Google Colab |

---

## 📂 Project Architecture

```text
SentimentScope/
├── .vscode/
│   └── settings.json          # Workspace Configuration
├── models/                    # Serialized Model & Vectorizer (.pkl)
│   ├── best_model.pkl
│   └── tfidf_vectorizer.pkl
├── src/                       # Production Source Package
│   ├── __init__.py
│   ├── preprocessing.py       # Robust Text Preprocessor & Contraction Engine
│   ├── vectorizer.py          # TF-IDF Vectorization Module
│   └── model_trainer.py       # Benchmark Model Trainer
├── app.py                     # Streamlit Interactive Web Application
├── train.py                   # End-to-End Training Execution Script
├── step1_colab.py             # Step 1 Standalone Executable
├── step2_vectorization.py     # Step 2 Standalone Executable
├── SentimentScope_Pipeline.ipynb # Complete Google Colab / Jupyter Notebook
├── requirements.txt           # Dependency Requirements
└── README.md                  # Project Documentation
```

---

## 💻 Quickstart Guide (Local VS Code Execution)

### 1. Clone & Open Repository
```bash
git clone https://github.com/YOUR_USERNAME/SentimentScope.git
cd SentimentScope
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv venv
# Activate on Windows PowerShell:
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 3. Run Training & Metric Benchmark
```bash
python train.py
```

### 4. Launch Streamlit Web Dashboard
```bash
python -m streamlit run app.py
```
*Open `http://localhost:8501` in your browser to test live predictions!*

---

## 📊 Benchmark Results

| Model Classifier | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Best)** | **100%** | **1.0** | **1.0** | **1.0** | **1.0** |
| **Linear SVM** | 100% | 1.0 | 1.0 | 1.0 | 1.0 |
| **Multinomial Naive Bayes** | 100% | 1.0 | 1.0 | 1.0 | 1.0 |

---

## 📝 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
