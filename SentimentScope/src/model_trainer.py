"""
IMDB Sentiment Analysis - Model Trainer & Evaluator
Trains Logistic Regression, Linear SVM, and Multinomial Naive Bayes models,
computes evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC),
and generates confusion matrices.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Trains 3 ML algorithms and returns a comparative performance DataFrame and model instances.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Linear SVM": LinearSVC(C=1.0, max_iter=2000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0)
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Decision function / Probabilities for ROC-AUC
        if hasattr(model, "predict_proba"):
            y_scores = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_scores = model.decision_function(X_test)
        else:
            y_scores = y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_scores)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
            "Confusion Matrix": cm
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    return results_df, trained_models
