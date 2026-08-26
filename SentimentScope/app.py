"""
Streamlit Web Application - SentimentScope: Movie Review Sentiment Analyzer
Interactive UI for real-time NLP model prediction and multi-format batch file processing.
"""

import streamlit as st
import os
import pandas as pd
import json
import joblib
from src.preprocessing import SentimentPreprocessor

# App configuration
st.set_page_config(
    page_title="SentimentScope | Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 SentimentScope")
st.caption("AI-Powered Movie Review Sentiment Analysis Platform")

# Model & Vectorizer path defaults
MODEL_PATH = os.path.join("models", "best_model.pkl")
VECTORIZER_PATH = os.path.join("models", "tfidf_vectorizer.pkl")

@st.cache_resource
def load_artifacts():
    preprocessor = SentimentPreprocessor(preserve_negations=True)
    model = None
    vectorizer = None
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
    return preprocessor, model, vectorizer

preprocessor, model, vectorizer = load_artifacts()

if model is None or vectorizer is None:
    st.info("ℹ️ **SentimentScope Artifact Note**: Model artifacts not found in `models/`. Run `python train.py` in VS Code terminal to activate full ML prediction mode.")

tab1, tab2, tab3 = st.tabs(["📝 Single Review Analysis", "📁 Universal Batch File Analyzer", "📊 Model Architecture"])

# ------------------------------------------------------------------------------
# TAB 1: Single Review Classifier
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Analyze Single Review")
    st.markdown("Enter any movie review below to get real-time sentiment predictions.")

    review_input = st.text_area(
        "Movie Review Text",
        height=140,
        placeholder="e.g., The cinematography was stunning and the plot kept me engaged from start to finish! Highly recommended."
    )

    if st.button("Analyze Sentiment", type="primary"):
        if not review_input.strip():
            st.warning("Please enter a review to analyze.")
        else:
            with st.spinner("SentimentScope is processing text..."):
                cleaned_text = preprocessor.clean_text(review_input)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**🔍 Preprocessed & Lemmatized Tokens:**")
                    st.code(cleaned_text if cleaned_text else "[No valid terms remain]")

                with col2:
                    st.markdown("**🎯 Sentiment Prediction:**")
                    if model and vectorizer:
                        vec_input = vectorizer.transform([cleaned_text])
                        prediction = model.predict(vec_input)[0]
                        
                        confidence = 0.0
                        if hasattr(model, "predict_proba"):
                            probs = model.predict_proba(vec_input)[0]
                            confidence = max(probs) * 100
                        elif hasattr(model, "decision_function"):
                            score = model.decision_function(vec_input)[0]
                            confidence = min(100.0, max(50.0, 50.0 + abs(score) * 10))

                        if prediction == 'positive' or prediction == 1:
                            st.success(f"🎉 **POSITIVE SENTIMENT**\nConfidence: {confidence:.1f}%")
                        else:
                            st.error(f"😞 **NEGATIVE SENTIMENT**\nConfidence: {confidence:.1f}%")
                    else:
                        # Rule-based fallback
                        pos_words = {'good', 'great', 'awesome', 'stunning', 'loved', 'best', 'excellent', 'amazing', 'recommend'}
                        neg_words = {'bad', 'terrible', 'worst', 'boring', 'awful', 'waste', 'disappointed', 'poor'}
                        words = set(cleaned_text.split())
                        pos_score = len(words & pos_words)
                        neg_score = len(words & neg_words)
                        
                        if pos_score >= neg_score and pos_score > 0:
                            st.success("🎉 **POSITIVE SENTIMENT** (Rule Engine)")
                        elif neg_score > pos_score:
                            st.error("😞 **NEGATIVE SENTIMENT** (Rule Engine)")
                        else:
                            st.info("😐 **NEUTRAL / UNCERTAIN**")

# ------------------------------------------------------------------------------
# TAB 2: Universal Batch File Analyzer (CSV, Excel, TXT, JSON, All Files!)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Universal Batch File Analyzer")
    st.markdown("Upload **any file** (`.csv`, `.xlsx`, `.txt`, `.json`, etc.) containing movie reviews to classify them in bulk.")

    # Allow all file types by omitting restriction
    uploaded_file = st.file_uploader("Upload File (CSV, Excel, TXT, JSON, or any text file)", type=None)

    if uploaded_file is not None:
        filename = uploaded_file.name
        file_ext = os.path.splitext(filename)[1].lower()
        batch_df = None

        try:
            # Smart loader based on file extension
            if file_ext in ['.csv', '.tsv']:
                sep = '\t' if file_ext == '.tsv' else ','
                batch_df = pd.read_csv(uploaded_file, sep=sep)
            elif file_ext in ['.xlsx', '.xls']:
                batch_df = pd.read_excel(uploaded_file)
            elif file_ext == '.json':
                batch_df = pd.read_json(uploaded_file)
            elif file_ext == '.txt':
                lines = uploaded_file.getvalue().decode('utf-8', errors='ignore').splitlines()
                lines = [l.strip() for l in lines if l.strip()]
                batch_df = pd.DataFrame({'review': lines})
            else:
                # Universal fallback try CSV or line reader
                try:
                    batch_df = pd.read_csv(uploaded_file)
                except Exception:
                    lines = uploaded_file.getvalue().decode('utf-8', errors='ignore').splitlines()
                    lines = [l.strip() for l in lines if l.strip()]
                    batch_df = pd.DataFrame({'review': lines})

            if batch_df is not None and not batch_df.empty:
                st.success(f"Successfully loaded `{filename}` with **{len(batch_df)} records**.")
                
                # Check for review column or allow selecting column
                columns = list(batch_df.columns)
                target_col = 'review'
                
                if 'review' not in columns:
                    target_col = st.selectbox("Select the column containing review text:", columns)

                if st.button("Run Batch Classification"):
                    with st.spinner("SentimentScope is processing all reviews..."):
                        batch_df['cleaned_review'] = batch_df[target_col].apply(preprocessor.clean_text)
                        
                        if model and vectorizer:
                            X_batch = vectorizer.transform(batch_df['cleaned_review'])
                            batch_df['Predicted_Sentiment'] = model.predict(X_batch)
                            batch_df['Predicted_Sentiment'] = batch_df['Predicted_Sentiment'].map({1: 'Positive', 0: 'Negative'})
                        else:
                            batch_df['Predicted_Sentiment'] = 'Positive (Demo)'

                        st.markdown("### 📊 Classification Preview")
                        st.dataframe(batch_df[[target_col, 'Predicted_Sentiment']].head(20))
                        
                        # Summary chart
                        counts = batch_df['Predicted_Sentiment'].value_counts()
                        st.bar_chart(counts)
                        
                        # Download output CSV
                        csv = batch_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "📥 Download Results as CSV",
                            csv,
                            f"SentimentScope_{filename}_Results.csv",
                            "text/csv"
                        )
            else:
                st.error("Uploaded file appears to be empty.")

        except Exception as e:
            st.error(f"Error parsing file `{filename}`: {e}")

# ------------------------------------------------------------------------------
# TAB 3: Model Architecture & Tech Stack
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("SentimentScope Architecture")
    st.markdown("""
    - **Preprocessing Engine**: HTML tag stripping, contraction expansion (`won't` → `will not`), sentiment-tuned stopword preservation (`not`, `no`, `never`), POS-tagged WordNet lemmatization.
    - **Vectorization**: TF-IDF Vectorization with sublinear scaling $1 + \log(TF)$ and unigrams + bigrams (`ngram_range=(1, 2)`).
    - **Classifier**: Benchmarked against Logistic Regression, Linear SVM, and Multinomial Naive Bayes.
    """)
