import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import time
import pandas as pd
import os
import numpy as np

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Sentiment AI Cockpit", page_icon="🧠", layout="wide")


# --- STEP 1: LOAD MODEL (3-CLASS SUPPORT) ---
@st.cache_resource
def load_model():
    # We use RoBERTa because it supports: Negative (0), Neutral (1), Positive (2)
    model_name = "cardiffnlp/twitter-roberta-base-sentiment"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model


# --- STEP 6: ENHANCEMENT (Data Logging) ---
def log_result(text, label, score):
    file_path = "sentiment_history.csv"
    new_data = pd.DataFrame([[text, label, score]], columns=["Text", "Sentiment", "Confidence"])

    if not os.path.exists(file_path):
        new_data.to_csv(file_path, index=False)
    else:
        new_data.to_csv(file_path, mode='a', header=False, index=False)


# --- UI LAYOUT ---
st.title("🧠 MCert Sentiment Analysis AI (RoBERTa)")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Control Panel")
    st.info("Model: Twitter-RoBERTa (3-Class)")
    st.caption("Supports: Positive, Neutral, Negative")

    if st.button("Clear History"):
        if os.path.exists("sentiment_history.csv"):
            os.remove("sentiment_history.csv")
            st.toast("History cleared!")
            time.sleep(1)
            st.rerun()

# --- MAIN LOGIC ---
st.subheader("1. Input Analysis")
user_input = st.text_area("Enter text to analyze:", placeholder="e.g., The package weighs 5kg.", height=100)

# Predefined Examples
cols = st.columns(3)
with cols[0]:
    if st.button("Example 1: Positive"):
        user_input = "The product quality is amazing and shipping was fast!"
with cols[1]:
    if st.button("Example 2: Negative"):
        user_input = "I am very disappointed with the service. It was terrible."
with cols[2]:
    if st.button("Example 3: Neutral"):
        user_input = "The movie lasts for two hours and fifteen minutes."

# Analyze Button
if st.button("🚀 Run Sentiment Analysis", type="primary"):
    if user_input:
        tokenizer, model = load_model()

        # --- SIMULATED PROCESSING DELAYS ---
        with st.status("🔄 Processing...", expanded=True) as status:
            st.write("Tokenizing input text...")
            time.sleep(0.5)

            st.write("Running RoBERTa inference...")
            # 1. Encode text
            encoded_input = tokenizer(user_input, return_tensors='pt')

            # 2. Run Inference
            output = model(**encoded_input)

            # 3. Process Scores (Softmax to get %)
            scores = output[0][0].detach().numpy()
            scores = torch.nn.functional.softmax(torch.tensor(scores), dim=0).numpy()

            # 4. Map Labels (0: Negative, 1: Neutral, 2: Positive)
            labels = ['NEGATIVE', 'NEUTRAL', 'POSITIVE']
            ranking = np.argsort(scores)[::-1]  # Sort highest to lowest

            top_label = labels[ranking[0]]
            top_score = round(float(scores[ranking[0]]) * 100, 2)

            time.sleep(0.5)
            st.write("Formatting results...")
            time.sleep(0.5)

            status.update(label="✅ Analysis Complete", state="complete", expanded=False)

        # --- DISPLAY RESULTS ---
        st.markdown("### 📊 Results")

        # Color Coding
        if top_label == "POSITIVE":
            st.success(f"**Sentiment:** {top_label}")
        elif top_label == "NEGATIVE":
            st.error(f"**Sentiment:** {top_label}")
        else:
            st.warning(f"**Sentiment:** {top_label}")  # Yellow for Neutral

        st.metric("Confidence Score", f"{top_score}%")

        # Log Result
        log_result(user_input, top_label, top_score)

    else:
        st.warning("⚠️ Please enter some text first.")

# --- STEP 5: REFLECTION & HISTORY ---
st.markdown("---")
st.subheader("📝 Analysis History")

if os.path.exists("sentiment_history.csv"):
    df = pd.read_csv("sentiment_history.csv")
    st.dataframe(df.tail(5), use_container_width=True)
else:
    st.caption("No history available yet.")