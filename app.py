import streamlit as st
import joblib
import string

# -----------------------------
# Load model & vectorizer
# -----------------------------
vectorizer = joblib.load("model/vectorizer.pkl")
model = joblib.load("model/spam_model.pkl")


def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="AI Email Spam Detection", layout="centered")

st.title("📧 AI Email Spam Detection System")
st.write("Enterprise-grade AI system to detect spam emails with confidence.")

subject = st.text_input("Email Subject")
body = st.text_area("Email Body")

if st.button("Analyze Email"):
    full_text = clean_text(subject + " " + body)
    vectorized = vectorizer.transform([full_text])

    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized).max() * 100

    if prediction == 1:
        st.error(f"🚨 **SPAM**\n\nConfidence: **{probability:.2f}%**")
    else:
        st.success(f"✅ **NOT SPAM**\n\nConfidence: **{probability:.2f}%**")
