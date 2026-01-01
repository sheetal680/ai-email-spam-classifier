import os
import string
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# Text preprocessing
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


# -----------------------------
# Load & parse dataset
# -----------------------------
DATA_PATH = "data/spam.csv"

labels = []
texts = []

with open(DATA_PATH, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue

        label, text = parts
        label = label.lower().strip()

        if label not in ("spam", "ham"):
            continue

        labels.append(1 if label == "spam" else 0)
        texts.append(clean_text(text))

df = pd.DataFrame({"label": labels, "text": texts})

print("Dataset size:", len(df))
print("Class distribution:")
print(df["label"].value_counts())

# -----------------------------
# Train / test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# -----------------------------
# Model training
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# -----------------------------
# Evaluation (internal)
# -----------------------------
y_pred = model.predict(X_test_tfidf)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save model & vectorizer
# -----------------------------
os.makedirs("model", exist_ok=True)

joblib.dump(vectorizer, "model/vectorizer.pkl")
joblib.dump(model, "model/spam_model.pkl")

print("\n✅ Model and vectorizer saved successfully.")
