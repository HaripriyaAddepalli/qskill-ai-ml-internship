"""
Task 2: Spam Mail Detector
QSkill Internship - AI & ML Domain

Objective: Classify SMS/email messages as spam or ham (not spam) using
text preprocessing, TF-IDF features, and classic ML classifiers.

Dataset: SMS Spam Collection (UCI) — auto-downloaded if not present locally.
Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
"""

import os
import re
import string
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

OUTPUT_DIR = "outputs"
DATA_PATH = "data/spam.csv"
DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on",
    "for", "and", "or", "it", "this", "that", "you", "your", "i", "we",
    "at", "be", "as", "with", "have", "has", "had", "will", "would", "can",
    "my", "me", "so", "just", "but", "not", "if", "do", "did", "am",
}


def load_data():
    """Load SMS Spam Collection dataset, downloading if needed."""
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_URL, sep="\t", header=None, names=["label", "message"])
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)
    return df


def clean_text(text):
    """Lowercase, strip punctuation/numbers, remove stopwords."""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)


def explore_data(df):
    print("Shape:", df.shape)
    print("\nClass balance:\n", df["label"].value_counts())

    plt.figure(figsize=(5, 4))
    sns.countplot(x="label", data=df, hue="label", palette="Set2", legend=False)
    plt.title("Spam vs Ham Distribution")
    plt.savefig(f"{OUTPUT_DIR}/class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    df["msg_length"] = df["message"].str.len()
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x="msg_length", hue="label", bins=40, kde=True)
    plt.title("Message Length by Class")
    plt.savefig(f"{OUTPUT_DIR}/message_length_dist.png", dpi=150, bbox_inches="tight")
    plt.close()


def train_and_evaluate(df):
    df["clean_message"] = df["message"].apply(clean_text)
    y = df["label"].map({"ham": 0, "spam": 1})
    X = df["clean_message"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        results[name] = {"accuracy": acc, "precision": prec, "f1": f1}

        print(f"\n=== {name} ===")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Oranges",
            xticklabels=["ham", "spam"], yticklabels=["ham", "spam"],
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        fname = name.lower().replace(" ", "_")
        plt.savefig(f"{OUTPUT_DIR}/confusion_matrix_{fname}.png", dpi=150, bbox_inches="tight")
        plt.close()

    return results


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_data()
    explore_data(df)
    results = train_and_evaluate(df)

    print("\n=== Summary ===")
    for name, metrics in results.items():
        print(f"{name}: accuracy={metrics['accuracy']:.4f}, "
              f"precision={metrics['precision']:.4f}, f1={metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
