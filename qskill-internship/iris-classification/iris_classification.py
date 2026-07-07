"""
Task 1: Iris Flower Classification
QSkill Internship - AI & ML Domain

Objective: Classify iris flowers into three species (Setosa, Versicolor,
Virginica) based on petal and sepal measurements.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    classification_report,
    confusion_matrix,
)

OUTPUT_DIR = "outputs"


def load_data():
    """Load the Iris dataset from scikit-learn into a DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df, iris.target_names


def explore_data(df):
    """Basic exploration + visualizations saved to outputs/."""
    print("Shape:", df.shape)
    print("\nClass balance:\n", df["species"].value_counts())
    print("\nSummary stats:\n", df.describe())

    sns.pairplot(df, hue="species", diag_kind="hist")
    plt.savefig(f"{OUTPUT_DIR}/pairplot.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.heatmap(df.drop(columns="species").corr(), annot=True, cmap="viridis")
    plt.title("Feature Correlation Heatmap")
    plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()


def train_and_evaluate(df, target_names):
    """Train multiple classifiers and compare performance."""
    X = df.drop(columns="species")
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro")
        results[name] = {"accuracy": acc, "precision": prec}

        print(f"\n=== {name} ===")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(classification_report(y_test, y_pred))

        cm = confusion_matrix(y_test, y_pred, labels=target_names)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_names, yticklabels=target_names,
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        fname = name.lower().replace(" ", "_")
        plt.savefig(f"{OUTPUT_DIR}/confusion_matrix_{fname}.png", dpi=150, bbox_inches="tight")
        plt.close()

    return results


def main():
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df, target_names = load_data()
    explore_data(df)
    results = train_and_evaluate(df, target_names)

    print("\n=== Summary ===")
    for name, metrics in results.items():
        print(f"{name}: accuracy={metrics['accuracy']:.4f}, precision={metrics['precision']:.4f}")


if __name__ == "__main__":
    main()
