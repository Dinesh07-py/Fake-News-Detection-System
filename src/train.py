import json
import os
from datetime import datetime

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

DATA_PATH = os.path.join("data", "processed", "processed_news.csv")
MODELS_DIR = "models"
RESULTS_DIR = "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TFIDF_PARAMS = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 5,
    "max_df": 0.7,
    "stop_words": "english",
}


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    return df


def split_data(df: pd.DataFrame):
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def fit_vectorizer(X_train: pd.Series) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    vectorizer.fit(X_train)
    return vectorizer


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def evaluate_model(model, X_test_tfidf, y_test) -> dict:
    y_pred = model.predict(X_test_tfidf)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="FAKE"),
        "recall": recall_score(y_test, y_pred, pos_label="FAKE"),
        "f1_score": f1_score(y_test, y_pred, pos_label="FAKE"),
    }
    cm = confusion_matrix(y_test, y_pred, labels=["REAL", "FAKE"])
    return metrics, cm


def plot_confusion_matrix(cm, model_name: str, output_dir: str):
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["REAL", "FAKE"],
        yticklabels=["REAL", "FAKE"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    plt.savefig(os.path.join(output_dir, f"confusion_matrix_{safe_name}.png"), dpi=150)
    plt.close()


def plot_model_comparison(comparison_df: pd.DataFrame, output_dir: str):
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    plot_df = comparison_df.melt(
        id_vars="model", value_vars=metrics, var_name="metric", value_name="score"
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_df, x="model", y="score", hue="metric")
    plt.title("Model Performance Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)
    plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=150)
    plt.close()


def select_best_model(comparison_df: pd.DataFrame) -> str:
    max_f1 = comparison_df["f1_score"].max()
    close_models = comparison_df[
        (max_f1 - comparison_df["f1_score"]).abs() <= 0.002
    ]

    if len(close_models) == 1:
        return close_models.iloc[0]["model"]

    priority = [
        "Linear SVM",
        "Logistic Regression",
        "Multinomial Naive Bayes",
        "Random Forest",
    ]
    for model_name in priority:
        if model_name in close_models["model"].values:
            return model_name

    return close_models.iloc[0]["model"]


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading data...")
    df = load_data()
    print(f"Total records: {len(df)}")

    print("Splitting data (80/20, stratified, random_state=42)...")
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"Train class distribution:\n{y_train.value_counts()}")
    print(f"Test class distribution:\n{y_test.value_counts()}")

    print("\nFitting TF-IDF vectorizer on training data only...")
    vectorizer = fit_vectorizer(X_train)
    X_train_tfidf = vectorizer.transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"TF-IDF feature count: {len(vectorizer.get_feature_names_out())}")

    vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Vectorizer saved to {vectorizer_path}")

    models = get_models()
    results = []
    trained_models = {}
    confusion_matrices = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_tfidf, y_train)
        trained_models[name] = model

        metrics, cm = evaluate_model(model, X_test_tfidf, y_test)
        confusion_matrices[name] = cm
        print(f"{name} -> {metrics}")

        results.append({"model": name, **metrics})
        plot_confusion_matrix(cm, name, RESULTS_DIR)

    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df[
        ["model", "accuracy", "precision", "recall", "f1_score"]
    ]
    comparison_df = comparison_df.sort_values("f1_score", ascending=False).reset_index(
        drop=True
    )

    comparison_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\nModel comparison saved to {comparison_path}")
    print(comparison_df)

    plot_model_comparison(comparison_df, RESULTS_DIR)

    best_model_name = select_best_model(comparison_df)
    best_model = trained_models[best_model_name]
    best_metrics = comparison_df[comparison_df["model"] == best_model_name].iloc[0]

    print(f"\nBest model selected: {best_model_name}")

    best_model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(best_model, best_model_path)
    print(f"Best model saved to {best_model_path}")

    metadata = {
        "model_name": best_model_name,
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "vectorizer": {
            "type": "TfidfVectorizer",
            "path": vectorizer_path,
            "params": {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in TFIDF_PARAMS.items()
            },
            "vocabulary_size": len(vectorizer.get_feature_names_out()),
        },
        "evaluation_metrics": {
            "accuracy": float(best_metrics["accuracy"]),
            "precision": float(best_metrics["precision"]),
            "recall": float(best_metrics["recall"]),
            "f1_score": float(best_metrics["f1_score"]),
            "positive_class": "FAKE",
        },
        "train_test_split": {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_size_ratio": TEST_SIZE,
            "stratified": True,
        },
        "random_state": RANDOM_STATE,
        "note": (
            "This model performs news-text classification based on learned "
            "linguistic patterns in the training data. It does not verify "
            "facts and cannot determine objective truth."
        ),
    }

    metadata_path = os.path.join(MODELS_DIR, "best_model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")

    print("\nTraining pipeline complete.")


if __name__ == "__main__":
    main()
