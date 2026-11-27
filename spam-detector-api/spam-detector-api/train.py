"""Train the spam classifier and save it to model.joblib.

Usage:
    python train.py                      # uses data/spam.csv
    python train.py --data pad/naar.csv  # own dataset (columns: text,label with 1=spam, 0=ham)
"""
import argparse

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

MODEL_PATH = "model.joblib"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain the columns 'text' and 'label'")
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset="text")
    df["label"] = df["label"].astype(int)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/spam.csv")
    args = parser.parse_args()

    df = load_data(args.data)
    print(f"Loaded {len(df)} messages ({df['label'].sum()} spam, {(df['label'] == 0).sum()} ham)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, target_names=["ham", "spam"]))

    # Retrain on all data for the final model
    pipeline.fit(df["text"], df["label"])
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
