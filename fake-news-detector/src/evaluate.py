import pandas as pd
import os
import sys
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import pickle

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import TextPreprocessor
from features import FeatureExtractor


def load_liar_dataset(path):
    cols = ["id", "label", "statement", "subject", "speaker", "job", "state",
            "party", "barely_true", "false", "half_true", "mostly_true",
            "pants_fire", "context"]
    df = pd.read_csv(path, sep="\t", names=cols)
    fake_labels = ["pants-fire", "false", "barely-true"]
    df["target"] = df["label"].apply(lambda x: 1 if x in fake_labels else 0)
    return df[["statement", "target"]].dropna()


def evaluate_svm():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "liar_dataset", "test.tsv")
    model_dir = os.path.join(base_dir, "models")

    print("Loading test data...")
    df = load_liar_dataset(data_path)
    print(f"Test samples: {len(df)}")

    pre = TextPreprocessor()
    df["clean_text"] = pre.transform(df["statement"].tolist())

    fe = FeatureExtractor(method="tfidf", max_features=5000)
    fe.load(os.path.join(model_dir, "feature_extractor.pkl"))
    X = fe.transform_tfidf(df["clean_text"])
    y = df["target"]

    model = joblib.load(os.path.join(model_dir, "svm_model.pkl"))
    preds = model.predict(X)

    print("\n=== SVM Evaluation on Test Set ===")
    print(classification_report(y, preds, target_names=["REAL", "FAKE"]))
    print(f"Accuracy: {accuracy_score(y, preds):.4f}")
    print(f"F1 Score: {f1_score(y, preds):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y, preds))


if __name__ == "__main__":
    evaluate_svm()
