import pandas as pd
import os
import sys
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report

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


def train():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "liar_dataset", "train.tsv")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    print("Loading LIAR dataset...")
    df = load_liar_dataset(data_path)
    print(f"Loaded {len(df)} samples")

    print("Preprocessing text...")
    pre = TextPreprocessor()
    df["clean_text"] = pre.transform(df["statement"].tolist())

    print("Extracting TF-IDF features...")
    fe = FeatureExtractor(method="tfidf", max_features=5000)
    X = fe.fit_tfidf(df["clean_text"])
    y = df["target"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training SVM with GridSearchCV...")
    param_grid = {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}
    grid = GridSearchCV(SVC(probability=True), param_grid, cv=3, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    preds = best_model.predict(X_val)
    print("\n=== SVM Classification Report ===")
    print(classification_report(y_val, preds, target_names=["REAL", "FAKE"]))

    joblib.dump(best_model, os.path.join(model_dir, "svm_model.pkl"))
    fe.save(os.path.join(model_dir, "feature_extractor.pkl"))
    print(f"Best params: {grid.best_params_}")
    print("SVM model saved to models/svm_model.pkl")


if __name__ == "__main__":
    train()
