import os
import joblib
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocess import TextPreprocessor


class FakeNewsPredictor:
    def __init__(self, model_type="svm"):
        self.model_type = model_type
        self.pre = TextPreprocessor()

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_dir = os.path.join(base_dir, "models")

        if model_type == "svm":
            self.model = joblib.load(os.path.join(model_dir, "svm_model.pkl"))
            fe = joblib.load(os.path.join(model_dir, "feature_extractor.pkl"))
            self.vectorizer = fe["vectorizer"]
        elif model_type == "lstm":
            self.model = load_model(os.path.join(model_dir, "lstm_model.h5"))
            with open(os.path.join(model_dir, "tokenizer.pkl"), "rb") as f:
                self.tokenizer = pickle.load(f)
            self.max_len = 100

    def predict(self, text: str) -> dict:
        clean = self.pre.clean_text(text)

        if self.model_type == "svm":
            X = self.vectorizer.transform([clean])
            prob = self.model.predict_proba(X)[0]
            label = "FAKE" if prob[1] > 0.5 else "REAL"
            confidence = float(max(prob))
        else:
            seq = self.tokenizer.texts_to_sequences([clean])
            padded = pad_sequences(seq, maxlen=self.max_len, padding="post")
            prob = float(self.model.predict(padded, verbose=0)[0][0])
            label = "FAKE" if prob > 0.5 else "REAL"
            confidence = prob if prob > 0.5 else 1 - prob

        return {
            "label": label,
            "confidence": round(confidence * 100, 2),
            "raw_text": text,
            "cleaned_text": clean
        }
