import pandas as pd
import numpy as np
import os
import sys
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
import pickle

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import TextPreprocessor

MAX_WORDS = 10000
MAX_LEN = 100
EMBED_DIM = 128


def build_model():
    model = Sequential([
        Embedding(MAX_WORDS, EMBED_DIM, input_length=MAX_LEN),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.4),
        Bidirectional(LSTM(32)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        loss="binary_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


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

    print("Tokenizing and padding sequences...")
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["clean_text"])
    sequences = tokenizer.texts_to_sequences(df["clean_text"])
    X = pad_sequences(sequences, maxlen=MAX_LEN, padding="post", truncating="post")
    y = df["target"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Building and training LSTM model...")
    model = build_model()
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_auc", mode="max", patience=3, restore_best_weights=True),
        ModelCheckpoint(os.path.join(model_dir, "lstm_model.h5"), monitor="val_auc", mode="max", save_best_only=True)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=32,
        callbacks=callbacks
    )

    with open(os.path.join(model_dir, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)

    print("LSTM model saved to models/lstm_model.h5")
    print("Tokenizer saved to models/tokenizer.pkl")
    return model, history


if __name__ == "__main__":
    train()
