import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec


class FeatureExtractor:
    def __init__(self, method="tfidf", max_features=5000):
        self.method = method
        self.max_features = max_features
        self.vectorizer = None
        self.w2v_model = None

    def fit_tfidf(self, texts):
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        return self.vectorizer.fit_transform(texts)

    def transform_tfidf(self, texts):
        return self.vectorizer.transform(texts)

    def fit_word2vec(self, tokenized_texts, vector_size=100):
        self.w2v_model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=vector_size,
            window=5,
            min_count=2,
            workers=4,
            sg=1
        )
        return self._vectorize_w2v(tokenized_texts, vector_size)

    def _vectorize_w2v(self, tokenized_texts, vector_size):
        vectors = []
        for tokens in tokenized_texts:
            valid = [self.w2v_model.wv[t] for t in tokens if t in self.w2v_model.wv]
            vectors.append(np.mean(valid, axis=0) if valid else np.zeros(vector_size))
        return np.array(vectors)

    def save(self, path):
        joblib.dump({"vectorizer": self.vectorizer, "w2v": self.w2v_model}, path)

    def load(self, path):
        obj = joblib.load(path)
        self.vectorizer = obj["vectorizer"]
        self.w2v_model = obj["w2v"]
