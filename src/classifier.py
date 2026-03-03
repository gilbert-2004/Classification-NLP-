import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocess import clean_text


class ProductClassifier:
    """Classifieur de produits basé sur TF-IDF + Régression Logistique."""

    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])

    def train(self, csv_path: str, text_col: str = "description", label_col: str = "categorie"):
        """Entraîne le modèle à partir d'un fichier CSV."""
        df = pd.read_csv(csv_path)
        self.pipeline.fit(df[text_col], df[label_col])

    def predict(self, text: str) -> str:
        """Prédit la catégorie d'un produit à partir de sa description."""
        return self.pipeline.predict([text])[0]

    def save(self, path: str):
        """Sauvegarde le modèle entraîné."""
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str) -> "ProductClassifier":
        """Charge un modèle sauvegardé."""
        obj = cls.__new__(cls)
        obj.pipeline = joblib.load(path)
        return obj
