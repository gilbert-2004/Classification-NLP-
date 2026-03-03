import re
import string

import nltk
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)

STOPWORDS_FR = set(stopwords.words("french"))


def clean_text(text: str) -> str:
    """Nettoie et normalise un texte brut.

    Args:
        text: Texte brut à nettoyer.

    Returns:
        Texte nettoyé et normalisé (minuscules, sans chiffres, sans ponctuation,
        sans mots vides).
    """
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS_FR]
    return " ".join(tokens)
