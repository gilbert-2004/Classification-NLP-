# Classification-Produits (NLP)

Projet de classification automatique de produits à l'aide du traitement du langage naturel (NLP).

## Description

Ce projet permet de classifier des produits à partir de leurs descriptions textuelles en utilisant des techniques de NLP et de machine learning.

## Structure du projet

```
Classification-Produits/
├── data/
│   ├── raw/          # Données brutes
│   └── processed/    # Données prétraitées
├── notebooks/        # Jupyter notebooks d'exploration et d'analyse
├── src/              # Code source principal
│   ├── __init__.py
│   ├── preprocess.py # Prétraitement des données
│   └── classifier.py # Modèle de classification
├── tests/            # Tests unitaires
├── requirements.txt  # Dépendances Python
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```python
from src.classifier import ProductClassifier

classifier = ProductClassifier()
classifier.train("data/processed/train.csv")
prediction = classifier.predict("Chaussures de sport pour homme taille 42")
print(prediction)
```

## Dépendances principales

- scikit-learn
- pandas
- numpy
- nltk
- joblib