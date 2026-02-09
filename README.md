# 🛍️ Flipkart Product Classification

Application de classification automatique de produits e-commerce par IA.

## 🚀 Démo en ligne

🌐 [Voir la démo](https://flipkart-classification.onrender.com)

## 📊 Modèles

- **Image:** CNN (Keras) - Accuracy: 95%+
- **Texte:** SVM (Scikit-learn) - Accuracy: 92%+
- **Catégories:** 7
- **Images:** 224×224

## 🏗️ Installation locale
```bash
# Cloner
git clone https://github.com/gilbert-2004/Classification-NLP-.git
cd Classification-NLP-

# Installer dépendances
pip install -r requirements.txt

# Lancer
python main.py
```

Ouvrir: http://localhost:8000

## 📁 Structure
```
├── Models/                           # Modèles ML
│   ├── flipkart_best_classification_model.h5
│   ├── best_svm_model.pkl
│   ├── vectorizer.pkl
│   └── category_mapping.pkl
├── Images/                           # Icônes interface
├── main.py                          # API FastAPI
├── index.html                       # Interface web
└── requirements.txt                 # Dépendances
```

## 🌐 API Endpoints

- `GET /` - Interface web
- `GET /health` - État de santé
- `GET /categories` - Liste des catégories
- `POST /predict/image` - Prédiction par image
- `POST /predict/text` - Prédiction par texte

## 📝 Exemple d'utilisation
```python
import requests

# Prédiction image
files = {"file": open("product.jpg", "rb")}
response = requests.post("http://localhost:8000/predict/image", files=files)
print(response.json())

# Prédiction texte
data = {"text": "Cotton Baby Towel soft comfortable"}
response = requests.post("http://localhost:8000/predict/text", json=data)
print(response.json())
```

## 🛠️ Technologies

- Python 3.10
- FastAPI
- TensorFlow 2.15
- Scikit-learn
- Pillow

## 👨‍💻 Auteur

Gilbert - [GitHub](https://github.com/gilbert-2004)

## 📝 Licence

MIT License