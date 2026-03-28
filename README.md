# Analyse de Sentiment avec LSTM — Mini-Projet ML

**Master Big Data & Cloud Computing | Module Machine Learning**

Classification binaire de critiques de films (positif / négatif) à partir du dataset IMDB,
à l'aide d'un réseau de neurones récurrent de type LSTM entraîné avec TensorFlow/Keras.

---

## Structure du projet

```
ml/
├── sentiment_analysis.py   # Code complet du projet
├── rapport.md              # Rapport académique complet
├── requirements.txt        # Dépendances Python
├── README.md               # Ce fichier
└── figures/                # Généré automatiquement à l'exécution
    ├── fig1_lengths.png
    ├── fig2_training_curves.png
    ├── fig3_confusion_matrix.png
    ├── fig4_roc_curve.png
    └── fig5_proba_distribution.png
```

---

## Installation

> **IMPORTANT — Python 3.14 n'est pas supporté par TensorFlow.**
> Utilisez l'une des deux options ci-dessous.

---

### Option A — Google Colab (recommandée, sans installation)

1. Rendez-vous sur [https://colab.research.google.com](https://colab.research.google.com)
2. Cliquez sur **Fichier → Importer un notebook**
3. Importez le fichier `sentiment_analysis_colab.ipynb`
4. Activez le GPU : **Modifier → Paramètres du notebook → Accélérateur → GPU T4**
5. Cliquez sur **Exécution → Tout exécuter**

---

### Option B — Exécution locale (Python 3.11)

Python 3.11 est nécessaire car TensorFlow ne supporte pas encore Python 3.12+.

```powershell
# 1. Se placer dans le dossier du projet
cd C:\Users\jk\Desktop\ml

# 2. Activer l'environnement Python 3.11 (déjà créé)
.\venv311\Scripts\Activate.ps1

# 3. (Si venv311 n'existe pas) Le créer et installer les dépendances
py -3.11 -m venv venv311
.\venv311\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Exécution locale

```powershell
# Activer l'environnement puis lancer
.\venv311\Scripts\Activate.ps1
python sentiment_analysis.py
```

L'exécution complète prend **environ 5 à 10 minutes** sur CPU (selon la machine).

---

## Lancer l'API et l'interface web

Après avoir exécuté `sentiment_analysis.py` au moins une fois (pour générer `sentiment_model.keras`) :

```powershell
.\venv311\Scripts\Activate.ps1
python app.py
```

Puis ouvrir dans le navigateur : **http://127.0.0.1:5000**

### Endpoints de l'API REST

| Méthode | Route | Description |
|---|---|---|
| POST | `/api/predict` | `{"text": "..."}` → `{"label", "probability", "confidence"}` |
| GET | `/api/health` | État du serveur + uptime |
| GET | `/api/model-info` | Architecture, paramètres, framework |
| GET | `/api/examples` | Liste d'exemples de reviews |

Exemple d'appel direct à l'API :

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"text": "This movie was absolutely fantastic!"}'
```

---

## Ce que fait le script

| Étape | Description |
|---|---|
| Chargement | Dataset IMDB (50 000 reviews) via `keras.datasets` — aucun téléchargement manuel |
| Prétraitement | Tokenisation, padding à 200 tokens |
| Modèle | LSTM(64) + Embedding(128) + Dropout |
| Entraînement | 10 epochs max, EarlyStopping, ReduceLROnPlateau |
| Évaluation | Accuracy, AUC-ROC, matrice de confusion, F1-score |
| Visualisations | 5 figures sauvegardées dans `./figures/` |
| Prédictions | Exemples sur des reviews personnalisées et du jeu de test |

---

## Résultats typiques

| Métrique | Valeur attendue |
|---|---|
| Test Accuracy | ~86–88 % |
| AUC-ROC | ~0.93–0.95 |
| F1-Score | ~87–88 % |

---

## Rapport

Le rapport académique complet (introduction, état de l'art, méthodologie, résultats, conclusion,
perspectives) est disponible dans `rapport.md`.
Il peut être converti en PDF avec [Pandoc](https://pandoc.org/) ou visualisé directement dans VS Code / Cursor.

```powershell
# Conversion en PDF (nécessite Pandoc + LaTeX)
pandoc rapport.md -o rapport.pdf
```

---

## Architecture du modèle

```
Embedding(10000 → 128 dim)
        │
SpatialDropout1D(0.2)
        │
LSTM(64 unités, dropout=0.2)
        │
Dense(32, ReLU)
        │
Dropout(0.5)
        │
Dense(1, Sigmoid)  →  P(Positif)
```

**Paramètres entraînables : 1 331 777**
