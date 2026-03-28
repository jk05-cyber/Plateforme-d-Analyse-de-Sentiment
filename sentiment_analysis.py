# =============================================================================
#  Analyse de Sentiment avec RNN / LSTM
#  Dataset : IMDB Movie Reviews (intégré dans Keras)
#  Mini-projet — Master Big Data & Cloud Computing
# =============================================================================

# ─────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, SpatialDropout1D, LSTM, Dense, Dropout
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc
)

# Reproductibilité
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version :", tf.__version__)

# ─────────────────────────────────────────────
# 2. HYPERPARAMÈTRES
# ─────────────────────────────────────────────
NUM_WORDS   = 10_000   # taille du vocabulaire
MAXLEN      = 200      # longueur max des séquences (tokens)
EMBED_DIM   = 128      # dimension des embeddings
LSTM_UNITS  = 64       # nombre d'unités LSTM
BATCH_SIZE  = 64
EPOCHS      = 10
LR          = 1e-3     # learning rate initial

# ─────────────────────────────────────────────
# 3. CHARGEMENT DU DATASET IMDB
# ─────────────────────────────────────────────
print("\n[1/6] Chargement du dataset IMDB...")
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=NUM_WORDS)

print(f"  Taille entraînement : {len(x_train)} reviews")
print(f"  Taille test         : {len(x_test)} reviews")
print(f"  Classes             : {np.unique(y_train)}  (0=négatif, 1=positif)")
print(f"  Distribution train  : {np.sum(y_train==0)} négatifs / {np.sum(y_train==1)} positifs")

# Exemple de review (sous forme d'indices)
word_index = imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

def decode_review(encoded_review):
    """Convertit une séquence d'indices en texte lisible."""
    return " ".join(
        reverse_word_index.get(i - 3, "?") for i in encoded_review
    )

print("\n  Exemple de review (train[0]) :")
print(" ", decode_review(x_train[0])[:200], "...")

# ─────────────────────────────────────────────
# 4. PRÉTRAITEMENT
# ─────────────────────────────────────────────
print("\n[2/6] Prétraitement des séquences...")

# Longueurs des reviews avant padding
lengths = [len(r) for r in x_train]
print(f"  Longueur moyenne des reviews : {np.mean(lengths):.0f} tokens")
print(f"  Longueur max                 : {np.max(lengths)} tokens")
print(f"  Longueur min                 : {np.min(lengths)} tokens")

# Padding / truncating à MAXLEN tokens
x_train_pad = pad_sequences(x_train, maxlen=MAXLEN, padding="post", truncating="post")
x_test_pad  = pad_sequences(x_test,  maxlen=MAXLEN, padding="post", truncating="post")

print(f"  Forme x_train après padding : {x_train_pad.shape}")
print(f"  Forme x_test  après padding : {x_test_pad.shape}")

# ─────────────────────────────────────────────
# 5. ARCHITECTURE DU MODÈLE LSTM
# ─────────────────────────────────────────────
print("\n[3/6] Construction du modèle LSTM...")

model = Sequential([
    # Couche d'embedding : apprend des représentations vectorielles des mots
    Embedding(input_dim=NUM_WORDS, output_dim=EMBED_DIM, input_length=MAXLEN),

    # Dropout spatial : désactive aléatoirement des feature maps entières
    SpatialDropout1D(0.2),

    # Cellule LSTM : capture les dépendances à long terme dans la séquence
    LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.2),

    # Couche dense intermédiaire
    Dense(32, activation="relu"),
    Dropout(0.5),

    # Sortie binaire (positif / négatif)
    Dense(1, activation="sigmoid"),
], name="LSTM_Sentiment")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ─────────────────────────────────────────────
# 6. ENTRAÎNEMENT
# ─────────────────────────────────────────────
print("\n[4/6] Entraînement...")

callbacks = [
    # Arrêt anticipé si la val_loss ne s'améliore plus pendant 3 epochs
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    # Réduction du learning rate si la val_loss stagne
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
]

history = model.fit(
    x_train_pad, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,   # 20 % du train → validation
    callbacks=callbacks,
    verbose=1,
)

# ─────────────────────────────────────────────
# 7. ÉVALUATION SUR LE JEU DE TEST
# ─────────────────────────────────────────────
print("\n[5/6] Évaluation sur le jeu de test...")

test_loss, test_acc = model.evaluate(x_test_pad, y_test, verbose=0)
print(f"\n  Test Loss     : {test_loss:.4f}")
print(f"  Test Accuracy : {test_acc:.4f}  ({test_acc*100:.2f} %)")

# Prédictions
y_pred_proba = model.predict(x_test_pad, verbose=0).flatten()
y_pred       = (y_pred_proba >= 0.5).astype(int)

# Rapport de classification
print("\n  Classification Report :")
print(classification_report(y_test, y_pred, target_names=["Négatif", "Positif"]))

# ─────────────────────────────────────────────
# 8. VISUALISATIONS
# ─────────────────────────────────────────────
print("\n[6/6] Génération des visualisations...")

os.makedirs("figures", exist_ok=True)

# ── 8.1 Distribution des longueurs de reviews ──────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(lengths, bins=60, color="#4C72B0", edgecolor="white", alpha=0.85)
ax.axvline(MAXLEN, color="red", linestyle="--", label=f"maxlen = {MAXLEN}")
ax.axvline(np.mean(lengths), color="orange", linestyle="--",
           label=f"moyenne = {np.mean(lengths):.0f}")
ax.set_title("Distribution des longueurs de reviews (train)", fontsize=13)
ax.set_xlabel("Nombre de tokens")
ax.set_ylabel("Fréquence")
ax.legend()
plt.tight_layout()
plt.savefig("figures/fig1_lengths.png", dpi=150)
plt.show()
print("  -> figures/fig1_lengths.png sauvegardée")

# ── 8.2 Courbes accuracy & loss ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

acc_train = history.history["accuracy"]
acc_val   = history.history["val_accuracy"]
loss_train = history.history["loss"]
loss_val   = history.history["val_loss"]
epochs_range = range(1, len(acc_train) + 1)

axes[0].plot(epochs_range, acc_train, "o-", label="Train", color="#4C72B0")
axes[0].plot(epochs_range, acc_val,   "s--", label="Validation", color="#DD8452")
axes[0].set_title("Accuracy par epoch", fontsize=13)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(epochs_range, loss_train, "o-", label="Train", color="#4C72B0")
axes[1].plot(epochs_range, loss_val,   "s--", label="Validation", color="#DD8452")
axes[1].set_title("Loss par epoch", fontsize=13)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Binary Cross-Entropy")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle("Courbes d'entraînement — LSTM Sentiment", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("figures/fig2_training_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("  -> figures/fig2_training_curves.png sauvegardée")

# ── 8.3 Matrice de confusion ────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Négatif", "Positif"],
    yticklabels=["Négatif", "Positif"],
    ax=ax
)
ax.set_title("Matrice de Confusion (jeu de test)", fontsize=13)
ax.set_xlabel("Prédiction")
ax.set_ylabel("Vraie classe")
plt.tight_layout()
plt.savefig("figures/fig3_confusion_matrix.png", dpi=150)
plt.show()
print("  -> figures/fig3_confusion_matrix.png sauvegardée")

# ── 8.4 Courbe ROC ──────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Classifieur aléatoire")
ax.fill_between(fpr, tpr, alpha=0.1, color="#4C72B0")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("Taux de Faux Positifs (FPR)")
ax.set_ylabel("Taux de Vrais Positifs (TPR)")
ax.set_title("Courbe ROC — LSTM Sentiment", fontsize=13)
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig4_roc_curve.png", dpi=150)
plt.show()
print(f"  -> figures/fig4_roc_curve.png sauvegardée  |  AUC = {roc_auc:.4f}")

# ── 8.5 Distribution des probabilités prédites ──────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(y_pred_proba[y_test == 0], bins=50, alpha=0.6,
        color="#DD8452", label="Vraie classe : Négatif")
ax.hist(y_pred_proba[y_test == 1], bins=50, alpha=0.6,
        color="#4C72B0", label="Vraie classe : Positif")
ax.axvline(0.5, color="red", linestyle="--", label="Seuil = 0.5")
ax.set_title("Distribution des probabilités prédites", fontsize=13)
ax.set_xlabel("P(Positif)")
ax.set_ylabel("Fréquence")
ax.legend()
plt.tight_layout()
plt.savefig("figures/fig5_proba_distribution.png", dpi=150)
plt.show()
print("  -> figures/fig5_proba_distribution.png sauvegardée")

# ─────────────────────────────────────────────
# 9. EXEMPLES DE PRÉDICTIONS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("EXEMPLES DE PRÉDICTIONS SUR DES REVIEWS RÉELLES")
print("="*60)

LABEL_MAP = {0: "NÉGATIF", 1: "POSITIF"}

def predict_review(text, word_index, maxlen=MAXLEN, num_words=NUM_WORDS):
    """Prédit le sentiment d'une review textuelle brute."""
    # IMDB encodes with +3 offset: 0=pad, 1=<START>, 2=<OOV>, 3+=words
    tokens = [
        min(word_index.get(w.lower(), 2) + 3, num_words - 1)
        for w in text.split()
    ]
    padded = pad_sequences([tokens], maxlen=maxlen, padding="post", truncating="post")
    proba  = model.predict(padded, verbose=0)[0][0]
    label  = "POSITIF" if proba >= 0.5 else "NÉGATIF"
    return label, float(proba)

custom_reviews = [
    "This movie was absolutely fantastic! The acting was superb and the story kept me on the edge of my seat.",
    "Terrible film. Boring plot, bad acting, complete waste of time. I want my money back.",
    "It was an okay movie. Not great but not terrible either. Some scenes were good.",
    "One of the best movies I have ever seen. Masterpiece of modern cinema.",
    "I fell asleep halfway through. The story makes no sense and the characters are unlikeable.",
]

for i, review in enumerate(custom_reviews, 1):
    label, proba = predict_review(review, word_index)
    bar = "█" * int(proba * 20) + "░" * (20 - int(proba * 20))
    print(f"\n  Review {i} : \"{review[:70]}...\"" if len(review) > 70 else f"\n  Review {i} : \"{review}\"")
    print(f"  Prédiction : {label}  |  P(Positif) = {proba:.4f}")
    print(f"  [{bar}] {proba*100:.1f}%")

# Quelques exemples du jeu de test
print("\n" + "-"*60)
print("5 exemples tirés du jeu de test :")
print("-"*60)
sample_indices = np.random.choice(len(x_test), 5, replace=False)
for idx in sample_indices:
    decoded = decode_review(x_test[idx])[:120]
    true_label = LABEL_MAP[y_test[idx]]
    pred_label = LABEL_MAP[y_pred[idx]]
    proba      = y_pred_proba[idx]
    status     = "✓" if y_test[idx] == y_pred[idx] else "✗"
    print(f"\n  [{status}] Vrai : {true_label}  |  Prédit : {pred_label}  |  P={proba:.4f}")
    print(f"      Texte : {decoded}...")

# ─────────────────────────────────────────────
# 10. RÉSUMÉ FINAL
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("RÉSUMÉ DES PERFORMANCES")
print("="*60)
print(f"  Test Accuracy : {test_acc*100:.2f} %")
print(f"  AUC-ROC       : {roc_auc:.4f}")
print(f"  Test Loss     : {test_loss:.4f}")
tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
print(f"  Précision     : {precision:.4f}")
print(f"  Rappel        : {recall:.4f}")
print(f"  F1-Score      : {f1:.4f}")
print(f"\n  Figures sauvegardées dans : ./figures/")
print("="*60)

# ─────────────────────────────────────────────
# 11. SAUVEGARDE DU MODÈLE ET DU VOCABULAIRE
# ─────────────────────────────────────────────
print("\nSauvegarde du modèle et du vocabulaire...")
model.save("sentiment_model.keras")
print("  -> sentiment_model.keras sauvegardé")

with open("word_index.json", "w", encoding="utf-8") as f:
    json.dump(word_index, f)
print("  -> word_index.json sauvegardé")
print("\nVous pouvez maintenant lancer l'API : python app.py")
