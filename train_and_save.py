# =============================================================================
#  Script d'entraînement + sauvegarde du modèle (sans visualisations bloquantes)
#  Utiliser ce script pour (re)générer sentiment_model.keras et word_index.json
#  avant de lancer l'API Flask (app.py).
#
#  Usage :
#    .\venv311\Scripts\Activate.ps1
#    python train_and_save.py
# =============================================================================

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SpatialDropout1D, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED       = 42
NUM_WORDS  = 10_000
MAXLEN     = 200
EMBED_DIM  = 128
LSTM_UNITS = 64
BATCH_SIZE = 64
EPOCHS     = 10
LR         = 1e-3

np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 55)
print("  Entrainement LSTM - Analyse de Sentiment IMDB")
print("=" * 55)

# ── Données ────────────────────────────────────────────────
print("\n[1/4] Chargement du dataset IMDB...")
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=NUM_WORDS)
word_index = imdb.get_word_index()
print(f"      {len(x_train)} train / {len(x_test)} test")
import sys; sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

x_train_pad = pad_sequences(x_train, maxlen=MAXLEN, padding="post", truncating="post")
x_test_pad  = pad_sequences(x_test,  maxlen=MAXLEN, padding="post", truncating="post")
print(f"      Padding applique -> shape {x_train_pad.shape}")

# ── Modèle ─────────────────────────────────────────────────
print("\n[2/4] Construction du modele LSTM...")
model = Sequential([
    Embedding(NUM_WORDS, EMBED_DIM, input_length=MAXLEN),
    SpatialDropout1D(0.2),
    LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.2),
    Dense(32, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid"),
], name="LSTM_Sentiment")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── Entraînement ────────────────────────────────────────────
print("\n[3/4] Entrainement (jusqu'a 10 epochs, EarlyStopping patience=3)...")
callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
]
history = model.fit(
    x_train_pad, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1,
)

# ── Évaluation ──────────────────────────────────────────────
loss, acc = model.evaluate(x_test_pad, y_test, verbose=0)
print(f"\n  Test Accuracy : {acc*100:.2f} pct")
print(f"  Test Loss     : {loss:.4f}")

# ── Sauvegarde ──────────────────────────────────────────────
print("\n[4/4] Sauvegarde du modele et du vocabulaire...")
model.save("sentiment_model.keras")
with open("word_index.json", "w", encoding="utf-8") as f:
    json.dump(word_index, f)

print("  -> sentiment_model.keras sauvegarde")
print("  -> word_index.json sauvegarde")
print("\nTermine. Lancez maintenant : python app.py")
print("=" * 55)
