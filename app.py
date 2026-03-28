# =============================================================================
#  API REST Flask — Analyse de Sentiment LSTM
#  Mini-projet — Master Big Data & Cloud Computing
#
#  Lancement :
#    .\venv311\Scripts\Activate.ps1
#    python app.py
#  Puis ouvrir : http://127.0.0.1:5000
# =============================================================================

import os
import re
import json
import time
import numpy as np
from flask import Flask, request, jsonify, render_template, Response

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from flask import Response

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
MODEL_PATH      = "sentiment_model.keras"
WORD_INDEX_PATH = "word_index.json"
MAXLEN          = 200
NUM_WORDS       = 10_000

app = Flask(__name__)

def safe_json_response(data):
    """Sérialise les types numpy/TF en JSON natif et retourne une Response Flask."""
    class NpEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):   return int(o)
            if isinstance(o, (np.floating,)):  return float(o)
            if isinstance(o, np.ndarray):      return o.tolist()
            return super().default(o)
    return Response(json.dumps(data, cls=NpEncoder), mimetype="application/json")

# ─────────────────────────────────────────────
# CHARGEMENT DU MODÈLE (une seule fois au démarrage)
# ─────────────────────────────────────────────
print("[API] Chargement du modèle LSTM...")
_load_start = time.time()

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"'{MODEL_PATH}' introuvable. Exécutez : python train_and_save.py"
    )
if not os.path.exists(WORD_INDEX_PATH):
    raise FileNotFoundError(
        f"'{WORD_INDEX_PATH}' introuvable. Exécutez : python train_and_save.py"
    )

model = tf.keras.models.load_model(MODEL_PATH)
with open(WORD_INDEX_PATH, "r", encoding="utf-8") as f:
    word_index = json.load(f)

_load_time   = time.time() - _load_start
_start_time  = time.time()
_req_count   = 0
print(f"[API] Modèle chargé en {_load_time:.2f}s — prêt sur http://127.0.0.1:5000")

# ─────────────────────────────────────────────
# UTILITAIRE — PRÉDICTION
# ─────────────────────────────────────────────
def predict_sentiment(text: str) -> dict:
    # Strip punctuation exactly as IMDB preprocessing does, then lowercase.
    # IMDB word_index is 1-based; imdb.load_data() encodes with +3 offset:
    #   0=padding, 1=<START>, 2=<OOV>, 3+=actual words
    # We must apply the same +3 shift when tokenizing custom text.
    clean_words = re.sub(r"[^a-zA-Z\s']", " ", text).lower().split()
    tokens = [
        min(word_index.get(w, 2) + 3, NUM_WORDS - 1)
        for w in clean_words
    ]
    if not tokens:
        tokens = [2]  # OOV
    padded    = pad_sequences([tokens], maxlen=MAXLEN, padding="post", truncating="post")
    proba     = float(model.predict(padded, verbose=0)[0][0])
    label     = "POSITIF" if proba >= 0.5 else "NÉGATIF"
    confidence = proba if proba >= 0.5 else 1.0 - proba
    return {
        "label":       label,
        "probability": round(proba, 4),
        "confidence":  f"{confidence * 100:.1f}%",
        "emoji":       "😊" if label == "POSITIF" else "😞",
        "color":       "#22c55e" if label == "POSITIF" else "#ef4444",
    }

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    POST /api/predict
    Body : {"text": "..."}
    """
    global _req_count
    _req_count += 1

    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": 'Corps JSON invalide. Attendu : {"text": "..."}'}), 400

    text = str(data["text"]).strip()
    if len(text) < 3:
        return jsonify({"error": "Texte trop court (minimum 3 caractères)."}), 400
    if len(text) > 5000:
        return jsonify({"error": "Texte trop long (maximum 5000 caractères)."}), 400

    t0     = time.time()
    result = predict_sentiment(text)
    result["latency_ms"]  = round((time.time() - t0) * 1000, 1)
    result["text_length"] = len(text.split())
    return jsonify(result)


@app.route("/api/health", methods=["GET"])
def api_health():
    """GET /api/health — état du serveur."""
    return jsonify({
        "status":          "ok",
        "model_loaded":    True,
        "uptime_seconds":  round(time.time() - _start_time, 1),
        "requests_served": _req_count,
        "model_path":      MODEL_PATH,
    })


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    """GET /api/model-info — métadonnées du modèle."""
    layers_info = [
        {
            "name":   layer.name,
            "type":   layer.__class__.__name__,
            "params": int(layer.count_params()),
        }
        for layer in model.layers
    ]
    return safe_json_response({
        "model_name":          str(model.name),
        "total_params":        int(model.count_params()),
        "trainable_params":    int(sum(int(np.prod(list(w.shape))) for w in model.trainable_weights)),
        "input_shape":         [None, MAXLEN],
        "vocabulary_size":     NUM_WORDS,
        "max_sequence_length": MAXLEN,
        "num_layers":          len(model.layers),
        "layers":              layers_info,
        "framework":           f"TensorFlow {tf.__version__}",
        "task":                "Binary Sentiment Classification (IMDB)",
        "classes":             ["NEGATIF (0)", "POSITIF (1)"],
    })


@app.route("/api/examples", methods=["GET"])
def api_examples():
    """GET /api/examples — reviews exemples."""
    examples = [
        "This movie was absolutely fantastic! The acting was superb and the story kept me on the edge of my seat.",
        "Terrible film. Boring plot, bad acting, complete waste of time. I want my money back.",
        "One of the best movies I have ever seen. A true masterpiece of modern cinema.",
        "I fell asleep halfway through. The story makes no sense and the characters are unlikeable.",
        "It was an okay movie. Not great but not terrible either. Some scenes were enjoyable.",
        "The cinematography was breathtaking and the performances were outstanding. Highly recommended!",
        "Avoid at all costs. The script is terrible, the direction is amateurish and the acting is painful to watch.",
    ]
    return jsonify({"examples": examples})


# ─────────────────────────────────────────────
# LANCEMENT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
