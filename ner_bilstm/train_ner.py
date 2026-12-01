import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report

SEED = 42
BATCH_SIZE = 256
tf.keras.utils.set_random_seed(SEED)

def build_ner_model(arch: str, vocab_size: int, max_len: int, num_tags: int) -> keras.Model:
    inputs = keras.Input(shape=(max_len,), dtype="int32", name="token_ids")
    x = layers.Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True, name="word_emb")(inputs)
    x = layers.SpatialDropout1D(0.25)(x)

    if arch == "LSTM_NER":
        x = layers.LSTM(128, return_sequences=True)(x)
    elif arch == "BiGRU_NER":
        x = layers.Bidirectional(layers.GRU(96, return_sequences=True))(x)
    elif arch == "BiLSTM_NER":
        x = layers.Bidirectional(layers.LSTM(96, return_sequences=True))(x)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    x = layers.Dropout(0.35)(x)
    outputs = layers.TimeDistributed(layers.Dense(num_tags, activation="softmax"), name="bio_probs")(x)
    return keras.Model(inputs, outputs, name=arch)

def decode_sequences(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, idx2tag: dict):
    true_seqs, pred_seqs = [], []
    for i in range(len(X)):
        t_row, p_row = [], []
        for j in range(X.shape[1]):
            if X[i, j] == 0:  # Ignore <PAD> tokens
                continue
            t_row.append(idx2tag[int(y_true[i, j])])
            p_row.append(idx2tag[int(y_pred[i, j])])
        true_seqs.append(t_row)
        pred_seqs.append(p_row)
    return true_seqs, pred_seqs

def evaluate_ner(model: keras.Model, X_test: np.ndarray, y_test: np.ndarray, lang_test: np.ndarray, idx2tag: dict):
    t0 = time.perf_counter()
    probs = model.predict(X_test, batch_size=512, verbose=0)
    latency_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0
    preds = np.argmax(probs, axis=-1)

    true_all, pred_all = decode_sequences(X_test, y_test, preds, idx2tag)

    fr_mask = lang_test == "fr"
    ar_mask = lang_test == "ar"
    true_fr, pred_fr = decode_sequences(X_test[fr_mask], y_test[fr_mask], preds[fr_mask], idx2tag)
    true_ar, pred_ar = decode_sequences(X_test[ar_mask], y_test[ar_mask], preds[ar_mask], idx2tag)

    report = classification_report(true_all, pred_all, output_dict=True, zero_division=0)
    per_entity = {
        ent: round(float(report[ent]["f1-score"]) * 100, 2)
        for ent in ("PER", "ORG", "LOC")
        if ent in report
    }

    return {
        "params": int(model.count_params()),
        "overall_precision": round(float(precision_score(true_all, pred_all, zero_division=0)) * 100, 2),
        "overall_recall": round(float(recall_score(true_all, pred_all, zero_division=0)) * 100, 2),
        "overall_f1": round(float(f1_score(true_all, pred_all, zero_division=0)) * 100, 2),
        "french_f1": round(float(f1_score(true_fr, pred_fr, zero_division=0)) * 100, 2),
        "arabic_f1": round(float(f1_score(true_ar, pred_ar, zero_division=0)) * 100, 2),
        "entity_f1": per_entity,
        "latency_ms_per_sentence": round(float(latency_ms), 4),
    }

def main():
    data = np.load("data/wikiann_splits.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test, lang_test = data["X_test"], data["y_test"], data["lang_test"]

    with open("artifacts/ner_vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    vocab_size = vocab["vocab_size"]
    max_len = vocab["max_len"]
    idx2tag = vocab["idx2tag"]
    num_tags = len(idx2tag)

    architectures = ["LSTM_NER", "BiGRU_NER", "BiLSTM_NER"]
    results = {}
    rows = []

    for arch in architectures:
        print(f"\n--- Training {arch} on Bilingual WikiANN (FR + AR) ---")
        model = build_ner_model(arch, vocab_size, max_len, num_tags)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=2e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=8,
            callbacks=[early_stop],
            verbose=1,
        )

        metrics = evaluate_ner(model, X_test, y_test, lang_test, idx2tag)
        results[arch] = metrics
        rows.append({
            "Model": arch,
            "Params": metrics["params"],
            "Overall F1 (%)": metrics["overall_f1"],
            "French F1 (%)": metrics["french_f1"],
            "Arabic F1 (%)": metrics["arabic_f1"],
            "Precision (%)": metrics["overall_precision"],
            "Recall (%)": metrics["overall_recall"],
            "Latency (ms)": metrics["latency_ms_per_sentence"],
        })

        if arch in ("BiGRU_NER", "BiLSTM_NER"):
            model.save(f"artifacts/best_ner_{arch.lower().replace('_ner', '')}.keras")

    df_res = pd.DataFrame(rows)
    df_res.to_csv("artifacts/ner_comparison.csv", index=False)
    with open("artifacts/ner_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Bilingual NER Test Benchmark (seqeval Entity-Level F1) ===")
    print(df_res.to_string(index=False))

    # Plot Bilingual F1 Comparison
    x = np.arange(len(architectures))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    ax.bar(x - width, [results[a]["overall_f1"] for a in architectures], width, label="Overall F1")
    ax.bar(x, [results[a]["french_f1"] for a in architectures], width, label="French (FR) F1")
    ax.bar(x + width, [results[a]["arabic_f1"] for a in architectures], width, label="Arabic (AR) F1")
    ax.set_xticks(x)
    ax.set_xticklabels(architectures)
    ax.set_ylim(0, 100)
    ax.set_ylabel("seqeval Entity F1 (%)")
    ax.set_title("Bilingual NER Benchmark: Unidirectional LSTM vs. Bi-GRU vs. Bi-LSTM")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("artifacts/plots/ner_benchmark.png")
    plt.close()
    print("Saved NER models, CSV table, and benchmark plot to artifacts/.")

if __name__ == "__main__":
    main()