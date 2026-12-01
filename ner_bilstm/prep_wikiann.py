import os
import pickle
from collections import Counter
import numpy as np
from datasets import load_dataset

SEED = 42
MAX_VOCAB = 40000
MAX_LEN = 64
DEFAULT_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]

def normalize_token(tok: str) -> str:
    return tok.strip().lower()

def encode_split(dataset_split, lang_code, word2idx, max_len):
    n = len(dataset_split)
    X = np.zeros((n, max_len), dtype=np.int32)
    y = np.zeros((n, max_len), dtype=np.int32)  # 0 == "O" tag
    langs = np.array([lang_code] * n)

    for i, row in enumerate(dataset_split):
        tokens = row["tokens"][:max_len]
        tags = row["ner_tags"][:max_len]
        for j, (tok, tag) in enumerate(zip(tokens, tags)):
            X[i, j] = word2idx.get(normalize_token(tok), 1)  # 1 == <UNK>
            y[i, j] = int(tag)
    return X, y, langs

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    print("Downloading WikiANN (French & Arabic) via unimelb-nlp/wikiann...")
    ds_fr = load_dataset("unimelb-nlp/wikiann", "fr")
    ds_ar = load_dataset("unimelb-nlp/wikiann", "ar")

    feat = ds_fr["train"].features["ner_tags"].feature
    tag_names = feat.names if hasattr(feat, "names") else DEFAULT_TAGS
    tag2idx = {name: idx for idx, name in enumerate(tag_names)}
    idx2tag = {idx: name for idx, name in enumerate(tag_names)}

    # Build vocabulary strictly from training splits (leak-free)
    counter = Counter()
    for split in (ds_fr["train"], ds_ar["train"]):
        for row in split:
            counter.update(normalize_token(t) for t in row["tokens"])

    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counter.most_common(MAX_VOCAB - 2):
        word2idx[word] = len(word2idx)
    idx2word = {idx: w for w, idx in word2idx.items()}

    # Encode and shuffle training split
    X_tr_fr, y_tr_fr, _ = encode_split(ds_fr["train"], "fr", word2idx, MAX_LEN)
    X_tr_ar, y_tr_ar, _ = encode_split(ds_ar["train"], "ar", word2idx, MAX_LEN)
    X_train = np.concatenate([X_tr_fr, X_tr_ar], axis=0)
    y_train = np.concatenate([y_tr_fr, y_tr_ar], axis=0)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    # Encode validation & test splits with language tracking
    X_va_fr, y_va_fr, l_va_fr = encode_split(ds_fr["validation"], "fr", word2idx, MAX_LEN)
    X_va_ar, y_va_ar, l_va_ar = encode_split(ds_ar["validation"], "ar", word2idx, MAX_LEN)
    X_val = np.concatenate([X_va_fr, X_va_ar], axis=0)
    y_val = np.concatenate([y_va_fr, y_va_ar], axis=0)
    lang_val = np.concatenate([l_va_fr, l_va_ar], axis=0)

    X_te_fr, y_te_fr, l_te_fr = encode_split(ds_fr["test"], "fr", word2idx, MAX_LEN)
    X_te_ar, y_te_ar, l_te_ar = encode_split(ds_ar["test"], "ar", word2idx, MAX_LEN)
    X_test = np.concatenate([X_te_fr, X_te_ar], axis=0)
    y_test = np.concatenate([y_te_fr, y_te_ar], axis=0)
    lang_test = np.concatenate([l_te_fr, l_te_ar], axis=0)

    np.savez_compressed(
        "data/wikiann_splits.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val, lang_val=lang_val,
        X_test=X_test, y_test=y_test, lang_test=lang_test,
    )

    vocab_artifact = {
        "word2idx": word2idx,
        "idx2word": idx2word,
        "tag2idx": tag2idx,
        "idx2tag": idx2tag,
        "max_len": MAX_LEN,
        "vocab_size": len(word2idx),
    }
    with open("artifacts/ner_vocab.pkl", "wb") as f:
        pickle.dump(vocab_artifact, f)

    print(f"Vocab size: {len(word2idx):,} | Tags: {tag_names}")
    print(f"WikiANN (FR+AR) ready -> Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

if __name__ == "__main__":
    main()