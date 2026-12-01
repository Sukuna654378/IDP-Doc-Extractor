import os
import re
import glob
import json
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
IMG_SIZE = 32

ARABIC_CLASSES = [
    "أ (Alef)", "ب (Beh)", "ت (Teh)", "ث (Theh)", "ج (Jeem)", "ح (Hah)", "خ (Khah)",
    "د (Dal)", "ذ (Thal)", "ر (Reh)", "ز (Zain)", "س (Seen)", "ش (Sheen)", "ص (Sad)",
    "ض (Dad)", "ط (Tah)", "ظ (Zah)", "ع (Ain)", "غ (Ghain)", "ف (Feh)", "ق (Qaf)",
    "ك (Kaf)", "ل (Lam)", "م (Meem)", "ن (Noon)", "ه (Heh)", "و (Waw)", "ي (Yeh)"
]

def download_ahcd_dir() -> str:
    # Primary: public KaggleHub mirror (no API key required for public datasets)
    try:
        import kagglehub
        print("Downloading AHCD via kagglehub (mloey1/ahcd1)...")
        path = kagglehub.dataset_download("mloey1/ahcd1")
        if glob.glob(os.path.join(path, "**", "*.csv"), recursive=True):
            return path
    except Exception as e:
        print(f"KaggleHub fallback triggered: {e}")

    # Secondary: extract direct archive URL from Hugging Face's legacy script
    raw_dir = os.path.join("data", "ahcd_raw")
    os.makedirs(raw_dir, exist_ok=True)
    script_url = "https://huggingface.co/datasets/galilai-group/arabic-characters/raw/main/arabic-characters.py"
    script_txt = urllib.request.urlopen(script_url).read().decode("utf-8")
    urls = re.findall(r"https?://[^\s\"']+\.zip", script_txt)
    if not urls:
        raise RuntimeError("Could not locate AHCD archive URL.")

    zip_path = os.path.join(raw_dir, "ahcd.zip")
    print(f"Downloading AHCD archive from {urls[0]}...")
    urllib.request.urlretrieve(urls[0], zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return raw_dir

def find_csv(base_dir: str, pattern: str) -> str:
    matches = glob.glob(os.path.join(base_dir, "**", f"*{pattern}*.csv"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"Missing AHCD CSV matching '{pattern}' inside {base_dir}")
    return matches[0]

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    base_dir = download_ahcd_dir()
    tr_x = pd.read_csv(find_csv(base_dir, "TrainImages"), header=None).values
    tr_y = pd.read_csv(find_csv(base_dir, "TrainLabel"), header=None).values.ravel()
    te_x = pd.read_csv(find_csv(base_dir, "TestImages"), header=None).values
    te_y = pd.read_csv(find_csv(base_dir, "TestLabel"), header=None).values.ravel()

    X_raw = np.concatenate([tr_x, te_x], axis=0).astype(np.float32) / 255.0
    y = np.concatenate([tr_y, te_y], axis=0).astype(np.int32)

    # Reshape MATLAB column-major vectors to upright 32x32x1 grayscale images
    X = np.transpose(X_raw.reshape(-1, IMG_SIZE, IMG_SIZE), (0, 2, 1))[..., np.newaxis]

    # Convert 1-indexed AHCD labels (1..28) to 0..27
    if y.min() == 1 and y.max() == 28:
        y = y - 1

    # Leak-free 70 / 15 / 15 stratified split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    np.savez_compressed(
        "data/ahcd_splits.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )

    meta = {
        "num_classes": len(ARABIC_CLASSES),
        "img_size": IMG_SIZE,
        "class_names": ARABIC_CLASSES,
        "splits": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
    }
    with open("artifacts/ahcd_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"AHCD ready -> Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

if __name__ == "__main__":
    main()