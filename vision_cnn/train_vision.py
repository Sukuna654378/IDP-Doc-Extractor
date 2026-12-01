import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, f1_score

SEED = 42
BATCH_SIZE = 128
tf.keras.utils.set_random_seed(SEED)

def make_train_dataset(X, y):
    aug = keras.Sequential([
        layers.RandomRotation(0.06, fill_mode="constant", fill_value=0.0),
        layers.RandomTranslation(0.06, 0.06, fill_mode="constant", fill_value=0.0),
        layers.RandomZoom(0.06, fill_mode="constant", fill_value=0.0),
    ])
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.shuffle(len(X), seed=SEED).batch(BATCH_SIZE)
    ds = ds.map(lambda imgs, lbls: (aug(imgs, training=True), lbls), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

def build_custom_cnn(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(32, 32, 1), name="glyph_input")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.20)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="last_conv")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    return keras.Model(inputs, outputs, name="Custom_ArabicCNN")

def build_mobilenetv2(num_classes: int):
    inputs = keras.Input(shape=(32, 32, 1), name="glyph_input")
    x = layers.Resizing(64, 64)(inputs)
    x = layers.Concatenate(axis=-1)([x, x, x])
    x = layers.Rescaling(scale=2.0, offset=-1.0)(x)

    base = keras.applications.MobileNetV2(
        input_shape=(64, 64, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inputs, outputs, name="MobileNetV2_Transfer")
    return model, base

def compute_gradcam(model: keras.Model, img_single: np.ndarray, conv_layer_name: str = "last_conv"):
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(conv_layer_name).output, model.output],
    )
    img_batch = tf.convert_to_tensor(img_single[np.newaxis, ...], dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_batch, training=False)
        if isinstance(conv_outputs, (list, tuple)):
            conv_outputs = conv_outputs[0]
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        pred_idx = int(tf.argmax(preds[0]))
        confidence = float(preds[0, pred_idx])
        loss = preds[:, pred_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0) / (tf.reduce_max(heatmap) + 1e-8)

    # Upsample 8x8 Grad-CAM map back to 32x32 glyph resolution
    heatmap_up = tf.image.resize(heatmap[..., tf.newaxis], (32, 32)).numpy().squeeze()
    return heatmap_up, pred_idx, confidence

def evaluate_vision_model(model: keras.Model, X_test: np.ndarray, y_test: np.ndarray):
    t0 = time.perf_counter()
    probs = model.predict(X_test, batch_size=256, verbose=0)
    elapsed_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0
    preds = np.argmax(probs, axis=1)
    return {
        "params": int(model.count_params()),
        "test_accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
        "test_macro_f1": round(float(f1_score(y_test, preds, average="macro")) * 100, 2),
        "latency_ms_per_sample": round(float(elapsed_ms), 4),
    }

def main():
    data = np.load("data/ahcd_splits.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    with open("artifacts/ahcd_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_classes = meta["num_classes"]
    class_names = meta["class_names"]

    train_ds = make_train_dataset(X_train, y_train)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=4, restore_best_weights=True
    )

    # 1. Train Custom 2D-CNN
    print("\n--- Training Custom 2D-CNN on AHCD ---")
    cnn_model = build_custom_cnn(num_classes)
    cnn_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    hist_cnn = cnn_model.fit(
        train_ds,
        validation_data=(X_val, y_val),
        epochs=20,
        callbacks=[early_stop],
        verbose=1,
    )
    cnn_model.save("artifacts/best_vision_custom_cnn.keras")
    cnn_metrics = evaluate_vision_model(cnn_model, X_test, y_test)
    print("Custom CNN Test Metrics:", cnn_metrics)

    # 2. Train Transfer Learning (MobileNetV2: Warmup + Fine-Tune)
    print("\n--- Training MobileNetV2 Transfer Learning on AHCD ---")
    mob_model, mob_base = build_mobilenetv2(num_classes)
    mob_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    hist_mob_1 = mob_model.fit(
        train_ds,
        validation_data=(X_val, y_val),
        epochs=8,
        verbose=1,
    )

    mob_base.trainable = True
    for layer in mob_base.layers[:-30]:
        layer.trainable = False

    mob_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    hist_mob_2 = mob_model.fit(
        train_ds,
        validation_data=(X_val, y_val),
        epochs=10,
        callbacks=[early_stop],
        verbose=1,
    )
    mob_model.save("artifacts/best_vision_mobilenetv2.keras")
    mob_metrics = evaluate_vision_model(mob_model, X_test, y_test)
    print("MobileNetV2 Test Metrics:", mob_metrics)

    # Save metrics summary
    summary = {
        "Custom_ArabicCNN": cnn_metrics,
        "MobileNetV2_Transfer": mob_metrics,
    }
    with open("artifacts/vision_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save 1 test glyph per class (28 samples) for live Streamlit Grad-CAM demos
    demo_imgs, demo_lbls = [], []
    for c in range(num_classes):
        idx = int(np.where(y_test == c)[0][0])
        demo_imgs.append(X_test[idx])
        demo_lbls.append(y_test[idx])
    np.savez_compressed(
        "artifacts/vision_demo_samples.npz",
        X_demo=np.stack(demo_imgs, axis=0),
        y_demo=np.asarray(demo_lbls, dtype=np.int32),
    )

    # Plot Learning Curves Comparison
    mob_val_acc = hist_mob_1.history["val_accuracy"] + hist_mob_2.history["val_accuracy"]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(hist_cnn.history["val_accuracy"], label=f"Custom 2D-CNN (Test: {cnn_metrics['test_accuracy']}%)", linewidth=2)
    ax.plot(mob_val_acc, label=f"MobileNetV2 Transfer (Test: {mob_metrics['test_accuracy']}%)", linewidth=2)
    ax.axvline(len(hist_mob_1.history["val_accuracy"]) - 1, color="gray", linestyle="--", alpha=0.6, label="MobileNetV2 Unfreeze")
    ax.set_title("AHCD Validation Accuracy: Custom 2D-CNN vs. MobileNetV2")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("artifacts/plots/vision_benchmark.png")
    plt.close()

    # Plot Grad-CAM Visual Explainability Grid (8 test characters)
    fig, axes = plt.subplots(2, 8, figsize=(15, 4.5), dpi=150)
    for col in range(8):
        sample_idx = col * 3
        img = demo_imgs[sample_idx]
        true_lbl = class_names[demo_lbls[sample_idx]].split(" ")[1]
        heatmap, pred_idx, conf = compute_gradcam(cnn_model, img, "last_conv")
        pred_lbl = class_names[pred_idx].split(" ")[1]

        axes[0, col].imshow(img.squeeze(), cmap="gray")
        axes[0, col].set_title(f"True: {true_lbl}", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(img.squeeze(), cmap="gray")
        axes[1, col].imshow(heatmap, cmap="jet", alpha=0.50)
        axes[1, col].set_title(f"{pred_lbl} ({conf*100:.0f}%)", fontsize=9)
        axes[1, col].axis("off")

    plt.suptitle("Grad-CAM Stroke Attribution on AHCD Test Glyphs (Custom 2D-CNN)", fontsize=12)
    plt.tight_layout()
    plt.savefig("artifacts/plots/vision_gradcam_grid.png")
    plt.close()
    print("Saved models, metrics, and Grad-CAM plots to artifacts/.")

if __name__ == "__main__":
    main()