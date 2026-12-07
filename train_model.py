import csv
import json
import os
import random
from collections import Counter
import numpy as np
import tensorflow as tf

OUTPUT_DIR = "output"
DATASET_PATH = "dataset.csv"
EPOCHS = 35
BATCH_SIZE = 64
TEST_RATIO = 0.2
SEED = 42

def load_dataset(csv_path: str):
    texts, labels = [], []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"].strip())
            labels.append(row["intent"].strip())
    return texts, labels

def build_vocab(texts: list[str], min_freq: int = 1) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(t.split())

    vocab = {"<OOV>": 0}
    for token, freq in sorted(counter.items()):
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab

def vectorize_texts(texts: list[str], vocab: dict[str, int]) -> np.ndarray:
    """Mengubah teks menjadi matriks fitur L2-Normalized Bag-of-Words (float32)."""
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    oov_idx = vocab["<OOV>"]

    for i, text in enumerate(texts):
        tokens = text.split()
        if not tokens:
            continue
        for tok in tokens:
            idx = vocab.get(tok, oov_idx)
            X[i, idx] += 1.0
        norm = np.linalg.norm(X[i])
        if norm > 0:
            X[i] /= norm
    return X

def stratified_split(X: np.ndarray, y: np.ndarray, num_classes: int, test_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []

    for c in range(num_classes):
        c_indices = np.where(y == c)[0]
        rng.shuffle(c_indices)
        split_point = int(len(c_indices) * (1.0 - test_ratio))
        train_idx.extend(c_indices[:split_point])
        test_idx.extend(c_indices[split_point:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]

def print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, label_names: list[str]):
    num_classes = len(label_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    print("\n=== CONFUSION MATRIX (Baris = Aktual, Kolom = Prediksi) ===")
    header = "Intent".ljust(15) + " ".join(f"{i:>4}" for i in range(num_classes))
    print(header)
    print("-" * len(header))
    for i, name in enumerate(label_names):
        row_str = " ".join(f"{cm[i, j]:>4}" for j in range(num_classes))
        print(f"{i:02d}:{name:<12}{row_str}")

    print("\n=== AKURASI PER KELAS ===")
    for i, name in enumerate(label_names):
        total = cm[i].sum()
        correct = cm[i, i]
        acc = (correct / total * 100.0) if total > 0 else 0.0
        print(f"- {name:<13}: {correct:>4}/{total:<4} ({acc:.2f}%)")

def main():
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"File '{DATASET_PATH}' tidak ditemukan. Jalankan generate_dataset.py terlebih dahulu.")

    texts, raw_labels = load_dataset(DATASET_PATH)
    label_names = sorted(list(set(raw_labels)))
    label_to_idx = {name: i for i, name in enumerate(label_names)}
    y = np.array([label_to_idx[lbl] for lbl in raw_labels], dtype=np.int32)

    vocab = build_vocab(texts, min_freq=1)
    X = vectorize_texts(texts, vocab)

    X_train, y_train, X_test, y_test = stratified_split(
        X, y, num_classes=len(label_names), test_ratio=TEST_RATIO, seed=SEED
    )

    print(f"Total Sampel : {len(texts)} (Train: {len(X_train)}, Test: {len(X_test)})")
    print(f"Ukuran Vocab : {len(vocab)} token")
    print(f"Jumlah Kelas : {len(label_names)} -> {label_names}\n")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(vocab),), name="bow_input"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(label_names), activation="softmax", name="intent_probs")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.002),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print(f"\n=== HASIL EVALUASI DATA UJI ===")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc * 100:.2f}%")
    print_confusion_matrix(y_test, y_pred, label_names)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    tflite_path = os.path.join(OUTPUT_DIR, "smartcar_intent.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    vocab_path = os.path.join(OUTPUT_DIR, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    labels_path = os.path.join(OUTPUT_DIR, "labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)

    size_kb = os.path.getsize(tflite_path) / 1024.0
    print(f"\n[OK] Export selesai:")
    print(f"  - {tflite_path} ({size_kb:.2f} KB)")
    print(f"  - {vocab_path}")
    print(f"  - {labels_path}")

if __name__ == "__main__":
    main()