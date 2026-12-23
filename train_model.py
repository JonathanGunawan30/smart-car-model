"""Train & export v2.5 pure FP32 Explicit Additive-Mask Transformer-CNN BIO Tagger."""

from __future__ import annotations

import json
import os
import random
from collections import Counter

import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema_fb

from text_utils import (
    BIO_LABELS,
    CHAR_BUCKETS,
    INTENTS,
    MAX_SEQ_LEN,
    MAX_SUBWORDS,
    NUM_ID,
    NUM_TOKEN,
    OOV_ID,
    OOV_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    decode_bio_spans,
    encode_tokens,
    extract_subword_ids,
    fnv1a_bucket,
)

SEED = 42
EPOCHS = 28
BATCH_SIZE = 64
VAL_RATIO = 0.15
MIN_WORD_FREQ = 2
WORD_DROPOUT_RATE = 0.25
LABEL_SMOOTHING = 0.05
TOKEN_THRESHOLD = 0.50
SPAN_THRESHOLD = 0.60

D_MODEL = 64
NUM_HEADS = 4
HEAD_DIM = D_MODEL // NUM_HEADS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, "dataset_bio.jsonl")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, mode="r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_vocab(rows: list[dict], min_freq: int = MIN_WORD_FREQ) -> dict[str, int]:
    counter = Counter()
    for row in rows:
        for tok in row["model_tokens"]:
            if tok not in (PAD_TOKEN, OOV_TOKEN, NUM_TOKEN):
                counter[tok] += 1

    vocab = {
        PAD_TOKEN: PAD_ID,
        OOV_TOKEN: OOV_ID,
        NUM_TOKEN: NUM_ID,
    }
    for tok, freq in sorted(counter.items()):
        if freq >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> np.ndarray:
    positions = np.arange(max_len)[:, np.newaxis]
    dims = np.arange(d_model)[np.newaxis, :]
    angles = positions / np.power(10000.0, (2 * (dims // 2)) / float(d_model))
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe[np.newaxis, :, :]


def encode_dataset(rows: list[dict], vocab: dict[str, int], label_to_idx: dict[str, int]):
    n = len(rows)
    word_ids = np.zeros((n, MAX_SEQ_LEN), dtype=np.int32)
    subword_ids = np.zeros((n, MAX_SEQ_LEN, MAX_SUBWORDS), dtype=np.int32)
    y_bio = np.zeros((n, MAX_SEQ_LEN), dtype=np.int32)
    sample_weights = np.zeros((n, MAX_SEQ_LEN), dtype=np.float32)

    for i, row in enumerate(rows):
        m_tokens = row["model_tokens"][:MAX_SEQ_LEN]
        tags = row["tags"][:MAX_SEQ_LEN]
        w_arr, s_arr = encode_tokens(m_tokens, vocab, MAX_SEQ_LEN, MAX_SUBWORDS, CHAR_BUCKETS)
        word_ids[i] = w_arr
        subword_ids[i] = s_arr
        for t, tag in enumerate(tags):
            y_bio[i, t] = label_to_idx[tag]
            sample_weights[i, t] = 1.0

    return word_ids, subword_ids, y_bio, sample_weights


def stratified_split_indices(rows: list[dict], val_ratio: float, seed: int):
    rng = random.Random(seed)
    buckets: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        cat = row.get("category", "unknown")
        if cat == "single":
            first_b = next((t[2:] for t in row["tags"] if t.startswith("B-")), "NONE")
            key = f"single_{first_b}"
        else:
            key = cat
        buckets.setdefault(key, []).append(idx)

    train_idx, val_idx = [], []
    for _, indices in sorted(buckets.items()):
        rng.shuffle(indices)
        split = int(len(indices) * (1.0 - val_ratio))
        train_idx.extend(indices[:split])
        val_idx.extend(indices[split:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return np.array(train_idx), np.array(val_idx)


def build_model(vocab_size: int, num_labels: int) -> tf.keras.Model:
    word_in = tf.keras.Input(shape=(MAX_SEQ_LEN,), dtype="int32", name="word_ids")
    sub_in = tf.keras.Input(shape=(MAX_SEQ_LEN, MAX_SUBWORDS), dtype="int32", name="subword_ids")

    w_emb = tf.keras.layers.Embedding(vocab_size, 48, name="word_emb")(word_in)
    s_emb = tf.keras.layers.Embedding(CHAR_BUCKETS, 24, name="subword_emb")(sub_in)

    def masked_subword_pool(tensors):
        emb, ids = tensors
        s_mask = tf.expand_dims(tf.cast(tf.not_equal(ids, 0), tf.float32), axis=-1)
        summed = tf.reduce_sum(emb * s_mask, axis=2)
        counts = tf.maximum(tf.reduce_sum(s_mask, axis=2), 1.0)
        return summed / counts

    s_pool = tf.keras.layers.Lambda(masked_subword_pool, name="subword_pool")([s_emb, sub_in])
    x = tf.keras.layers.Concatenate(axis=-1, name="token_concat")([w_emb, s_pool])
    x = tf.keras.layers.Dense(
        D_MODEL,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="proj_64",
    )(x)
    x = tf.keras.layers.Dropout(0.20)(x)

    pe_const = tf.constant(sinusoidal_positional_encoding(MAX_SEQ_LEN, D_MODEL), dtype=tf.float32)
    x = tf.keras.layers.Lambda(lambda t: t + pe_const, name="add_pos_enc")(x)

    tok_mask = tf.keras.layers.Lambda(
        lambda ids: tf.cast(tf.not_equal(ids, PAD_ID), tf.float32),
        name="tok_mask",
    )(word_in)
    tok_mask_3d = tf.keras.layers.Lambda(lambda m: tf.expand_dims(m, -1), name="tok_mask_3d")(tok_mask)
    x = tf.keras.layers.Multiply()([x, tok_mask_3d])

    # Local phrase Conv1D block
    c1 = tf.keras.layers.Conv1D(D_MODEL, 3, padding="same", activation="relu", name="conv_local")(x)
    c1 = tf.keras.layers.Dropout(0.20)(c1)
    x = tf.keras.layers.LayerNormalization(name="ln_1")(x + c1)
    x = tf.keras.layers.Multiply()([x, tok_mask_3d])

    # Explicit Additive-Mask 4-Head Self-Attention (pure v1 TFLite ops, no SELECT_V2/-1e9!)
    q = tf.keras.layers.Dense(D_MODEL, name="attn_q")(x)
    k = tf.keras.layers.Dense(D_MODEL, name="attn_k")(x)
    v = tf.keras.layers.Dense(D_MODEL, name="attn_v")(x)

    def additive_mhsa(tensors):
        qq, kk, vv, mk = tensors

        def split_heads(t):
            t = tf.reshape(t, (-1, MAX_SEQ_LEN, NUM_HEADS, HEAD_DIM))
            return tf.transpose(t, (0, 2, 1, 3))

        qh, kh, vh = split_heads(qq), split_heads(kk), split_heads(vv)
        scores = tf.matmul(qh, kh, transpose_b=True) * (HEAD_DIM ** -0.5)
        key_bias = (1.0 - tf.reshape(mk, (-1, 1, 1, MAX_SEQ_LEN))) * (-10000.0)
        weights = tf.nn.softmax(scores + key_bias, axis=-1)
        ctx = tf.matmul(weights, vh)
        ctx = tf.transpose(ctx, (0, 2, 1, 3))
        return tf.reshape(ctx, (-1, MAX_SEQ_LEN, D_MODEL))

    att = tf.keras.layers.Lambda(additive_mhsa, name="additive_mhsa")([q, k, v, tok_mask])
    att = tf.keras.layers.Dense(D_MODEL, name="attn_out")(att)
    att = tf.keras.layers.Dropout(0.15)(att)
    x = tf.keras.layers.LayerNormalization(name="ln_2")(x + att)
    x = tf.keras.layers.Multiply()([x, tok_mask_3d])

    # Transformer FFN block
    ffn = tf.keras.layers.Dense(128, activation="relu", name="ffn_1")(x)
    ffn = tf.keras.layers.Dropout(0.25)(ffn)
    ffn = tf.keras.layers.Dense(D_MODEL, name="ffn_2")(ffn)
    x = tf.keras.layers.LayerNormalization(name="ln_3")(x + ffn)
    x = tf.keras.layers.Multiply()([x, tok_mask_3d])

    # Dilated Conv1D block for multi-word span boundaries
    c2 = tf.keras.layers.Conv1D(D_MODEL, 3, dilation_rate=2, padding="same", activation="relu", name="conv_dilated")(x)
    c2 = tf.keras.layers.Dropout(0.20)(c2)
    x = tf.keras.layers.LayerNormalization(name="ln_4")(x + c2)
    x = tf.keras.layers.Multiply()([x, tok_mask_3d])

    out = tf.keras.layers.Dense(num_labels, activation="softmax", name="bio_probs")(x)
    return tf.keras.Model(inputs=[word_in, sub_in], outputs=out, name="smartcar_bio_transformer_cnn_v2_5")


def make_datasets(w_train, s_train, y_train, sw_train, w_val, s_val, y_val, sw_val, num_labels: int):
    def apply_word_dropout(inputs, y_int, sw):
        w_ids, s_ids = inputs
        # Drop 25% of real non-num word tokens to <OOV> so subword stream learns genuine morphology!
        droppable = tf.logical_and(tf.not_equal(w_ids, PAD_ID), tf.not_equal(w_ids, NUM_ID))
        drop_mask = tf.logical_and(droppable, tf.random.uniform(tf.shape(w_ids)) < WORD_DROPOUT_RATE)
        dropped_w = tf.where(drop_mask, tf.fill(tf.shape(w_ids), tf.cast(OOV_ID, tf.int32)), w_ids)
        y_oh = tf.one_hot(y_int, depth=num_labels, dtype=tf.float32)
        return (dropped_w, s_ids), y_oh, sw

    def to_one_hot(inputs, y_int, sw):
        y_oh = tf.one_hot(y_int, depth=num_labels, dtype=tf.float32)
        return inputs, y_oh, sw

    train_ds = (
        tf.data.Dataset.from_tensor_slices(((w_train, s_train), y_train, sw_train))
        .shuffle(buffer_size=len(w_train), seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .map(apply_word_dropout, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices(((w_val, s_val), y_val, sw_val))
        .batch(128)
        .map(to_one_hot, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds


def extract_gold_spans(tags: list[str]) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    cur_intent = None
    cur_start = 0
    for i, tag in enumerate(tags):
        if tag == "O":
            if cur_intent is not None:
                spans.append((cur_start, i, cur_intent))
                cur_intent = None
        else:
            prefix, intent = tag.split("-", 1)
            if prefix == "B" or cur_intent != intent:
                if cur_intent is not None:
                    spans.append((cur_start, i, cur_intent))
                cur_intent = intent
                cur_start = i
    if cur_intent is not None:
        spans.append((cur_start, len(tags), cur_intent))
    return spans


def evaluate_predictions(val_rows: list[dict], probs: np.ndarray):
    total_toks = 0
    correct_toks = 0
    tp = fp = fn = 0
    exact_seq_matches = 0
    neg_total = 0
    neg_false_pos = 0
    label_to_idx = {lbl: i for i, lbl in enumerate(BIO_LABELS)}

    for row, row_probs in zip(val_rows, probs):
        gold_tags = row["tags"][:MAX_SEQ_LEN]
        raw_tokens = row["tokens"][:MAX_SEQ_LEN]
        pred_tags = []
        for t in range(len(gold_tags)):
            best_idx = int(np.argmax(row_probs[t]))
            total_toks += 1
            if best_idx == label_to_idx[gold_tags[t]]:
                correct_toks += 1
            pred_tags.append(BIO_LABELS[best_idx])

        gold_spans = set(extract_gold_spans(gold_tags))
        pred_spans = set(extract_gold_spans(pred_tags))
        tp += len(gold_spans & pred_spans)
        fp += len(pred_spans - gold_spans)
        fn += len(gold_spans - pred_spans)

        gold_intent_seq = [intent for _, _, intent in extract_gold_spans(gold_tags)]
        decoded = decode_bio_spans(
            raw_tokens, row_probs, BIO_LABELS, TOKEN_THRESHOLD, SPAN_THRESHOLD,
            recover_orphan_pause=False,
        )
        pred_intent_seq = [intent for _, intent, _ in decoded]
        if pred_intent_seq == gold_intent_seq:
            exact_seq_matches += 1

        if not gold_intent_seq:
            neg_total += 1
            if pred_intent_seq:
                neg_false_pos += 1

    tok_acc = correct_toks / max(1, total_toks)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    exact_acc = exact_seq_matches / max(1, len(val_rows))
    neg_fpr = neg_false_pos / max(1, neg_total)

    print("\n=== EVALUATION SUMMARY (VALIDATION SET) ===")
    print(f"Non-Pad Token Accuracy     : {tok_acc * 100:.2f}% ({correct_toks}/{total_toks})")
    print(f"Strict Span Precision      : {prec * 100:.2f}%")
    print(f"Strict Span Recall         : {rec * 100:.2f}%")
    print(f"Strict Span F1             : {f1 * 100:.2f}%")
    print(f"Full-Sentence Exact Match  : {exact_acc * 100:.2f}% ({exact_seq_matches}/{len(val_rows)})")
    print(f"Negative False-Positive %  : {neg_fpr * 100:.2f}% ({neg_false_pos}/{neg_total})")
    return {
        "token_accuracy": tok_acc,
        "span_precision": prec,
        "span_recall": rec,
        "span_f1": f1,
        "exact_match": exact_acc,
        "negative_fpr": neg_fpr,
    }


def inspect_flatbuffer_opcodes(tflite_bytes: bytes) -> list[tuple[str, int]]:
    fb_model = schema_fb.Model.GetRootAsModel(tflite_bytes, 0)
    names = {
        getattr(schema_fb.BuiltinOperator, k): k
        for k in dir(schema_fb.BuiltinOperator)
        if not k.startswith("_")
    }
    ops = []
    for i in range(fb_model.OperatorCodesLength()):
        code = fb_model.OperatorCodes(i)
        ops.append((names.get(code.BuiltinCode(), str(code.BuiltinCode())), code.Version()))
    return ops


def verify_no_nan_inf(tflite_bytes: bytes) -> None:
    interp = tf.lite.Interpreter(model_content=tflite_bytes, experimental_delegates=[], num_threads=1)
    interp.allocate_tensors()
    for d in interp.get_input_details():
        sample = np.zeros(d["shape"], dtype=d["dtype"])
        if len(d["shape"]) == 2:
            sample[0, 0] = NUM_ID
        interp.set_tensor(d["index"], sample)
    interp.invoke()

    out_arr = interp.get_tensor(interp.get_output_details()[0]["index"])
    if np.isnan(out_arr).any() or np.isinf(out_arr).any():
        raise RuntimeError("NaN/Inf detected in TFLite output tensor!")

    bad = []
    for td in interp.get_tensor_details():
        try:
            arr = interp.get_tensor(td["index"])
            if np.issubdtype(arr.dtype, np.floating) and (np.isnan(arr).any() or np.isinf(arr).any()):
                bad.append((td["name"], str(arr.dtype), arr.shape))
        except Exception:
            pass
    if bad:
        raise RuntimeError(f"NaN/Inf tensors detected in TFLite model: {bad}")
    print(f"TFLite NaN/Inf check passed (output range: [{float(out_arr.min()):.4f}, {float(out_arr.max()):.4f}])")


def main():
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Missing {DATASET_PATH}; run generate_dataset.py first.")

    rows = load_jsonl(DATASET_PATH)
    vocab = build_vocab(rows, min_freq=MIN_WORD_FREQ)
    label_to_idx = {lbl: i for i, lbl in enumerate(BIO_LABELS)}

    w_all, s_all, y_all, sw_all = encode_dataset(rows, vocab, label_to_idx)
    train_idx, val_idx = stratified_split_indices(rows, VAL_RATIO, SEED)

    print(f"Dataset rows : {len(rows)} (Train: {len(train_idx)}, Val: {len(val_idx)})")
    print(f"Vocab size   : {len(vocab)} tokens (min_freq={MIN_WORD_FREQ})")
    print(f"Char buckets : {CHAR_BUCKETS} | Word dropout: {WORD_DROPOUT_RATE} | Label smooth: {LABEL_SMOOTHING}")
    print(f"BIO labels   : {len(BIO_LABELS)}")

    model = build_model(vocab_size=len(vocab), num_labels=len(BIO_LABELS))
    print(f"Total params : {model.count_params():,}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.002),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )

    train_ds, val_ds = make_datasets(
        w_all[train_idx], s_all[train_idx], y_all[train_idx], sw_all[train_idx],
        w_all[val_idx], s_all[val_idx], y_all[val_idx], sw_all[val_idx],
        num_labels=len(BIO_LABELS),
    )

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=2e-4, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )

    val_probs = model.predict([w_all[val_idx], s_all[val_idx]], batch_size=128, verbose=0)
    val_rows = [rows[i] for i in val_idx]
    metrics = evaluate_predictions(val_rows, val_probs)

    # Pure float32 Builtin Ops export (NO float16 DEQUANTIZE, NO SELECT_V2/-1e9!)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_bytes = converter.convert()

    ops = inspect_flatbuffer_opcodes(tflite_bytes)
    bad_ops = [
        op for op in ops
        if op[0] in ("CUSTOM", "DELEGATE", "DEQUANTIZE") or op[0].startswith("STABLEHLO")
    ]
    print(f"\nTFLite ops ({len(ops)}): {ops}")
    if bad_ops:
        raise RuntimeError(f"Unsupported or quantized ops detected: {bad_ops}")

    verify_no_nan_inf(tflite_bytes)

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_details = [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in interp.get_input_details()]
    out_details = [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in interp.get_output_details()]
    print(f"TFLite inputs : {in_details}")
    print(f"TFLite outputs: {out_details}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tflite_path = os.path.join(OUTPUT_DIR, "smartcar_intent.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_bytes)

    vocab_path = os.path.join(OUTPUT_DIR, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    bio_labels_path = os.path.join(OUTPUT_DIR, "bio_labels.json")
    with open(bio_labels_path, "w", encoding="utf-8") as f:
        json.dump(BIO_LABELS, f, ensure_ascii=False, indent=2)

    labels_path = os.path.join(OUTPUT_DIR, "labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(sorted(INTENTS + ["UNKNOWN"]), f, ensure_ascii=False, indent=2)

    sample_words = ["lampunya", "belok", "forward", "headlights", "mundurin"]
    model_config = {
        "model_version": 2,
        "model_release": "2.5",
        "architecture": "Subword-Aware Additive-Mask Transformer-CNN BIO Sequence Tagger v2.5 (FP32)",
        "max_seq_len": MAX_SEQ_LEN,
        "max_subwords": MAX_SUBWORDS,
        "char_buckets": CHAR_BUCKETS,
        "pad_id": PAD_ID,
        "oov_id": OOV_ID,
        "num_id": NUM_ID,
        "token_threshold": TOKEN_THRESHOLD,
        "span_threshold": SPAN_THRESHOLD,
        "vocab_size": len(vocab),
        "num_bio_labels": len(BIO_LABELS),
        "metrics": {k: round(v, 5) for k, v in metrics.items()},
        "parity_fnv1a_samples": {
            "<maj": fnv1a_bucket("<maj", CHAR_BUCKETS),
            "maju": extract_subword_ids("maju", MAX_SUBWORDS, CHAR_BUCKETS),
            **{w: extract_subword_ids(w, MAX_SUBWORDS, CHAR_BUCKETS) for w in sample_words},
        },
    }
    config_path = os.path.join(OUTPUT_DIR, "model_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(model_config, f, ensure_ascii=False, indent=2)

    size_kb = len(tflite_bytes) / 1024.0
    print(f"\n[OK] Export complete:")
    print(f"  - {tflite_path} ({size_kb:.1f} KB)")
    print(f"  - {vocab_path}")
    print(f"  - {bio_labels_path}")
    print(f"  - {labels_path}")
    print(f"  - {config_path}")


if __name__ == "__main__":
    main()
