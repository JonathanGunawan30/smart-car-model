# Smart Car Offline ML Model (v2.5)

Bilingual **Subword-Aware Additive-Mask Transformer-CNN BIO Sequence Tagger** for translating Indonesian, English, slang, and code-switched voice/text commands into ordered JSON actions for the **Smart Car AI Controller** (Wemos D1 Mini ESP8266 + Android Kotlin) without requiring conjunctions or commas.

## Architecture
- **Inputs:**
  - `word_ids` (`int32[1, 48]`): word vocabulary with `<PAD>=0`, `<OOV>=1`, `<NUM>=2`.
  - `subword_ids` (`int32[1, 48, 8]`): FNV-1a 32-bit hashed char 3/4-grams (`1..2047`, `0=PAD`) trained with 25% stochastic word dropout for OOV/typo/suffix robustness.
- **Backbone:** Word + masked-pooled subword embeddings -> sinusoidal positional encoding -> residual `Conv1D(64, k=3)` -> residual explicit additive-mask 4-head Self-Attention -> residual FFN (`128 -> 64`) -> residual dilated `Conv1D(64, k=3, dilation=2)` -> `Dense(31, softmax)` BIO tagger (15 intents incl. `MODE_SPIN`, `MODE_PATROL`, `AUTODIM_ON`, and `AUTODIM_OFF`, trained with label smoothing `0.05`).
- **Decoder Guardrails (v2.5):** Blocks stray `I-` promotion, parameter-only spans (`detik`, `1`, `meter`, `50 cm`, etc.), and pure negation+duration spans (`jangan 1 detik`, `bukan 2 meter`). Recovers orphaned `<num> <time_unit>` pauses between actions or after STT `"diam"` slips (`"di yang"`, `"di am"`, `"diyam"`) as `STOP` (`conf=0.75`), with negation and standalone-sentence guards. Uses overlapping sliding-window inference (`window=48, overlap=24`) so commands exceeding 48 tokens keep full interior context across boundaries.
- **Runtime:** Pure FP32 TFLite Builtin Ops (28 ops, no `DEQUANTIZE`/custom ops, `870.3 KB`, compatible with Android `tensorflow-lite:2.17.0` using direct `ByteBuffer`).

## Validation Metrics (v2.5, 58,934 sequences / 8,847 val)
- **Non-Pad Token Accuracy:** `99.83%` (`80894/81030`)
- **Strict Span Precision / Recall / F1:** `99.28%` / `99.43%` / `99.36%`
- **Full-Sentence Exact Match:** `99.36%` (`8790/8847`, raw BIO decoder without orphan-pause recovery)
- **Negative False-Positive Rate:** `0.41%` (`10/2467`)
- **Stress-Test Suite (`test_pipeline.py`):** `200/200` (`100.0%`), `0/61` negative false positives, `0/5` forced-OOV failures, avg latency `0.16 ms`.

## Project Structure

```text
smart-car-model/
├── text_utils.py           # Shared tokenizer, FNV-1a hashing, BIO decoder + guardrails, bilingual param extractor
├── generate_dataset.py     # Generates ~60k BIO sequences (dataset_bio.jsonl) for 15 intents + anti-hallucination guards
├── train_model.py          # Trains FP32 Transformer-CNN BIO model and exports TFLite artifacts
├── test_pipeline.py        # Stress-test + long-chain + STT-slip + forced-OOV subword suite
└── output/                 # Exported files for Android assets
    ├── smartcar_intent.tflite
    ├── vocab.json
    ├── bio_labels.json
    ├── labels.json
    └── model_config.json
```

## Usage

```powershell
# 1. Generate bilingual BIO dataset (~60,000 sequences)
.\.venv\Scripts\python.exe generate_dataset.py

# 2. Train the model, evaluate metrics, verify Builtin Ops, and export to output/
.\.venv\Scripts\python.exe train_model.py

# 3. Run the automated stress-test suite
.\.venv\Scripts\python.exe test_pipeline.py
```

## Android Integration

Copy all files inside `output/` (`smartcar_intent.tflite`, `vocab.json`, `bio_labels.json`, `labels.json`, `model_config.json`) into `smart-car-android/app/src/main/assets/`.
