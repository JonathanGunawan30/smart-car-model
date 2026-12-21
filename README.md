# Smart Car Offline ML Model (v2.2)

Bilingual **Subword-Aware Additive-Mask Transformer-CNN BIO Sequence Tagger** for translating Indonesian, English, slang, and code-switched voice/text commands into ordered JSON actions for the **Smart Car AI Controller** (Wemos D1 Mini ESP8266 + Android Kotlin) without requiring conjunctions or commas.

## Architecture
- **Inputs:**
  - `word_ids` (`int32[1, 48]`): word vocabulary with `<PAD>=0`, `<OOV>=1`, `<NUM>=2`.
  - `subword_ids` (`int32[1, 48, 8]`): FNV-1a 32-bit hashed char 3/4-grams (`1..2047`, `0=PAD`) trained with 25% stochastic word dropout for OOV/typo/suffix robustness.
- **Backbone:** Word + masked-pooled subword embeddings -> sinusoidal positional encoding -> residual `Conv1D(64, k=3)` -> residual explicit additive-mask 4-head Self-Attention -> residual FFN (`128 -> 64`) -> residual dilated `Conv1D(64, k=3, dilation=2)` -> `Dense(23, softmax)` BIO tagger (trained with label smoothing `0.05`).
- **Decoder Guardrails (v2.2):** Blocks stray `I-` promotion and parameter-only spans (`detik`, `1`, `meter`, `50 cm`, etc.) and recovers orphaned `<num> <time_unit>` pauses between actions or after STT `"diam"` slips (`"di yang"`, `"di am"`, `"diyam"`) as `STOP` (`conf=0.75`), with negation and standalone-sentence guards.
- **Runtime:** Pure FP32 TFLite Builtin Ops (28 ops, no `DEQUANTIZE`/custom ops, `802.3 KB`, compatible with Android `tensorflow-lite:2.17.0` using direct `ByteBuffer`).

## Validation Metrics (v2.2, 45,995 sequences / 6,902 val)
- **Non-Pad Token Accuracy:** `99.89%`
- **Strict Span Precision / Recall / F1:** `99.66%` / `99.60%` / `99.63%`
- **Full-Sentence Exact Match:** `99.57%` (`6872/6902`, raw BIO decoder without orphan-pause recovery)
- **Negative False-Positive Rate:** `0.12%` (`2/1634`)
- **Stress-Test Suite (`test_pipeline.py`):** `118/121` (`97.5%`), `0/32` negative false positives, `0/5` forced-OOV failures, avg latency `0.12 ms`.

## Project Structure

```text
smart-car-model/
├── text_utils.py           # Shared tokenizer, FNV-1a hashing, BIO decoder + guardrails, bilingual param extractor
├── generate_dataset.py     # Generates ~46k BIO sequences (dataset_bio.jsonl) incl. 6-10 chains & orphan unit guard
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
# 1. Generate bilingual BIO dataset (~46,000 sequences)
.\.venv\Scripts\python.exe generate_dataset.py

# 2. Train the model, evaluate metrics, verify Builtin Ops, and export to output/
.\.venv\Scripts\python.exe train_model.py

# 3. Run the automated stress-test suite
.\.venv\Scripts\python.exe test_pipeline.py
```

## Android Integration

Copy all files inside `output/` (`smartcar_intent.tflite`, `vocab.json`, `bio_labels.json`, `labels.json`, `model_config.json`) into `smart-car-android/app/src/main/assets/`.
