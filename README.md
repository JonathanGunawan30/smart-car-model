
# Smart Car Offline ML Model

Lightweight TensorFlow Lite intent classification pipeline for translating Indonesian voice/text commands into JSON actions for the **Smart Car AI Controller** (Wemos D1 Mini ESP8266 + Android Kotlin).

## Project Structure

```text
smart-car-model/
├── generate_dataset.py     # Generates synthetic Indonesian command dataset (dataset.csv)
├── train_model.py          # Trains Keras model and exports TFLite artifacts
├── test_pipeline.py        # Tests clause splitting, intent prediction, and parameter extraction
└── output/                 # Exported files for Android assets
    ├── smartcar_intent.tflite
    ├── vocab.json
    └── labels.json
```

## Setup

1. **Create and activate a virtual environment (Python 3.9–3.11 recommended):**

   PowerShell

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**

   PowerShell

   ```powershell
   pip install tensorflow numpy
   ```

## Usage

Run the scripts in sequence:

PowerShell

```powershell
# 1. Generate dataset.csv (12,000 samples across 12 intents)
python generate_dataset.py

# 2. Train the model and export TFLite files to output/
python train_model.py

# 3. Run end-to-end inference tests
python test_pipeline.py
```

## Android Integration

Copy the generated files inside `output/` (`smartcar_intent.tflite`, `vocab.json`, and `labels.json`) into your Android project's `app/src/main/assets/` directory.
