import json
import os
import re
import numpy as np
import tensorflow as tf

OUTPUT_DIR = "output"
CONFIDENCE_THRESHOLD = 0.65

MS_PER_METER = 2250.0
MS_PER_CM = 25.0
MS_PER_DEGREE = 700.0 / 90.0
DEFAULT_TURN_MS = 700

NUMBER_WORDS = {
    "nol": 0.0,
    "setengah": 0.5,
    "satu setengah": 1.5,
    "dua setengah": 2.5,
    "satu": 1.0,
    "dua": 2.0,
    "tiga": 3.0,
    "empat": 4.0,
    "lima": 5.0,
    "enam": 6.0,
    "tujuh": 7.0,
    "delapan": 8.0,
    "sembilan": 9.0,
    "sepuluh": 10.0,
    "sebelas": 11.0,
    "dua belas": 12.0,
    "lima belas": 15.0,
    "dua puluh": 20.0,
    "dua puluh lima": 25.0,
    "tiga puluh": 30.0,
    "empat puluh": 40.0,
    "empat puluh lima": 45.0,
    "lima puluh": 50.0,
    "enam puluh": 60.0,
    "tujuh puluh": 70.0,
    "delapan puluh": 80.0,
    "sembilan puluh": 90.0,
    "seratus": 100.0,
    "seratus dua puluh": 120.0,
    "seratus lima puluh": 150.0,
    "seratus delapan puluh": 180.0,
    "dua ratus": 200.0,
    "dua ratus dua puluh": 220.0,
    "dua ratus lima puluh": 250.0,
    "dua ratus lima puluh lima": 255.0,
}

def split_clauses(text: str) -> list[str]:
    """Memecah kalimat berantai berdasarkan kata hubung tanpa merusak angka desimal."""
    protected = re.sub(r"(\d),(\d)", r"\1.\2", text.lower().strip())
    pattern = r"\s*(?:,|\b(?:kemudian|lalu|terus|habis itu|abis itu|setelah itu|selanjutnya|dan)\b)\s*"
    parts = re.split(pattern, protected)
    return [p.strip() for p in parts if p.strip()]

def extract_numeric_value(clause: str) -> float | None:
    """Mengekstrak angka pertama dari klausa (mendukung digit desimal & kata bilangan)."""
    text = clause.lower().replace("°", " derajat ").replace("%", " persen ")

    digit_match = re.search(r"\b\d+(?:\.\d+)?\b", text)
    if digit_match:
        return float(digit_match.group(0))

    for word in sorted(NUMBER_WORDS.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}\b", text):
            return NUMBER_WORDS[word]

    return None

def normalize_for_model(clause: str) -> str:
    """Prapemrosesan identik dengan fase training & implementasi Kotlin."""
    text = clause.lower().strip()
    text = text.replace("°", " derajat ").replace("%", " persen ")

    for word in sorted(NUMBER_WORDS.keys(), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(word)}\b", " <NUM> ", text)

    text = re.sub(r"\b\d+(?:[.,]\d+)?\b", " <NUM> ", text)
    text = re.sub(r"[^\w\s<>]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_parameters(intent: str, clause: str) -> dict:
    """Mengonversi intent + parameter angka/satuan ke format JSON aksi Wemos."""
    text = clause.lower().replace("°", " derajat ").replace("%", " persen ")
    val = extract_numeric_value(text)

    if intent in ("FORWARD", "BACKWARD"):
        cmd = "forward" if intent == "FORWARD" else "backward"
        if val is None:
            return {"cmd": cmd}
        if re.search(r"\b(?:cm|centimeter|sentimeter)\b", text):
            dur = int(round(val * MS_PER_CM))
        elif re.search(r"\b(?:meter|m)\b", text):
            dur = int(round(val * MS_PER_METER))
        elif re.search(r"\bmenit\b", text):
            dur = int(round(val * 60000))
        else:
            dur = int(round(val * 1000))
        return {"cmd": cmd, "dur": max(100, dur)}

    if intent in ("LEFT", "RIGHT"):
        cmd = "left" if intent == "LEFT" else "right"
        if val is None:
            return {"cmd": cmd, "dur": DEFAULT_TURN_MS}
        if re.search(r"\b(?:detik|sekon)\b", text):
            dur = int(round(val * 1000))
        elif re.search(r"\bmenit\b", text):
            dur = int(round(val * 60000))
        else:
            dur = int(round(val * MS_PER_DEGREE))
        return {"cmd": cmd, "dur": max(100, dur)}

    if intent == "STOP":
        if val is None:
            return {"cmd": "stop"}
        if re.search(r"\bmenit\b", text):
            dur = int(round(val * 60000))
        else:
            dur = int(round(val * 1000))
        return {"cmd": "stop", "dur": max(100, dur)}

    if intent == "LIGHT_ON":
        return {"cmd": "light", "state": 1}

    if intent == "LIGHT_OFF":
        return {"cmd": "light", "state": 0}

    if intent == "MODE_MANUAL":
        return {"cmd": "mode", "val": 0}

    if intent == "MODE_AVOID":
        return {"cmd": "mode", "val": 1}

    if intent == "MODE_FOLLOW":
        return {"cmd": "mode", "val": 2}

    if intent == "SPEED_SET":
        if val is not None:
            if re.search(r"\bpersen\b", text):
                pct = max(0.0, min(100.0, val))
                pwm = int(round(100 + (pct / 100.0) * 155))
            else:
                pwm = int(round(max(100.0, min(255.0, val))))
            return {"cmd": "speed", "val": pwm}
        if any(k in text for k in ["pelan", "rendah", "kurangi"]):
            return {"cmd": "speed", "val": 120}
        if any(k in text for k in ["sedang", "normal", "standar"]):
            return {"cmd": "speed", "val": 180}
        return {"cmd": "speed", "val": 255}

    return {"cmd": "unknown"}

class OfflineSmartCarPipeline:
    def __init__(self, model_dir: str = OUTPUT_DIR):
        with open(os.path.join(model_dir, "vocab.json"), "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(os.path.join(model_dir, "labels.json"), "r", encoding="utf-8") as f:
            self.labels = json.load(f)

        self.interpreter = tf.lite.Interpreter(
            model_path=os.path.join(model_dir, "smartcar_intent.tflite")
        )
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def _vectorize(self, norm_text: str) -> np.ndarray:
        vec = np.zeros((1, len(self.vocab)), dtype=np.float32)
        oov_idx = self.vocab["<OOV>"]
        for tok in norm_text.split():
            vec[0, self.vocab.get(tok, oov_idx)] += 1.0
        norm = np.linalg.norm(vec[0])
        if norm > 0:
            vec[0] /= norm
        return vec

    def predict_clause(self, clause: str) -> tuple[str, float]:
        norm_text = normalize_for_model(clause)
        if not norm_text:
            return "UNKNOWN", 0.0

        vec = self._vectorize(norm_text)
        self.interpreter.set_tensor(self.input_details[0]["index"], vec)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.output_details[0]["index"])[0]

        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        intent = self.labels[best_idx]

        if confidence < CONFIDENCE_THRESHOLD:
            return "UNKNOWN", confidence
        return intent, confidence

    def process_command(self, full_text: str) -> dict:
        clauses = split_clauses(full_text)
        debug_steps = []
        actions = []

        for clause in clauses:
            intent, conf = self.predict_clause(clause)
            action = extract_parameters(intent, clause)
            debug_steps.append({
                "clause": clause,
                "intent": intent,
                "confidence": round(conf, 4),
                "action": action
            })
            if action.get("cmd") != "unknown":
                actions.append(action)

        return {
            "input": full_text,
            "steps": debug_steps,
            "actions": actions
        }

def main():
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    pipeline = OfflineSmartCarPipeline(OUTPUT_DIR)

    test_sentences = [
        "maju 1 meter kemudian diam 10 detik lalu belok kanan",
        "tolong nyalain lampu depan terus atur kecepatan 200 dan maju 50 cm dong",
        "coba mundur satu setengah meter habis itu belok kiri 45 derajat",
        "gas pol lurus 3 detik lalu rem",
        "aktifkan mode hindari rintangan ya mobil",
        "pindah ke mode ikuti saya sekarang",
        "matiin lampu terus balik ke mode manual",
        "kecepatan 50 persen lalu maju 20 cm",
        "halo apa kabar hari ini, lampu kamar mati",
        "maju terus pantang mundur"
    ]

    for sentence in test_sentences:
        result = pipeline.process_command(sentence)
        print("=" * 72)
        print(f"INPUT   : {result['input']}")
        for s in result["steps"]:
            print(f"  -> Klausa: '{s['clause']}' | Intent: {s['intent']} ({s['confidence']:.2f}) | Aksi: {s['action']}")
        print(f"ACTIONS : {json.dumps(result['actions'], ensure_ascii=False)}")

if __name__ == "__main__":
    main()