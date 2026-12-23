"""Expanded stress-test & Forced-OOV verification suite for v2.5 Transformer-CNN BIO Tagger."""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import tensorflow as tf

from text_utils import (
    OOV_ID,
    WINDOW_OVERLAP,
    decode_bio_spans,
    encode_tokens,
    extract_parameters,
    extract_subword_ids,
    stitch_windowed_probs,
    tokenize_sequence,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")


class SmartCarSequencePipeline:
    def __init__(self, model_dir: str = OUTPUT_DIR):
        with open(os.path.join(model_dir, "vocab.json"), "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(os.path.join(model_dir, "bio_labels.json"), "r", encoding="utf-8") as f:
            self.bio_labels = json.load(f)
        with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.max_seq_len = int(self.config["max_seq_len"])
        self.max_subwords = int(self.config["max_subwords"])
        self.char_buckets = int(self.config["char_buckets"])
        self.token_threshold = float(self.config["token_threshold"])
        self.span_threshold = float(self.config["span_threshold"])

        model_path = os.path.join(model_dir, "smartcar_intent.tflite")
        self.model_size_kb = os.path.getsize(model_path) / 1024.0
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        in_details = self.interpreter.get_input_details()
        self.word_input_idx = None
        self.subword_input_idx = None
        for d in in_details:
            name = d["name"].lower()
            shape = d["shape"]
            if "subword" in name or len(shape) == 3:
                self.subword_input_idx = d["index"]
            elif "word" in name or len(shape) == 2:
                self.word_input_idx = d["index"]

        if self.word_input_idx is None or self.subword_input_idx is None:
            raise RuntimeError(f"Could not resolve TFLite input tensors: {in_details}")
        self.output_idx = self.interpreter.get_output_details()[0]["index"]

    def predict(self, text: str) -> tuple[list[dict], float]:
        pairs = tokenize_sequence(text)
        if not pairs:
            return [], 0.0

        raw_tokens = [r for r, _ in pairs]
        model_tokens = [m for _, m in pairs]

        def run_window(start: int, end: int):
            w_ids, s_ids = encode_tokens(
                model_tokens[start:end],
                self.vocab,
                self.max_seq_len,
                self.max_subwords,
                self.char_buckets,
            )
            w_np = np.array([w_ids], dtype=np.int32)
            s_np = np.array([s_ids], dtype=np.int32)
            self.interpreter.set_tensor(self.word_input_idx, w_np)
            self.interpreter.set_tensor(self.subword_input_idx, s_np)
            self.interpreter.invoke()
            return self.interpreter.get_tensor(self.output_idx)[0]

        t0 = time.perf_counter()
        probs = stitch_windowed_probs(
            len(model_tokens),
            run_window,
            max_seq_len=self.max_seq_len,
            overlap=WINDOW_OVERLAP,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        spans = decode_bio_spans(
            raw_tokens,
            probs,
            self.bio_labels,
            self.token_threshold,
            self.span_threshold,
        )
        results = []
        for span_text, intent, conf in spans:
            results.append({
                "span": span_text,
                "intent": intent,
                "confidence": round(conf, 4),
                "action": extract_parameters(intent, span_text),
            })
        return results, latency_ms

    def predict_forced_oov_word(self, word: str) -> tuple[str, float]:
        w_np = np.zeros((1, self.max_seq_len), dtype=np.int32)
        s_np = np.zeros((1, self.max_seq_len, self.max_subwords), dtype=np.int32)
        w_np[0, 0] = OOV_ID
        s_np[0, 0] = extract_subword_ids(word, self.max_subwords, self.char_buckets)
        self.interpreter.set_tensor(self.word_input_idx, w_np)
        self.interpreter.set_tensor(self.subword_input_idx, s_np)
        self.interpreter.invoke()
        row = self.interpreter.get_tensor(self.output_idx)[0][0]
        best_idx = int(np.argmax(row))
        return self.bio_labels[best_idx], float(row[best_idx])


TEST_CASES: list[tuple[str, list[str], str]] = [
    # --- Critical LIGHT_OFF / LIGHT_ON passive & inverted Indonesian ---
    ("matikan", ["LIGHT_OFF"], "light-off"),
    ("matiin", ["LIGHT_OFF"], "light-off"),
    ("dimatikan", ["LIGHT_OFF"], "light-off"),
    ("tolong dimatikan", ["LIGHT_OFF"], "light-off"),
    ("matikan dong", ["LIGHT_OFF"], "light-off"),
    ("lampu matikan", ["LIGHT_OFF"], "light-off"),
    ("lampu depan matikan", ["LIGHT_OFF"], "light-off"),
    ("matikan lampunya", ["LIGHT_OFF"], "light-off"),
    ("matikan lampu", ["LIGHT_OFF"], "light-off"),
    ("matikan lampu mobil", ["LIGHT_OFF"], "light-off"),
    ("lampu dimatikan", ["LIGHT_OFF"], "light-off"),
    ("nyalakan", ["LIGHT_ON"], "light-on"),
    ("nyalain", ["LIGHT_ON"], "light-on"),
    ("dinyalakan", ["LIGHT_ON"], "light-on"),
    ("nyalakan dong", ["LIGHT_ON"], "light-on"),
    ("lampu nyalakan", ["LIGHT_ON"], "light-on"),
    ("lampu depan nyalakan", ["LIGHT_ON"], "light-on"),
    ("nyalakan lampunya", ["LIGHT_ON"], "light-on"),
    ("hidupkan lampu", ["LIGHT_ON"], "light-on"),
    ("dihidupkan", ["LIGHT_ON"], "light-on"),

    # --- STOP / Car off / Park ---
    ("matikan mobil", ["STOP"], "stop-alias"),
    ("matikan mobilnya", ["STOP"], "stop-alias"),
    ("matikan mesin", ["STOP"], "stop-alias"),
    ("berhentikan mobil", ["STOP"], "stop-alias"),
    ("parkir", ["STOP"], "stop-alias"),
    ("stop dong", ["STOP"], "particle"),
    ("berhenti", ["STOP"], "single"),
    ("diam", ["STOP"], "single"),

    # --- Particle-bearing short commands ("<action> dong") ---
    ("maju dong", ["FORWARD"], "particle"),
    ("mundur dong", ["BACKWARD"], "particle"),
    ("kiri dong", ["LEFT"], "particle"),
    ("kanan dong", ["RIGHT"], "particle"),
    ("pelan dong", ["SPEED_SET"], "particle"),
    ("cepat dong", ["SPEED_SET"], "particle"),

    # --- Speed & everyday motion aliases ---
    ("lebih cepat", ["SPEED_SET"], "speed"),
    ("lebih pelan", ["SPEED_SET"], "speed"),
    ("lambat", ["SPEED_SET"], "speed"),
    ("kurangin kecepatan", ["SPEED_SET"], "speed"),
    ("naikin kecepatan", ["SPEED_SET"], "speed"),
    ("santai", ["SPEED_SET"], "speed"),
    ("maju pelan", ["FORWARD", "SPEED_SET"], "move-speed"),
    ("mundur pelan", ["BACKWARD", "SPEED_SET"], "move-speed"),
    ("maju cepat", ["FORWARD", "SPEED_SET"], "move-speed"),
    ("jalankan", ["FORWARD"], "fwd-alias"),
    ("pergi ke depan", ["FORWARD"], "fwd-alias"),

    # --- Zero-conjunction multi-action (ID, EN, Slang, Code-Switch) ---
    ("nyalain lampu maju 2 detik", ["LIGHT_ON", "FORWARD"], "zero-conn"),
    ("maju 1 meter belok kanan 90 derajat berhenti", ["FORWARD", "RIGHT", "STOP"], "zero-conn"),
    ("mundur 50 cm belok kiri matiin lampu", ["BACKWARD", "LEFT", "LIGHT_OFF"], "zero-conn"),
    ("turn on headlights go forward 2 meters stop", ["LIGHT_ON", "FORWARD", "STOP"], "zero-conn"),
    ("reverse 1 meter turn left turn off lights", ["BACKWARD", "LEFT", "LIGHT_OFF"], "zero-conn"),
    ("go forward 3 seconds turn right 45 degrees wait 2 seconds", ["FORWARD", "RIGHT", "STOP"], "zero-conn"),
    ("nyalain lampu forward 2 meters belok left", ["LIGHT_ON", "FORWARD", "LEFT"], "code-switch"),
    ("speed 200 maju 50 cm stop", ["SPEED_SET", "FORWARD", "STOP"], "code-switch"),
    ("gas pol lurus 3 detik", ["SPEED_SET", "FORWARD"], "zero-conn"),
    ("pelan pelan mundur 1 meter", ["SPEED_SET", "BACKWARD"], "zero-conn"),
    ("maju 1 meter maju 2 meter", ["FORWARD", "FORWARD"], "repeat"),
    ("belok kanan 90 derajat putar balik", ["RIGHT", "RIGHT"], "repeat"),

    # --- Special phrases & chains ---
    ("putar balik", ["RIGHT"], "special"),
    ("do a u turn", ["RIGHT"], "special"),
    ("putar balik ke kiri", ["LEFT"], "special"),
    ("muter balik ke kiri", ["LEFT"], "special"),
    ("maju terus 2 meter", ["FORWARD"], "terus-disambig"),
    ("terus lurus 3 detik", ["FORWARD"], "terus-disambig"),
    ("maju dikit", ["FORWARD"], "nudge"),
    ("nyalain lampu depan trs atur kecepatan 200 maju 50 cm diam 5 detik belok kanan",
     ["LIGHT_ON", "SPEED_SET", "FORWARD", "STOP", "RIGHT"], "chain"),
    ("turn on the lights then set speed to 80 percent go forward 2m turn left and stop",
     ["LIGHT_ON", "SPEED_SET", "FORWARD", "LEFT", "STOP"], "chain"),
    ("maju 1 meter kemudian diam 10 detik lalu belok kanan habis itu matiin lampu",
     ["FORWARD", "STOP", "RIGHT", "LIGHT_OFF"], "chain"),
    ("coba mundur satu setengah meter habis itu belok kiri 45 derajat lalu stop",
     ["BACKWARD", "LEFT", "STOP"], "chain"),
    ("gas pol lurus 3 detik lalu rem terus pindah mode hindari rintangan",
     ["SPEED_SET", "FORWARD", "STOP", "MODE_AVOID"], "chain"),
    ("aktifkan mode hindari rintangan ya mobil", ["MODE_AVOID"], "mode"),
    ("switch to follow mode", ["MODE_FOLLOW"], "mode"),
    ("matiin lampu terus balik ke mode manual", ["LIGHT_OFF", "MODE_MANUAL"], "mode"),
    # --- Voice Auto Dim (AUTODIM_ON / AUTODIM_OFF) + Light isolation ---
    ("auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("dim", ["AUTODIM_ON"], "autodim-on"),
    ("mode auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("nyalakan auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("nyalain auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("hidupkan auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("aktifkan auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("nyalain dim", ["AUTODIM_ON"], "autodim-on"),
    ("nyalakan lampu dim", ["AUTODIM_ON"], "autodim-on"),
    ("nyalain lampu kedip", ["AUTODIM_ON"], "autodim-on"),
    ("lampu kedip otomatis", ["AUTODIM_ON"], "autodim-on"),
    ("kedap kedip", ["AUTODIM_ON"], "autodim-on"),
    ("mode kedip", ["AUTODIM_ON"], "autodim-on"),
    ("turn on auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("enable auto dim", ["AUTODIM_ON"], "autodim-on"),
    ("activate auto dimmer", ["AUTODIM_ON"], "autodim-on"),
    ("matikan auto dim", ["AUTODIM_OFF"], "autodim-off"),
    ("matiin auto dim", ["AUTODIM_OFF"], "autodim-off"),
    ("nonaktifkan auto dim", ["AUTODIM_OFF"], "autodim-off"),
    ("matikan dim", ["AUTODIM_OFF"], "autodim-off"),
    ("matiin dim", ["AUTODIM_OFF"], "autodim-off"),
    ("matikan lampu dim", ["AUTODIM_OFF"], "autodim-off"),
    ("matiin lampu kedip", ["AUTODIM_OFF"], "autodim-off"),
    ("matikan kedip", ["AUTODIM_OFF"], "autodim-off"),
    ("auto dim off", ["AUTODIM_OFF"], "autodim-off"),
    ("stop kedip", ["AUTODIM_OFF"], "autodim-off"),
    ("turn off auto dim", ["AUTODIM_OFF"], "autodim-off"),
    ("disable auto dim", ["AUTODIM_OFF"], "autodim-off"),
    ("nyalakan lampu lalu aktifkan auto dim", ["LIGHT_ON", "AUTODIM_ON"], "autodim-combo"),
    ("matikan lampu nyalakan auto dim", ["LIGHT_OFF", "AUTODIM_ON"], "autodim-combo"),
    ("matikan auto dim lalu matikan lampu", ["AUTODIM_OFF", "LIGHT_OFF"], "autodim-combo"),
    ("aktifkan auto dim maju 1 meter mode patroli", ["AUTODIM_ON", "FORWARD", "MODE_PATROL"], "autodim-combo"),
    ("jangan nyalakan auto dim", [], "negation"),
    ("don't enable auto dim", [], "negation"),
    ("mode spin", ["MODE_SPIN"], "mode-spin"),
    ("aktifkan mode spinning", ["MODE_SPIN"], "mode-spin"),
    ("mode berputar", ["MODE_SPIN"], "mode-spin"),
    ("spin mode", ["MODE_SPIN"], "mode-spin"),
    ("switch to spinning mode", ["MODE_SPIN"], "mode-spin"),
    ("mode patroli", ["MODE_PATROL"], "mode-patrol"),
    ("aktifkan mode patroli", ["MODE_PATROL"], "mode-patrol"),
    ("patroli", ["MODE_PATROL"], "mode-patrol"),
    ("mode ronda", ["MODE_PATROL"], "mode-patrol"),
    ("patrol mode", ["MODE_PATROL"], "mode-patrol"),
    ("switch to patrol mode", ["MODE_PATROL"], "mode-patrol"),
    ("nyalakan lampu lalu mode patroli", ["LIGHT_ON", "MODE_PATROL"], "mode-combo"),
    ("matiin lampu pindah ke mode spin", ["LIGHT_OFF", "MODE_SPIN"], "mode-combo"),
    ("jangan mode patroli", [], "negation"),
    ("don't enable spin mode", [], "negation"),
    ("kecepatan 50 persen lalu maju 20 cm", ["SPEED_SET", "FORWARD"], "speed"),
    ("set speed to two hundred", ["SPEED_SET"], "speed"),

    # --- STT typos & suffixes ---
    ("nyalain lampunya trs belo kanan 45 drajat", ["LIGHT_ON", "RIGHT"], "typo-suffix"),
    ("go forwad 2 meters stopp", ["FORWARD", "STOP"], "typo-suffix"),
    ("mundurin 50 senti", ["BACKWARD"], "typo-suffix"),
    ("turn off the headlights please", ["LIGHT_OFF"], "english"),
    ("ikutin aku sekarang", ["MODE_FOLLOW"], "slang"),

    # --- Long 8-to-10 step chains & real-device STT orphan pause slips ---
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter diam 1 detik mundur 1 meter belok kanan mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD"], "chain-8"),
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter di yang 1 detik mundur 1 meter belok kanan mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD"], "stt-slip"),
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter yang 1 detik mundur 1 meter belok kanan mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD"], "stt-slip"),
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter di 1 detik mundur 1 meter belok kanan mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD"], "stt-slip"),
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter di sini 1 detik mundur 1 meter belok kanan mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD"], "stt-slip"),
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter tiang 1 detik mundur 1 meter belok kanan mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD"], "stt-slip"),
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter di am 2 detik mundur 1 meter belok kanan mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD"], "stt-slip"),
    ("maju 1 meter di yang 1 detik", ["FORWARD", "STOP"], "stt-slip-end"),
    ("nyalain lampu maju 1 meter diam 1 detik belok kiri maju 1 meter diam 1 detik mundur 1 meter belok kanan mundur 1 meter matiin lampu",
     ["LIGHT_ON", "FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD", "LIGHT_OFF"], "chain-10"),
    ("maju 1 meter jangan 1 detik mundur 1 meter", ["FORWARD", "BACKWARD"], "neg-orphan"),
    ("maju 1 meter jangan diam 1 detik mundur 1 meter", ["FORWARD", "BACKWARD"], "neg-orphan"),
    ("maju 1 meter diam 1 detik belok kiri maju 1 meter diam 1 detik mundur 1 meter belok kanan mundur 1 meter maju 1 meter diam 1 detik belok kiri maju 1 meter diam 1 detik mundur 1 meter belok kanan maju 1 meter diam 1 detik mundur 1 meter",
     ["FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "BACKWARD",
      "FORWARD", "STOP", "LEFT", "FORWARD", "STOP", "BACKWARD", "RIGHT", "FORWARD", "STOP", "BACKWARD"],
     "window-50tok"),

    # --- Negations & Corrective Commands ---
    ("jangan maju", [], "negation"),
    ("jangan belok kanan", [], "negation"),
    ("don't turn left", [], "negation"),
    ("do not turn on the lights", [], "negation"),
    ("gak usah nyalain lampu", [], "negation"),
    ("jangan maju tapi mundur 1 meter", ["BACKWARD"], "corrective"),
    ("bukan belok kanan tapi belok kiri", ["LEFT"], "corrective"),
    ("don't turn left turn right", ["RIGHT"], "corrective"),

    # --- 20+ Hard Negatives / Open-Vocab / Ambiguous / OOV Gibberish (MUST return []) ---
    ("pergi ke pasar", [], "negative"),
    ("buka pintu rumah", [], "negative"),
    ("tutup jendela kamar", [], "negative"),
    ("tolong ambilkan minum", [], "negative"),
    ("coba cek aplikasi", [], "negative"),
    ("matikan ac kamar", [], "negative"),
    ("nyalakan kipas angin", [], "negative"),
    ("belok", [], "ambiguous"),
    ("mode", [], "ambiguous"),
    ("kecepatan", [], "ambiguous"),
    ("asdfghjkl", [], "oov-gibberish"),
    ("xyzqwert", [], "oov-gibberish"),
    ("maju terus pantang mundur", [], "negative"),
    ("maju mundur cantik", [], "negative"),
    ("lampu kamar mati", [], "negative"),
    ("halo apa kabar hari ini", [], "negative"),
    ("how fast is this car", [], "negative"),
    ("turn on the music", [], "negative"),
    ("turn off bedroom lights", [], "negative"),
    ("berapa jarak sensor", [], "negative"),
    ("my internet speed is so slow", [], "negative"),
    # --- Standalone orphan units / durations (MUST return []) ---
    ("detik", [], "orphan-neg"),
    ("1 detik", [], "orphan-neg"),
    ("meter", [], "orphan-neg"),
    ("50 cm", [], "orphan-neg"),
    ("5 detik lagi hujan", [], "orphan-neg"),
    ("jam 1 detik", [], "orphan-neg"),
    # --- Anti-Hallucination Unsupported Actions & Confusers (MUST return []) ---
    ("kayang", [], "hallu-guard"),
    ("tolong kayang dong", [], "hallu-guard"),
    ("mode kayang", [], "hallu-guard"),
    ("salto", [], "hallu-guard"),
    ("terbang", [], "hallu-guard"),
    ("lompat", [], "hallu-guard"),
    ("koprol", [], "hallu-guard"),
    ("push up", [], "hallu-guard"),
    ("sit up", [], "hallu-guard"),
    ("mode joget", [], "hallu-guard"),
    ("mode turbo", [], "hallu-guard"),
    ("mode terbang", [], "hallu-guard"),
    ("nyalakan klakson", [], "hallu-guard"),
    ("matikan klakson", [], "hallu-guard"),
    ("nyalakan wiper", [], "hallu-guard"),
    ("buka kap mesin", [], "hallu-guard"),
    ("dimas pergi", [], "hallu-guard"),
    ("dimana kamu", [], "hallu-guard"),
    ("dimsum enak", [], "hallu-guard"),
    ("dimakan kucing", [], "hallu-guard"),
    ("do a backflip", [], "hallu-guard"),
    ("fly away", [], "hallu-guard"),
    ("honk the horn", [], "hallu-guard"),
    ("drift", [], "hallu-guard"),
    ("wheelie", [], "hallu-guard"),
]

FORCED_OOV_CASES: list[tuple[str, str]] = [
    ("matikan", "B-LIGHT_OFF"),
    ("nyalakan", "B-LIGHT_ON"),
    ("mundur", "B-BACKWARD"),
    ("forward", "B-FORWARD"),
    ("stop", "B-STOP"),
]


def main():
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    pipe = SmartCarSequencePipeline(OUTPUT_DIR)
    print(
        f"Loaded v{pipe.config['model_version']} ({pipe.config['architecture']}) | "
        f"Size: {pipe.model_size_kb:.1f} KB | Buckets: {pipe.char_buckets}"
    )
    print("=" * 78)

    pipe.predict("maju 1 meter")

    passed = 0
    neg_total = 0
    neg_failures = 0
    latencies = []

    for text, expected, kind in TEST_CASES:
        preds, lat_ms = pipe.predict(text)
        latencies.append(lat_ms)
        got = [p["intent"] for p in preds]
        ok = (got == expected)
        if ok:
            passed += 1
        if not expected:
            neg_total += 1
            if got:
                neg_failures += 1
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] ({kind:<14}) {lat_ms:5.2f}ms | \"{text}\"")
        if not ok:
            print(f"       expected={expected} got={got} details={preds}")

    print("-" * 78)
    print("FORCED-OOV SUBWORD MORPHOLOGY CHECK:")
    oov_failures = 0
    for word, expected_tag in FORCED_OOV_CASES:
        got_tag, conf = pipe.predict_forced_oov_word(word)
        ok = (got_tag == expected_tag)
        if not ok:
            oov_failures += 1
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] forced-OOV \"{word:<10}\" -> {got_tag} ({conf:.3f}) expected={expected_tag}")

    total = len(TEST_CASES)
    rate = passed / total * 100.0
    avg_lat = sum(latencies) / len(latencies)
    max_lat = max(latencies)
    print("-" * 78)
    slip_text = "maju 1 meter diam 1 detik belok kiri maju 1 meter di yang 1 detik mundur 1 meter belok kanan mundur 1 meter"
    slip_preds, _ = pipe.predict(slip_text)
    step5_ok = len(slip_preds) == 8 and slip_preds[4]["intent"] == "STOP" and slip_preds[4]["action"] == {"cmd": "stop", "dur": 1000}
    no_dur_null_bwd = all(not (p["action"].get("cmd") == "backward" and "dur" not in p["action"]) for p in slip_preds)
    print(f"[{'PASS' if step5_ok and no_dur_null_bwd else 'FAIL'}] Exact 'di yang 1 detik' check -> step5={slip_preds[4] if len(slip_preds) >= 5 else None}, no_bwd_dur_null={no_dur_null_bwd}")

    edge_checks = [
        ("matikan mobil", ["STOP"]),
        ("muter balik ke kiri", ["LEFT"]),
        ("maju 1 meter jangan 1 detik mundur 1 meter", ["FORWARD", "BACKWARD"]),
        ("putar balik", ["RIGHT"]),
        ("nyalakan lampu", ["LIGHT_ON"]),
        ("matikan lampu", ["LIGHT_OFF"]),
    ]
    edge_ok = True
    for txt, exp in edge_checks:
        got = [p["intent"] for p in pipe.predict(txt)[0]]
        ok = got == exp
        edge_ok = edge_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] Edge-case check \"{txt}\" -> got={got} expected={exp}")

    spin_preds, _ = pipe.predict("mode spin")
    patrol_preds, _ = pipe.predict("mode patroli")
    modes_ok = (
        len(spin_preds) == 1
        and spin_preds[0]["intent"] == "MODE_SPIN"
        and spin_preds[0]["action"] == {"cmd": "mode", "val": 3}
        and len(patrol_preds) == 1
        and patrol_preds[0]["intent"] == "MODE_PATROL"
        and patrol_preds[0]["action"] == {"cmd": "mode", "val": 4}
    )
    print(f"[{'PASS' if modes_ok else 'FAIL'}] New mode action check -> spin={spin_preds}, patrol={patrol_preds}")

    autodim_on_preds, _ = pipe.predict("nyalakan auto dim")
    autodim_off_preds, _ = pipe.predict("matikan auto dim")
    light_on_preds, _ = pipe.predict("nyalakan lampu")
    light_off_preds, _ = pipe.predict("matikan lampu")
    diam_preds, _ = pipe.predict("diam")
    diam_dur_preds, _ = pipe.predict("diam 1 detik")
    autodim_disambig_ok = (
        len(autodim_on_preds) == 1 and autodim_on_preds[0]["intent"] == "AUTODIM_ON"
        and autodim_on_preds[0]["action"] == {"cmd": "autodim", "state": 1}
        and len(autodim_off_preds) == 1 and autodim_off_preds[0]["intent"] == "AUTODIM_OFF"
        and autodim_off_preds[0]["action"] == {"cmd": "autodim", "state": 0}
        and len(light_on_preds) == 1 and light_on_preds[0]["intent"] == "LIGHT_ON"
        and light_on_preds[0]["action"] == {"cmd": "light", "state": 1}
        and len(light_off_preds) == 1 and light_off_preds[0]["intent"] == "LIGHT_OFF"
        and light_off_preds[0]["action"] == {"cmd": "light", "state": 0}
        and len(diam_preds) == 1 and diam_preds[0]["intent"] == "STOP"
        and len(diam_dur_preds) == 1 and diam_dur_preds[0]["intent"] == "STOP"
    )
    print(f"[{'PASS' if autodim_disambig_ok else 'FAIL'}] AutoDim/Light/Stop disambiguation -> on={autodim_on_preds}, off={autodim_off_preds}, light_on={light_on_preds}, diam={diam_preds}")

    long_text = (
        "maju 1 meter diam 1 detik belok kiri maju 1 meter diam 1 detik mundur 1 meter belok kanan mundur 1 meter "
        "maju 1 meter diam 1 detik belok kiri maju 1 meter diam 1 detik mundur 1 meter belok kanan maju 1 meter diam 1 detik mundur 1 meter"
    )
    long_preds, _ = pipe.predict(long_text)
    long_ok = (
        len(long_preds) == 18
        and long_preds[15]["action"] == {"cmd": "forward", "dur": 2250}
        and long_preds[17]["action"] == {"cmd": "backward", "dur": 2250}
    )
    print(f"[{'PASS' if long_ok else 'FAIL'}] Windowed >48-token check -> count={len(long_preds)}, step16={long_preds[15] if len(long_preds) >= 16 else None}, step18={long_preds[17] if len(long_preds) >= 18 else None}")
    print("=" * 78)
    print(f"Passed: {passed}/{total} ({rate:.1f}%) | Negative false positives: {neg_failures}/{neg_total} | OOV fails: {oov_failures}/{len(FORCED_OOV_CASES)}")
    print(f"Latency: avg={avg_lat:.2f}ms, max={max_lat:.2f}ms | Size={pipe.model_size_kb:.1f} KB")

    if rate < 97.0 or neg_failures > 0 or oov_failures > 0 or not (step5_ok and no_dur_null_bwd and edge_ok and modes_ok and autodim_disambig_ok and long_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
