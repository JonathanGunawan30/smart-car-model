import csv
import random
import re

PREFIXES = [
    "", "", "", "",
    "tolong", "coba", "coba tolong", "minta tolong", "bisa", "bisa tolong",
    "eh", "hei", "hai", "halo", "mobil", "robot", "smart car", "car",
    "bro", "bos", "min", "sekarang", "langsung", "cepat", "ayo", "gas",
    "hati hati", "pelan pelan", "coba deh", "tolong dong"
]

MODIFIERS = [
    "", "", "", "",
    "dulu", "sebentar", "bentar", "aja", "saja", "sedikit", "dikit", "agak", "lagi"
]

SUFFIXES = [
    "", "", "", "",
    "dong", "ya", "deh", "nih", "sih", "lah", "kek", "sekarang",
    "cepat", "cepetan", "ya mobil", "please", "plis", "oke", "siap"
]

NUMBER_WORDS = {
    "nol": "0",
    "setengah": "0.5",
    "satu setengah": "1.5",
    "dua setengah": "2.5",
    "satu": "1",
    "dua": "2",
    "tiga": "3",
    "empat": "4",
    "lima": "5",
    "enam": "6",
    "tujuh": "7",
    "delapan": "8",
    "sembilan": "9",
    "sepuluh": "10",
    "sebelas": "11",
    "dua belas": "12",
    "lima belas": "15",
    "dua puluh": "20",
    "dua puluh lima": "25",
    "tiga puluh": "30",
    "empat puluh": "40",
    "empat puluh lima": "45",
    "lima puluh": "50",
    "enam puluh": "60",
    "tujuh puluh": "70",
    "delapan puluh": "80",
    "sembilan puluh": "90",
    "seratus": "100",
    "seratus dua puluh": "120",
    "seratus lima puluh": "150",
    "seratus delapan puluh": "180",
    "dua ratus": "200",
    "dua ratus dua puluh": "220",
    "dua ratus lima puluh": "250",
    "dua ratus lima puluh lima": "255",
}

def normalize_text(text: str) -> str:
    """Lowercase, normalisasi kata bilangan dan angka ke <NUM>, serta bersihkan tanda baca."""
    text = text.lower().strip()
    text = text.replace("°", " derajat ")
    text = text.replace("%", " persen ")

    for word in sorted(NUMBER_WORDS.keys(), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(word)}\b", " <NUM> ", text)

    text = re.sub(r"\b\d+(?:[.,]\d+)?\b", " <NUM> ", text)
    text = re.sub(r"[^\w\s<>]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_templates() -> dict[str, list[str]]:
    dist_units = ["meter", "m", "cm", "centimeter", "sentimeter"]
    time_units = ["detik", "sekon", "menit"]
    nums = [
        "0.5", "1", "1.5", "2", "2.5", "3", "4", "5", "10", "15", "20", "25", "30", "50", "100",
        "setengah", "satu", "satu setengah", "dua", "tiga", "lima", "sepuluh", "dua puluh", "lima puluh"
    ]
    degrees = [
        "15", "30", "45", "60", "90", "120", "135", "180", "270", "360",
        "tiga puluh", "empat puluh lima", "enam puluh", "sembilan puluh", "seratus delapan puluh"
    ]
    speeds = [
        "100", "110", "120", "130", "150", "170", "180", "200", "220", "240", "255",
        "seratus", "seratus dua puluh", "seratus lima puluh", "dua ratus", "dua ratus lima puluh"
    ]
    percents = ["10", "25", "50", "75", "80", "100", "lima puluh", "seratus"]

    forward_verbs = [
        "maju", "jalan maju", "bergerak maju", "maju ke depan", "jalan ke depan",
        "lurus", "jalan lurus", "maju lurus", "terus lurus", "gas maju",
        "majuin", "majukan", "gas ke depan", "dorong maju", "melaju", "maju terus"
    ]
    backward_verbs = [
        "mundur", "jalan mundur", "bergerak mundur", "mundur ke belakang",
        "jalan ke belakang", "ke belakang", "mundurin", "mundurkan", "atret",
        "gas mundur", "mundur lurus", "tarik mundur", "balik mundur"
    ]
    left_verbs = [
        "belok kiri", "kiri", "putar kiri", "arah kiri", "ke kiri", "belokin kiri",
        "belokin ke kiri", "banting kiri", "serong kiri", "nikung kiri", "ambil kiri",
        "putar ke kiri", "belok ke kiri", "belo kiri", "belok sebelah kiri"
    ]
    right_verbs = [
        "belok kanan", "kanan", "putar kanan", "arah kanan", "ke kanan", "belokin kanan",
        "belokin ke kanan", "banting kanan", "serong kanan", "nikung kanan", "ambil kanan",
        "putar ke kanan", "belok ke kanan", "belo kanan", "belok sebelah kanan"
    ]
    stop_verbs = [
        "berhenti", "stop", "setop", "diam", "diem", "berhenti dulu", "diam di tempat",
        "rem", "ngerem", "berhenti total", "tahan", "jangan gerak", "jangan jalan",
        "berhenti bergerak", "pause", "jeda", "standby", "tunggu"
    ]

    return {
        "FORWARD": [
            *forward_verbs,
            *[f"{v} {m}" for v in forward_verbs for m in MODIFIERS if m],
            *[f"{v} {n} {u}" for v in ["maju", "jalan maju", "maju lurus", "lurus", "majuin"] for n in nums for u in dist_units],
            *[f"{v} sejauh {n} {u}" for v in ["maju", "jalan", "bergerak maju"] for n in nums for u in dist_units],
            *[f"{v} {n} {u}" for v in ["maju", "jalan maju", "lurus", "maju terus"] for n in nums for u in time_units],
            *[f"{v} selama {n} {u}" for v in ["maju", "jalan maju", "lurus"] for n in nums for u in time_units],
        ],
        "BACKWARD": [
            *backward_verbs,
            *[f"{v} {m}" for v in backward_verbs for m in MODIFIERS if m],
            *[f"{v} {n} {u}" for v in ["mundur", "jalan mundur", "atret", "mundurin"] for n in nums for u in dist_units],
            *[f"{v} sejauh {n} {u}" for v in ["mundur", "jalan mundur"] for n in nums for u in dist_units],
            *[f"{v} {n} {u}" for v in ["mundur", "jalan mundur", "atret"] for n in nums for u in time_units],
            *[f"{v} selama {n} {u}" for v in ["mundur", "jalan mundur"] for n in nums for u in time_units],
        ],
        "LEFT": [
            *left_verbs,
            *[f"{v} {m}" for v in left_verbs for m in MODIFIERS if m],
            *[f"{v} {d} derajat" for v in ["belok kiri", "putar kiri", "ke kiri", "belokin kiri"] for d in degrees],
            *[f"{v} {d}°" for v in ["belok kiri", "putar kiri", "ke kiri"] for d in ["30", "45", "60", "90", "180"]],
            *[f"{v} selama {n} detik" for v in ["belok kiri", "putar kiri"] for n in ["1", "2", "3", "satu", "dua"]],
            *[f"{v} {n} detik" for v in ["belok kiri", "putar kiri", "ke kiri"] for n in ["1", "2", "3", "satu", "dua"]],
        ],
        "RIGHT": [
            *right_verbs,
            *[f"{v} {m}" for v in right_verbs for m in MODIFIERS if m],
            *[f"{v} {d} derajat" for v in ["belok kanan", "putar kanan", "ke kanan", "belokin kanan"] for d in degrees],
            *[f"{v} {d}°" for v in ["belok kanan", "putar kanan", "ke kanan"] for d in ["30", "45", "60", "90", "180"]],
            *[f"{v} selama {n} detik" for v in ["belok kanan", "putar kanan"] for n in ["1", "2", "3", "satu", "dua"]],
            *[f"{v} {n} detik" for v in ["belok kanan", "putar kanan", "ke kanan"] for n in ["1", "2", "3", "satu", "dua"]],
        ],
        "STOP": [
            *stop_verbs,
            *[f"{v} {m}" for v in stop_verbs for m in MODIFIERS if m],
            *[f"{v} {n} {u}" for v in ["diam", "diem", "berhenti", "stop", "tunggu", "jeda"] for n in nums for u in time_units],
            *[f"{v} selama {n} {u}" for v in ["diam", "berhenti", "tunggu"] for n in nums for u in time_units],
        ],
        "LIGHT_ON": [
            "nyalakan lampu", "hidupkan lampu", "lampu nyala", "lampu on",
            "nyalain lampu", "hidupin lampu", "buka lampu", "nyalakan led",
            "hidupkan led", "lampu depan nyala", "nyalain lampu depan",
            "terangin lampu", "lampu hidup", "aktifkan lampu", "lampu utama nyala",
            "nyalakan lampu sorot", "nyalain led depan", "hidupin lampu mobil",
            "lampu depan on", "kasih lampu", "nyalakan penerangan"
        ],
        "LIGHT_OFF": [
            "matikan lampu", "padamkan lampu", "lampu mati", "lampu off",
            "matiin lampu", "tutup lampu", "matikan led", "matiin led",
            "lampu depan mati", "matiin lampu depan", "nonaktifkan lampu",
            "gelapin lampu", "lampu padam", "matikan lampu sorot",
            "matiin led depan", "matikan lampu mobil", "lampu depan off",
            "pateni lampu", "matikan penerangan"
        ],
        "MODE_MANUAL": [
            "mode manual", "ganti mode manual", "aktifkan mode manual",
            "pindah ke manual", "kontrol manual", "set mode manual",
            "balik ke manual", "kendali manual", "manual mode", "jadi manual",
            "ubah ke mode manual", "masuk mode manual", "pindah mode manual",
            "mode kendali manual", "setel manual", "mode biasa"
        ],
        "MODE_AVOID": [
            "mode hindari rintangan", "hindari rintangan", "hindari tabrakan",
            "mode avoid", "avoid obstacle", "mode otomatis hindar",
            "aktifkan hindari rintangan", "mode anti nabrak", "hindarin halangan",
            "mode deteksi rintangan", "ganti mode avoid", "mode menghindar",
            "mode penghindar halangan", "hindari halangan", "mode efoid",
            "aktifkan mode avoid", "pindah ke mode hindari rintangan", "auto avoid"
        ],
        "MODE_FOLLOW": [
            "mode ikuti objek", "ikuti objek", "ikuti saya", "ikutin aku",
            "mode follow", "follow object", "mode mengikuti", "ikuti benda",
            "aktifkan mode ikuti", "ikutin di depan", "ganti mode follow",
            "mode ngikut", "ikuti target", "mode folow", "ikutin saya",
            "aktifkan mode follow", "pindah ke mode ikuti", "ikuti orang"
        ],
        "SPEED_SET": [
            "kecepatan pelan", "jalan pelan", "pelan pelan", "kurangi kecepatan",
            "pelanin", "pelankan", "kecepatan rendah", "speed pelan", "speed rendah",
            "kecepatan sedang", "kecepatan normal", "kecepatan standar", "speed normal",
            "kecepatan cepat", "kecepatan maksimal", "kecepatan tinggi", "ngebut",
            "gas pol", "gaspol", "tambah kecepatan", "percepat", "kencengin",
            "speed maksimal", "speed penuh", "kecepatan penuh", "full speed",
            *[f"atur kecepatan {s}" for s in speeds],
            *[f"kecepatan {s}" for s in speeds],
            *[f"set speed {s}" for s in speeds],
            *[f"speed {s}" for s in speeds],
            *[f"spid {s}" for s in speeds],
            *[f"ganti kecepatan ke {s}" for s in speeds],
            *[f"ubah speed jadi {s}" for s in speeds],
            *[f"setel kecepatan di {s}" for s in speeds],
            *[f"kecepatan {p} persen" for p in percents],
            *[f"kecepatan {p}%" for p in ["25", "50", "75", "100"]],
            *[f"speed {p} persen" for p in percents],
        ],
        "UNKNOWN": [
            "halo apa kabar", "siapa nama kamu", "jam berapa sekarang",
            "putar lagu", "nyalakan musik", "cuaca hari ini bagaimana",
            "terima kasih banyak", "kamu pintar sekali", "selamat pagi",
            "beli makan di mana", "buka youtube", "hitung satu tambah satu",
            "ceritakan lelucon", "siapa presiden indonesia", "matikan tv",
            "nyalakan ac", "kirim pesan ke teman", "apa arti hidup",
            "tes suara satu dua tiga", "cek baterai", "berapa jarak sensor",
            "status mobil sekarang", "halo", "hai", "oke siap", "mantap",
            "hari ini tanggal berapa", "buka kamera", "telepon ibu",
            "maju terus pantang mundur", "lampu kamar mati", "lampu ruang tamu nyala",
            "kecepatan internet lambat sekali", "lihat kiri kanan sebelum menyeberang",
            "jangan maju dulu", "jangan belok kanan", "jangan nyalakan lampu",
            "kenapa mobil ini lambat", "berapa kecepatan maksimal mobil ini",
            "apa saja mode yang ada", "bagaimana cara kerja sensor jarak"
        ]
    }

def generate_csv(output_path: str = "dataset.csv", samples_per_class: int = 1000, seed: int = 42):
    random.seed(seed)
    templates = build_templates()
    rows = []

    for intent, base_phrases in templates.items():
        generated = set()
        attempts = 0
        max_attempts = samples_per_class * 40

        while len(generated) < samples_per_class and attempts < max_attempts:
            attempts += 1
            base = random.choice(base_phrases)
            prefix = random.choice(PREFIXES)
            suffix = random.choice(SUFFIXES)

            raw_sentence = " ".join(part for part in [prefix, base, suffix] if part).strip()
            norm_sentence = normalize_text(raw_sentence)

            if norm_sentence and (raw_sentence, norm_sentence) not in generated:
                generated.add((raw_sentence, norm_sentence))
                rows.append({
                    "raw_text": raw_sentence,
                    "text": norm_sentence,
                    "intent": intent
                })

        print(f"  - {intent:<13}: {len(generated)} sampel unik")

    random.shuffle(rows)

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["raw_text", "text", "intent"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[OK] Dataset selesai dibuat: '{output_path}' (Total: {len(rows)} baris, {len(templates)} kelas).")

if __name__ == "__main__":
    generate_csv(output_path="dataset.csv", samples_per_class=1000)