"""Generate ~60k bilingual BIO-tagged command sequences (v2.5: 15 intents incl. AUTODIM + Anti-Hallucination)."""

from __future__ import annotations

import json
import os
import random
from collections import Counter

from text_utils import (
    BIO_LABELS,
    INTENTS,
    MAX_SEQ_LEN,
    NUM_TOKEN,
    tokenize_sequence,
)

# Pure non-command O prefixes/suffixes (strictly NO action verbs!)
PREFIXES_O = [
    "", "", "", "", "", "",
    "tolong", "coba", "coba tolong", "minta tolong", "bisa", "bisa tolong",
    "eh", "hei", "hai", "hey", "halo", "hello", "mobil", "robot", "smart car", "car",
    "bro", "bos", "min", "cuy", "bang", "woy", "sekarang", "ayo", "coba deh", "tolong dong",
    "please", "pls", "plis", "can you", "could you", "now", "just", "ok", "okay", "oke",
    "yuk", "eh bro", "hey car", "hei mobil", "tolong ya", "bantu",
]

SUFFIXES_O = [
    "", "", "", "", "", "",
    "dong", "ya", "deh", "nih", "sih", "lah", "kek", "sekarang", "aja", "saja", "dulu",
    "ya mobil", "please", "plis", "pls", "oke", "ok", "siap", "now", "bro", "bos",
    "bang", "cuy", "guys", "ya car", "thanks", "makasih",
]

SHORT_PARTICLES_O = [
    "dong", "ya", "deh", "aja", "saja", "dulu", "lah", "plis", "please",
    "bro", "bos", "cuy", "bang", "nih", "sih", "sekarang", "now", "ok", "oke",
]

CONNECTORS_O = [
    "kemudian", "lalu", "terus", "trs", "trus", "habis itu", "abis itu", "abis tu",
    "setelah itu", "sesudah itu", "selanjutnya", "baru", "dan", "sambil",
    "then", "and", "and then", "after that", "next", "also", "habis tu",
]

PURE_NEGATION_PREFIXES_ID = [
    "jangan", "gak usah", "ga usah", "nggak usah", "tidak usah", "jangan dulu",
    "stop jangan", "batal", "gausah", "enggak usah", "jangan sampai",
]
PURE_NEGATION_PREFIXES_EN = [
    "don't", "do not", "never", "please don't", "don't ever", "no need to",
]

CORRECT_MID_ID = ["tapi", "melainkan", "mending", "ganti jadi", ""]
CORRECT_MID_EN = ["instead", "but", "rather", ""]

NUMS_ID = [
    "0.5", "1", "1.5", "2", "2.5", "3", "4", "5", "10", "15", "20", "25", "30", "50", "75", "100",
    "setengah", "satu", "satu setengah", "dua", "dua setengah", "tiga", "empat", "lima",
    "sepuluh", "dua puluh", "lima puluh",
]
NUMS_EN = [
    "0.5", "1", "1.5", "2", "2.5", "3", "4", "5", "10", "15", "20", "30", "50", "100",
    "half", "one", "one and a half", "two", "two and a half", "three", "four", "five",
    "ten", "twenty", "fifty",
]
DIST_UNITS_ID = ["meter", "m", "cm", "sentimeter", "centimeter", "senti"]
DIST_UNITS_EN = ["meter", "meters", "metre", "m", "cm", "centimeter", "centimeters"]
TIME_UNITS_ID = ["detik", "sekon", "dtk", "menit"]
TIME_UNITS_EN = ["second", "seconds", "sec", "secs", "s", "minute", "minutes", "min"]

DEGREES_ID = [
    "15", "30", "45", "60", "90", "120", "135", "180", "270", "360",
    "tiga puluh", "empat puluh lima", "enam puluh", "sembilan puluh", "seratus delapan puluh",
]
DEGREES_EN = [
    "15", "30", "45", "60", "90", "120", "180", "270", "360",
    "thirty", "forty five", "sixty", "ninety", "one hundred eighty",
]
DEG_UNITS_ID = ["derajat", "drajat", "°"]
DEG_UNITS_EN = ["degree", "degrees", "deg", "°"]

SPEEDS_ALL = [
    "100", "110", "120", "130", "150", "170", "180", "200", "220", "240", "255",
    "seratus", "seratus dua puluh", "seratus lima puluh", "seratus delapan puluh",
    "dua ratus", "dua ratus dua puluh", "dua ratus lima puluh",
    "one hundred", "one hundred fifty", "two hundred", "two hundred fifty",
]
PERCENTS_ALL = [
    "10", "20", "25", "40", "50", "60", "75", "80", "100",
    "lima puluh", "tujuh puluh lima", "seratus", "fifty", "eighty", "one hundred",
]

NOUN_NYA_TARGETS = {"lampu", "kecepatan", "mode", "lamp", "light", "speed", "led"}

SHORT_CORE_VERBS: dict[str, list[str]] = {
    "FORWARD": ["maju", "lurus", "jalan", "forward", "straight"],
    "BACKWARD": ["mundur", "atret", "backward", "reverse"],
    "LEFT": ["kiri", "belok kiri", "left", "turn left"],
    "RIGHT": ["kanan", "belok kanan", "right", "turn right"],
    "STOP": ["stop", "berhenti", "diam", "diem", "rem", "tunggu", "halt", "wait", "pause"],
    "LIGHT_ON": ["nyalakan", "nyalain", "hidupkan", "hidupin", "turn on"],
    "LIGHT_OFF": ["matikan", "matiin", "padamkan", "dimatikan", "turn off"],
    "SPEED_SET": ["pelan", "cepat", "cepet", "kenceng", "kencang", "lambat", "santai", "slow", "fast"],
    "MODE_MANUAL": ["mode manual"],
    "MODE_AVOID": ["mode avoid"],
    "MODE_FOLLOW": ["mode follow"],
    "MODE_SPIN": ["mode spin", "mode spinning", "mode berputar"],
    "MODE_PATROL": ["mode patroli", "patroli", "mode ronda", "patrol mode"],
    "AUTODIM_ON": ["auto dim", "autodim", "mode auto dim", "nyalakan auto dim", "nyalain auto dim", "aktifkan auto dim", "lampu kedip", "kedap kedip"],
    "AUTODIM_OFF": ["matikan auto dim", "matiin auto dim", "nonaktifkan auto dim", "auto dim off", "matikan kedip", "matiin dim"],
}


def build_phrase_banks() -> dict[str, list[str]]:
    fwd_id = [
        "maju", "jalan", "jalankan", "jalankan mobil", "jalan maju", "bergerak maju",
        "maju ke depan", "jalan ke depan", "jalan kedepan", "pergi ke depan",
        "lurus", "jalan lurus", "maju lurus", "terus lurus", "maju terus",
        "jalan terus", "gas maju", "majuin", "majukan", "gas ke depan",
        "dorong maju", "melaju", "gerak maju", "maju dikit", "maju sedikit",
        "maju bentar", "maju sebentar", "majuin dikit", "jalan dikit",
        "maju terus aja", "lurus aja", "maju aja", "lurus terus",
        "gaskeun", "cuss maju", "maju mobil",
    ]
    fwd_en = [
        "forward", "go forward", "move forward", "drive forward", "go straight",
        "move straight", "straight ahead", "drive straight", "keep going forward",
        "keep going straight", "move ahead", "go ahead forward", "ahead",
        "move forward a bit", "go forward a little", "move slightly forward",
        "forwad", "go forwad", "move froward",
    ]

    bwd_id = [
        "mundur", "jalan mundur", "bergerak mundur", "mundur ke belakang",
        "jalan ke belakang", "ke belakang", "mundurin", "mundurkan", "atret",
        "gas mundur", "mundur lurus", "tarik mundur", "balik mundur", "geser mundur",
        "mundur dikit", "mundur sedikit", "mundur bentar", "mundur sebentar",
        "mundurin dikit", "atret dikit", "mundur terus", "ke blkg", "mundur aja",
    ]
    bwd_en = [
        "backward", "backwards", "go backward", "go back", "move back", "move backward",
        "drive backward", "reverse", "back up", "backup", "go reverse",
        "reverse a bit", "back up a little", "move back slightly", "backwrd", "revers",
    ]

    left_id = [
        "belok kiri", "kiri", "putar kiri", "arah kiri", "ke kiri", "belokin kiri",
        "belokin ke kiri", "banting kiri", "serong kiri", "nikung kiri", "ambil kiri",
        "putar ke kiri", "belok ke kiri", "belo kiri", "belok sebelah kiri",
        "belok ke sebelah kiri", "muter kiri", "belok kiri dikit", "belok kiri sedikit",
        "geser kiri", "belok kiri aja", "putar balik kiri", "muter balik kiri",
        "putar balik ke kiri", "muter balik ke kiri", "puter balik ke kiri",
        "balik arah ke kiri", "putar balik sebelah kiri",
        "balik kiri", "turn kiri", "go kiri", "belok left",
    ]
    left_en = [
        "left", "turn left", "go left", "steer left", "rotate left", "veer left",
        "bear left", "left turn", "spin left", "swing left", "take a left",
        "turn left a bit", "turn left slightly", "go left a little",
        "u turn left", "left u turn", "trun left", "lefft",
    ]

    right_id = [
        "belok kanan", "kanan", "putar kanan", "arah kanan", "ke kanan", "belokin kanan",
        "belokin ke kanan", "banting kanan", "serong kanan", "nikung kanan", "ambil kanan",
        "putar ke kanan", "belok ke kanan", "belo kanan", "belok sebelah kanan",
        "belok ke sebelah kanan", "muter kanan", "belok kanan dikit", "belok kanan sedikit",
        "geser kanan", "belok kanan aja", "putar balik", "puter balik", "muter balik",
        "balik arah", "putar balik kanan", "balik kanan", "turn kanan", "go kanan", "belok right",
        "putar balik ke kanan", "muter balik ke kanan", "puter balik ke kanan",
        "balik arah ke kanan", "putar balik sebelah kanan",
    ]
    right_en = [
        "right", "turn right", "go right", "steer right", "rotate right", "veer right",
        "bear right", "right turn", "spin right", "swing right", "take a right",
        "turn right a bit", "turn right slightly", "go right a little",
        "u turn", "u-turn", "uturn", "do a u turn", "make a u turn", "turn around",
        "flip around", "u turn right", "right u turn", "trun right", "rgiht",
    ]

    stop_id = [
        "berhenti", "stop", "setop", "diam", "diem", "diyam", "berhenti dulu", "diam di tempat",
        "diam di situ", "berhenti di situ", "berhenti semua", "rem", "ngerem",
        "berhenti total", "tahan", "jangan gerak", "jangan jalan", "berhenti bergerak",
        "pause", "jeda", "standby", "tunggu", "stopp", "berhenti bentar", "diam bentar",
        "tunggu sebentar", "diam sebentar", "tunggu dikit", "diam dulu", "berhenti aja",
        "diem aja", "stop dulu", "rem total", "berhentikan", "berhentikan mobil",
        "hentikan", "hentikan mobil", "parkir", "stop mobil",
        "matikan mobil", "matikan mesin", "matikan motor", "matikan mobilnya", "matikan semua",
        "matiin mobil", "matiin mesin", "matiin motor",
    ]
    stop_en = [
        "stop", "halt", "brake", "freeze", "wait", "hold", "hold position",
        "stand by", "standby", "stop moving", "stop now", "stop completely",
        "stop car", "stop the car", "stop everything", "shut down car", "turn off car",
        "park", "pause", "wait a bit", "wait a second", "wait a little", "hold on",
        "stay still", "don't move", "do not move", "brake now", "stopp",
    ]

    light_on_id = [
        "nyalakan", "nyalain", "dinyalakan", "hidupkan", "hidupin", "dihidupkan",
        "nyalakan lampu", "hidupkan lampu", "lampu nyala", "lampu on",
        "nyalain lampu", "hidupin lampu", "buka lampu", "nyalakan led",
        "hidupkan led", "lampu depan nyala", "nyalain lampu depan",
        "terangin lampu", "lampu hidup", "aktifkan lampu", "lampu utama nyala",
        "nyalakan lampu sorot", "nyalain led depan", "hidupin lampu mobil",
        "nyalakan lampu mobil", "lampu depan on", "kasih lampu", "nyalakan penerangan",
        "nyalain lampunya", "hidupin lampunya", "nyalakan lampunya",
        "lampunya nyalain", "lampunya hidupin", "lampunya dinyalakan", "lampu dinyalakan",
        "lampu nyalakan", "lampu nyalain", "lampu hidupkan", "lampu hidupin",
        "lampu depan nyalakan", "lampu depan hidupkan", "lampu depan dinyalakan",
        "lampu mobil on", "nyalain senter", "idupin lampu", "nyalain lednya",
    ]
    light_on_en = [
        "turn on", "switch on",
        "turn on light", "turn on lights", "turn on the light", "turn on the lights",
        "turn on headlight", "turn on headlights", "turn on the headlights",
        "switch on lights", "switch on the light", "lights on", "light on",
        "headlights on", "headlight on", "led on", "turn on led", "lamp on",
        "enable light", "activate lights", "power on light", "headlite on",
        "nyalain light", "hidupin headlights", "turn on lampu", "lampu on please",
    ]

    light_off_id = [
        "matikan", "matiin", "dimatikan", "padamkan", "dipadamkan",
        "matikan lampu", "padamkan lampu", "lampu mati", "lampu off",
        "matiin lampu", "tutup lampu", "matikan led", "matiin led",
        "lampu depan mati", "matiin lampu depan", "nonaktifkan lampu",
        "gelapin lampu", "lampu padam", "matikan lampu sorot",
        "matiin led depan", "matikan lampu mobil", "lampu depan off",
        "pateni lampu", "matikan penerangan", "matiin lampunya", "matikan lampunya",
        "matikan semua lampu", "matiin semua lampu", "lampu dimatikan",
        "lampunya dimatikan", "lampunya matiin", "lampu matikan", "lampu matiin",
        "lampu depan matikan", "lampu depan dimatikan", "lampu padamkan",
        "lampu mobil matikan", "lampu mobil off", "matiin lednya", "matikan senter",
    ]
    light_off_en = [
        "turn off", "switch off", "lights out",
        "turn off light", "turn off lights", "turn off the light", "turn off the lights",
        "turn off headlight", "turn off headlights", "turn off the headlights",
        "switch off lights", "switch off the light", "lights off", "light off",
        "headlights off", "headlight off", "led off", "turn off led", "lamp off",
        "kill the lights", "kill lights", "disable light", "deactivate lights",
        "power off light", "headlite off", "matiin light", "turn off lampu", "lampu off please",
    ]

    mode_manual_id = [
        "mode manual", "ganti mode manual", "aktifkan mode manual",
        "pindah ke manual", "kontrol manual", "set mode manual",
        "balik ke manual", "kendali manual", "manual mode", "jadi manual",
        "ubah ke mode manual", "masuk mode manual", "pindah mode manual",
        "mode kendali manual", "setel manual", "mode biasa", "pindah manual",
        "modenya manual", "ganti ke manual",
    ]
    mode_manual_en = [
        "switch to manual", "switch to manual mode", "go manual", "manual control",
        "set manual mode", "enable manual mode", "activate manual mode",
        "back to manual", "change mode to manual", "turn on manual mode",
    ]

    mode_avoid_id = [
        "mode hindari rintangan", "hindari rintangan", "hindari tabrakan",
        "mode avoid", "mode otomatis hindar", "aktifkan hindari rintangan",
        "mode anti nabrak", "hindarin halangan", "mode deteksi rintangan",
        "ganti mode avoid", "mode menghindar", "mode penghindar halangan",
        "hindari halangan", "mode efoid", "aktifkan mode avoid",
        "pindah ke mode hindari rintangan", "auto avoid", "modenya avoid",
        "pindah avoid", "mode avoid obstacle", "ganti ke avoid", "anti tabrakan",
    ]
    mode_avoid_en = [
        "avoid mode", "avoid obstacle", "obstacle avoidance", "avoid obstacles",
        "switch to avoid mode", "enable avoid mode", "activate avoid mode",
        "set avoid mode", "auto obstacle avoid", "collision avoidance mode",
        "dodge obstacles mode", "turn on obstacle avoidance", "anti crash mode",
    ]

    mode_follow_id = [
        "mode ikuti objek", "ikuti objek", "ikuti saya", "ikutin aku",
        "mode follow", "mode mengikuti", "ikuti benda", "aktifkan mode ikuti",
        "ikutin di depan", "ganti mode follow", "mode ngikut", "ikuti target",
        "mode folow", "ikutin saya", "aktifkan mode follow", "pindah ke mode ikuti",
        "ikuti orang", "ikutin gue", "ikutin gw", "modenya follow", "pindah follow",
        "ganti ke follow", "mode ngejar", "kejar objek",
    ]
    mode_follow_en = [
        "follow mode", "follow object", "follow me", "follow target", "follow person",
        "switch to follow mode", "enable follow mode", "activate follow mode",
        "set follow mode", "object tracking mode", "tracking mode", "turn on follow mode",
        "chase object mode", "auto follow",
    ]

    mode_spin_id = [
        "mode spin", "mode spinning", "aktifkan mode spin", "aktifkan mode spinning",
        "pindah ke mode spin", "mode berputar", "berputar terus", "spin terus",
        "ganti ke spin", "ganti mode spin", "modenya spin", "pindah spin",
        "set mode spin", "masuk mode spin", "ubah ke mode spin", "aktifkan spinning",
        "modenya spinning", "pindah ke spinning", "mode muter terus",
    ]
    mode_spin_en = [
        "spin mode", "spinning mode", "switch to spin mode", "switch to spinning mode",
        "enable spin mode", "enable spinning mode", "activate spin mode",
        "activate spinning mode", "set spin mode", "turn on spin mode",
        "go spin mode", "keep spinning", "start spinning",
    ]

    mode_patrol_id = [
        "mode patroli", "patroli", "aktifkan mode patroli", "pindah ke mode patroli",
        "ganti mode patroli", "ganti ke patroli", "mode ronda", "mulai patroli",
        "keliling", "mode keliling", "modenya patroli", "pindah patroli",
        "set mode patroli", "masuk mode patroli", "ubah ke mode patroli",
        "patroli keliling", "mode jaga", "ronda keliling", "auto patroli",
    ]
    mode_patrol_en = [
        "patrol mode", "switch to patrol mode", "enable patrol mode", "activate patrol mode",
        "set patrol mode", "start patrol", "patrol around", "turn on patrol mode",
        "auto patrol", "go patrol mode", "start patrolling",
    ]

    autodim_targets = (
        "auto dim", "autodim", "dim", "dimmer", "dimer",
        "lampu dim", "lampu dimmer", "dim otomatis", "auto dimmer",
        "kedip", "kedap kedip", "lampu kedip", "lampu kedap kedip",
        "kedip otomatis", "lampu kedip otomatis",
        "mode auto dim", "mode dim", "mode kedip", "lampu hazard",
    )
    autodim_on_verbs = (
        "nyalakan", "nyalain", "hidupkan", "hidupin", "idupin",
        "aktifkan", "aktifin", "pakai", "pake", "gunakan",
        "mulai", "jalankan", "set", "setel", "pasang",
        "ganti ke", "pindah ke", "masuk", "buka", "kasih",
    )
    autodim_off_verbs = (
        "matikan", "matiin", "nonaktifkan", "nonaktifin", "padamkan",
        "hentikan", "berhentikan", "tutup", "cabut", "lepas",
        "hilangkan", "hapus", "pateni", "batalin", "batalkan",
    )
    autodim_on_id = [
        "auto dim", "autodim", "dim", "dimmer",
        "mode auto dim", "mode autodim", "mode dim", "mode dimmer",
        "mode kedip", "mode kedap kedip", "mode lampu kedip", "mode kedip otomatis",
        "auto dim on", "autodim on", "dim on", "dimmer on", "kedip on",
        "lampu dim on", "lampu kedip on", "lampu dim nyala", "lampu kedip nyala",
        "auto dim nyala", "auto dim aktif", "dim aktif", "kedip otomatis aktif", "kedap kedip",
        *[f"{v} {t}" for v in autodim_on_verbs for t in autodim_targets],
        "auto dim nyalakan", "auto dim nyalain", "auto dim aktifkan", "auto dim hidupkan",
        "auto dimnya nyalain", "auto dimnya aktifkan", "auto dimnya hidupin",
        "lampu dimnya nyalain", "lampu kedipnya nyalain", "kedipnya nyalain",
        "dimnya nyalain", "dimnya aktifkan", "auto dim dinyalakan", "auto dim diaktifkan",
    ]
    autodim_targets_en = (
        "auto dim", "autodim", "dim", "dimmer", "auto dimmer",
        "dim mode", "auto dim mode", "blink", "auto blink", "blinking",
        "blinking lights", "flashing lights", "proximity blink",
        "dim light", "dim lights", "lampu dim", "kedip",
    )
    autodim_on_en = [
        "auto dim mode", "dimmer mode", "auto blink mode", "blink mode",
        "auto dim on", "auto dimmer on",
        *[f"{v} {t}" for v in ("turn on", "switch on", "enable", "activate", "start", "set", "use", "power on", "engage") for t in autodim_targets_en],
        "nyalain auto dim", "hidupin auto dimmer", "turn on lampu kedip", "enable auto dim please",
    ]
    autodim_off_id = [
        "auto dim off", "autodim off", "dim off", "dimmer off", "kedip off",
        "lampu dim off", "lampu kedip off", "auto dim mati", "auto dim nonaktif",
        "dim mati", "lampu kedip mati", "kedip berhenti",
        "stop kedip", "stop auto dim", "stop dim", "berhenti kedip", "berhenti auto dim",
        *[f"{v} {t}" for v in autodim_off_verbs for t in autodim_targets],
        "auto dim matikan", "auto dim matiin", "auto dim nonaktifkan",
        "auto dim dimatikan", "auto dim dinonaktifkan", "auto dimnya matiin",
        "auto dimnya matikan", "auto dimnya nonaktifkan", "lampu dimnya matiin",
        "lampu kedipnya matiin", "kedipnya matiin", "dimnya matiin", "dimnya matikan",
    ]
    autodim_off_en = [
        "auto dim off", "auto dimmer off", "blink off",
        *[f"{v} {t}" for v in ("turn off", "switch off", "disable", "deactivate", "stop", "kill", "cancel", "end") for t in autodim_targets_en],
        "matiin auto dimmer", "turn off lampu kedip", "disable auto dim please",
    ]

    speed_base_id = [
        "pelan", "lebih pelan", "pelan dikit", "pelan banget", "kecepatan pelan",
        "pelan pelan", "pelan aja", "kurangi kecepatan", "kurangin kecepatan",
        "turunin kecepatan", "turunkan kecepatan", "perlambat", "pelanin", "pelankan",
        "kecepatan rendah", "speed pelan", "speed rendah", "lambat", "lebih lambat",
        "lambatin", "pelanin dikit", "kecepatannya pelan", "speednya pelan", "santai",
        "kecepatan sedang", "kecepatan normal", "kecepatan standar", "speed normal",
        "speed sedang", "speed standar", "kecepatan biasa",
        "cepat", "cepet", "lebih cepat", "lebih cepet", "cepat dikit",
        "kecepatan cepat", "kecepatan maksimal", "kecepatan tinggi", "ngebut",
        "gas pol", "gaspol", "tambah kecepatan", "tambahin kecepatan",
        "naikin kecepatan", "naikkan kecepatan", "percepat", "kencengin", "kenceng",
        "kencang", "lebih kencang", "lebih kenceng", "speed maksimal", "speed penuh",
        "kecepatan penuh", "kecepatan tinggi banget", "gas poll", "cepetin",
        "speed full", "spid pol",
    ]
    speed_base_en = [
        "slow", "slow down", "go slow", "slow speed", "low speed", "reduce speed",
        "slower", "go slower", "speed down", "medium", "normal", "medium speed",
        "normal speed", "default speed", "average speed", "fast", "fast speed",
        "go fast", "speed up", "faster", "go faster", "high speed", "max speed",
        "maximum speed", "full speed", "top speed", "boost speed", "turbo speed",
    ]

    banks: dict[str, list[str]] = {
        "FORWARD": [
            *fwd_id, *fwd_en,
            *[f"{v} {n} {u}" for v in ("maju", "jalan maju", "lurus", "maju terus", "majuin", "gas maju")
              for n in random.sample(NUMS_ID, 12) for u in DIST_UNITS_ID],
            *[f"{v} sejauh {n} {u}" for v in ("maju", "jalan maju", "bergerak maju")
              for n in ("1", "1.5", "2", "3", "50", "100", "satu", "dua", "setengah") for u in ("meter", "cm", "sentimeter")],
            *[f"{v} {n} {u}" for v in ("maju", "jalan maju", "lurus", "maju terus", "gas maju")
              for n in ("1", "2", "3", "4", "5", "10", "satu", "dua", "tiga", "lima") for u in TIME_UNITS_ID],
            *[f"{v} selama {n} {u}" for v in ("maju", "jalan maju", "lurus")
              for n in ("1", "2", "3", "5", "satu", "dua", "lima") for u in ("detik", "sekon", "menit")],
            *[f"{v} {n} {u}" for v in ("go forward", "move forward", "drive forward", "forward", "go straight")
              for n in random.sample(NUMS_EN, 10) for u in DIST_UNITS_EN],
            *[f"{v} {n} {u}" for v in ("go forward", "move forward", "drive straight", "forward", "go straight")
              for n in ("1", "2", "3", "4", "5", "10", "one", "two", "three", "five") for u in TIME_UNITS_EN],
            *[f"{v} for {n} {u}" for v in ("go forward", "move forward", "go straight")
              for n in ("1", "2", "3", "5", "two", "three", "five") for u in ("seconds", "sec", "minutes", "meters")],
        ],
        "BACKWARD": [
            *bwd_id, *bwd_en,
            *[f"{v} {n} {u}" for v in ("mundur", "jalan mundur", "atret", "mundurin", "gas mundur")
              for n in random.sample(NUMS_ID, 12) for u in DIST_UNITS_ID],
            *[f"{v} sejauh {n} {u}" for v in ("mundur", "jalan mundur")
              for n in ("1", "1.5", "2", "30", "50", "satu", "satu setengah", "dua") for u in ("meter", "cm", "sentimeter")],
            *[f"{v} {n} {u}" for v in ("mundur", "jalan mundur", "atret", "mundur terus")
              for n in ("1", "2", "3", "4", "5", "10", "satu", "dua", "tiga") for u in TIME_UNITS_ID],
            *[f"{v} selama {n} {u}" for v in ("mundur", "jalan mundur")
              for n in ("1", "2", "3", "5", "satu", "dua") for u in ("detik", "menit")],
            *[f"{v} {n} {u}" for v in ("go backward", "move backward", "go back", "reverse", "back up")
              for n in random.sample(NUMS_EN, 10) for u in DIST_UNITS_EN],
            *[f"{v} {n} {u}" for v in ("go backward", "move back", "reverse", "back up")
              for n in ("1", "2", "3", "5", "one", "two", "three") for u in TIME_UNITS_EN],
            *[f"{v} for {n} {u}" for v in ("reverse", "back up", "go back")
              for n in ("1", "2", "3", "5", "two", "three") for u in ("seconds", "sec", "meters")],
        ],
        "LEFT": [
            *left_id, *left_en,
            *[f"{v} {d} {u}" for v in ("belok kiri", "putar kiri", "ke kiri", "belokin kiri", "belo kiri")
              for d in DEGREES_ID for u in DEG_UNITS_ID],
            *[f"{v} {n} {u}" for v in ("belok kiri", "putar kiri", "ke kiri", "belok kiri selama")
              for n in ("1", "2", "3", "4", "satu", "dua", "tiga") for u in ("detik", "sekon")],
            *[f"{v} {d} {u}" for v in ("turn left", "go left", "rotate left", "left", "steer left")
              for d in DEGREES_EN for u in DEG_UNITS_EN],
            *[f"{v} {n} {u}" for v in ("turn left", "rotate left", "go left")
              for n in ("1", "2", "3", "one", "two") for u in ("second", "seconds", "sec")],
            *[f"{v} for {n} seconds" for v in ("turn left", "rotate left") for n in ("1", "2", "3", "two")],
            *[f"{v} {d} {u}" for v in ("turn kiri", "belok left") for d in ("30", "45", "90", "180") for u in ("derajat", "degrees")],
        ],
        "RIGHT": [
            *right_id, *right_en,
            *[f"{v} {d} {u}" for v in ("belok kanan", "putar kanan", "ke kanan", "belokin kanan", "belo kanan")
              for d in DEGREES_ID for u in DEG_UNITS_ID],
            *[f"{v} {n} {u}" for v in ("belok kanan", "putar kanan", "ke kanan", "belok kanan selama")
              for n in ("1", "2", "3", "4", "satu", "dua", "tiga") for u in ("detik", "sekon")],
            *[f"{v} {d} {u}" for v in ("turn right", "go right", "rotate right", "right", "steer right")
              for d in DEGREES_EN for u in DEG_UNITS_EN],
            *[f"{v} {n} {u}" for v in ("turn right", "rotate right", "go right")
              for n in ("1", "2", "3", "one", "two") for u in ("second", "seconds", "sec")],
            *[f"{v} for {n} seconds" for v in ("turn right", "rotate right") for n in ("1", "2", "3", "two")],
            *[f"{v} {d} {u}" for v in ("turn kanan", "belok right") for d in ("30", "45", "90", "180") for u in ("derajat", "degrees")],
        ],
        "STOP": [
            *stop_id, *stop_en,
            *[f"{v} {n} {u}" for v in ("diam", "diem", "diyam", "berhenti", "stop", "tunggu", "jeda")
              for n in ("1", "2", "3", "5", "10", "15", "30", "satu", "dua", "tiga", "lima", "sepuluh") for u in TIME_UNITS_ID],
            *[f"{v} selama {n} {u}" for v in ("diam", "berhenti", "tunggu")
              for n in ("1", "2", "3", "5", "10", "dua", "lima") for u in ("detik", "menit")],
            *[f"{v} {n} {u}" for v in ("stop", "wait", "pause", "hold", "freeze")
              for n in ("1", "2", "3", "5", "10", "one", "two", "three", "five", "ten") for u in TIME_UNITS_EN],
            *[f"{v} for {n} {u}" for v in ("stop", "wait", "pause", "hold")
              for n in ("1", "2", "3", "5", "10", "two", "five") for u in ("seconds", "sec", "minutes")],
        ],
        "LIGHT_ON": [*light_on_id, *light_on_en],
        "LIGHT_OFF": [*light_off_id, *light_off_en],
        "AUTODIM_ON": [*autodim_on_id, *autodim_on_en],
        "AUTODIM_OFF": [*autodim_off_id, *autodim_off_en],
        "MODE_MANUAL": [*mode_manual_id, *mode_manual_en],
        "MODE_AVOID": [*mode_avoid_id, *mode_avoid_en],
        "MODE_FOLLOW": [*mode_follow_id, *mode_follow_en],
        "MODE_SPIN": [*mode_spin_id, *mode_spin_en],
        "MODE_PATROL": [*mode_patrol_id, *mode_patrol_en],
        "SPEED_SET": [
            *speed_base_id, *speed_base_en,
            *[f"{v} {s}" for v in (
                "atur kecepatan", "kecepatan", "set speed", "speed", "spid",
                "ganti kecepatan ke", "ubah speed jadi", "setel kecepatan di",
                "set speed to", "change speed to", "kecepatannya", "speednya",
            ) for s in SPEEDS_ALL],
            *[f"{v} {p} persen" for v in ("kecepatan", "speed", "atur kecepatan", "set speed") for p in PERCENTS_ALL],
            *[f"{v} {p} percent" for v in ("speed", "set speed", "set speed to", "kecepatan") for p in PERCENTS_ALL],
            *[f"{v} {p}%" for v in ("kecepatan", "speed", "set speed") for p in ("20", "25", "50", "75", "80", "100")],
        ],
    }
    return banks


HARD_NEGATIVES: list[str] = [
    # Ambiguous bare words (MUST NOT trigger actions!)
    "belok", "turn", "mode", "kecepatan", "speed", "lampu", "lamp", "light", "lights",
    "mesin", "mobil", "car", "putar", "muter", "arah", "depan", "belakang", "lebih",
    # Everyday Indonesian non-command sentences & household appliances
    "pergi ke pasar", "pergi ke kampus", "pergi sekolah", "pergi makan",
    "buka pintu rumah", "buka pintu kamar", "tutup jendela", "tutup jendela kamar",
    "tolong ambilkan minum", "ambilkan buku di meja", "coba cek aplikasi",
    "buka aplikasi whatsapp", "kirim foto ke grup", "matikan ac kamar",
    "matikan tv ruang tamu", "matikan kipas angin", "nyalakan kipas angin",
    "nyalakan ac kamar", "nyalakan tv", "matikan kompor", "nyalakan komputer",
    "matikan laptop", "restart hp", "buka browser", "cari lagu enak",
    "halo apa kabar", "hai apa kabar hari ini", "siapa nama kamu", "kamu siapa",
    "jam berapa sekarang", "hari ini tanggal berapa", "cuaca hari ini bagaimana",
    "terima kasih banyak", "makasih ya", "kamu pintar sekali", "selamat pagi",
    "selamat siang", "selamat malam", "beli makan di mana", "buka youtube",
    "hitung satu tambah satu", "ceritakan lelucon", "siapa presiden indonesia",
    "apa arti hidup", "tes suara satu dua tiga", "cek baterai", "sisa baterai berapa",
    "berapa jarak sensor", "status mobil sekarang", "halo", "hai", "oke siap", "mantap",
    "bagus banget", "keren", "buka kamera", "telepon ibu", "kirim pesan ke teman",
    "berapa kecepatan maksimal mobil ini", "apa saja mode yang ada",
    "bagaimana cara kerja sensor jarak", "kenapa mobil ini lambat", "ini mobil apa",
    "kapan ujiannya", "besok kuliah jam berapa", "tolong cari resep nasi goreng",
    "coba tes", "test", "testing", "tes satu dua", "cek suara", "cek mic",
    # Idioms & confusing words
    "maju terus pantang mundur", "maju mundur cantik", "maju mundur syahrini",
    "lihat kiri kanan sebelum menyeberang", "tengok kiri kanan", "dia duduk di sebelah kanan",
    "tangan kiri saya pegal", "pendapat kamu benar", "semoga kamu maju sukses",
    "jangan menyerah terus maju dalam hidup", "putaran mesin terlalu tinggi",
    # Household lights / appliances
    "matikan tv", "nyalakan ac", "matiin tv kamar", "lampu kamar mati",
    "lampu ruang tamu nyala", "nyalakan lampu dapur", "matikan lampu kamar tidur",
    "lampu teras belum nyala", "putar lagu", "nyalakan musik", "putar musik pop",
    "kecilkan volume lagu", "besarkan suara tv", "kecepatan internet lambat sekali",
    "wifi ini lambat banget", "modem mati", "speedtest internet hari ini",
    "kipasnya pelan banget",
    # English chitchat, questions, household appliances & ambiguous words
    "hello how are you", "what is your name", "what time is it", "good morning",
    "good night", "thank you so much", "thanks a lot", "tell me a joke",
    "what is the weather today", "play some music", "turn on the music",
    "turn off the tv", "turn on the ac", "turn off bedroom lights",
    "turn on the kitchen light", "my room light is broken", "switch off the fan",
    "how fast is this car", "what modes do you have", "check the battery level",
    "how far is the obstacle", "what is the distance", "you are right",
    "that is right", "i left my keys at home", "she left ten minutes ago",
    "turn left on main street tomorrow", "my internet speed is so slow",
    "why is this so slow", "wait a minute what did you say", "stop talking about that",
    "read the story", "open instagram", "call mom", "send a whatsapp message",
    "what is two plus two", "who invented the car", "testing one two three",
    "all right sounds good", "alright thanks", "ok cool", "nice job",
    "open the door", "close the window", "go to the market", "check the app",
    # Bare unit / duration & standalone STT-noise phrases (MUST remain O!)
    "detik", "1 detik", "2 detik", "meter", "1 meter", "cm", "50 cm",
    "derajat", "90 derajat", "menit", "1 menit", "5 detik lagi hujan",
    "sekitar 1 detik", "jam 1 detik", "yang 1 detik",
    # Unsupported acrobatics / physical / vehicle actions (anti-hallucination!)
    "kayang", "salto", "salto ke depan", "terbang", "terbang tinggi", "mobil terbang",
    "lompat", "loncat", "koprol", "guling", "guling guling", "push up", "sit up", "pull up",
    "stand up", "wake up", "pick up", "clean up", "give up", "shut up", "warm up",
    "handstand", "backflip", "do a backflip", "fly away", "jump high",
    "berenang", "menyelam", "menari", "joget", "berdansa", "nyanyi", "bernyanyi",
    "klakson", "bunyikan klakson", "honk the horn", "drift", "ngepot", "wheelie", "standing",
    "tembak", "roket", "laser", "buka bagasi", "buka kap mesin", "tutup kap mesin",
    "nyalakan klakson", "matikan klakson", "nyalakan wiper", "matikan wiper",
    "nyalakan radio", "matikan radio", "mode joget", "mode kayang", "mode terbang",
    "mode turbo", "mode salto", "mode tidur",
    # "dim*" & "pergi" false-trigger confusers
    "dimana", "di mana", "dimana kamu", "dimana mobilnya", "dimsum", "dimsum enak",
    "dimas", "dimas pergi", "dia pergi", "aku pergi", "pergi tidur", "pergi main",
    "pergi kerja", "pergi jauh", "dimakan", "dimakan kucing", "diminum", "diminta",
    "dimulai", "dimensi", "dimiliki", "dimarahin", "dimasukin", "dimasak",
]

# ~260 everyday Indonesian & English non-command words for open-vocab O robustness
OPEN_VOCAB_O_WORDS: list[str] = [
    # Indonesian everyday nouns/verbs/adjectives
    "aku", "saya", "kamu", "dia", "mereka", "kita", "kami", "ini", "itu", "sini", "situ", "sana",
    "rumah", "kamar", "dapur", "kantor", "sekolah", "kampus", "pasar", "toko", "jalanin",
    "makan", "minum", "tidur", "mandi", "belajar", "kerja", "main", "baca", "tulis", "nonton",
    "dengar", "lihat", "tonton", "beli", "jual", "masak", "cuci", "sapu", "buka", "tutup",
    "ambil", "taruh", "simpan", "buang", "cari", "temu", "tanya", "jawab", "cerita", "nyanyi",
    "meja", "kursi", "pintu", "jendela", "lemari", "kasur", "bantal", "selimut", "gelas", "piring",
    "sendok", "garpu", "botol", "buku", "pensil", "pulpen", "kertas", "tas", "sepatu", "baju",
    "celana", "topi", "kacamata", "payung", "kunci", "dompet", "uang", "handphone", "laptop",
    "komputer", "layar", "speaker", "headset", "charger", "kabel", "baterai", "modem", "router",
    "wifi", "internet", "sinyal", "kuota", "pulsa", "aplikasi", "pesan", "foto", "video", "musik",
    "lagu", "suara", "volume", "berita", "cuaca", "hujan", "panas", "dingin", "angin", "mendung",
    "pagi", "siang", "sore", "malam", "besok", "kemarin", "nanti", "minggu", "bulan", "tahun",
    "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "makan", "nasi", "roti", "mie", "kopi",
    "teh", "susu", "air", "jus", "buah", "sayur", "ayam", "ikan", "daging", "garam", "gula",
    "besar", "kecil", "tinggi", "pendek", "panjang", "lebar", "berat", "ringan", "mahal", "murah",
    "bagus", "jelek", "baru", "lama", "bersih", "kotor", "ramai", "sepi", "senang", "sedih",
    "marah", "capek", "lapar", "haus", "ngantuk", "sehat", "sakit", "sibuk", "bosan", "bingung",
    "enak", "manis", "asin", "pedas", "pahit", "asam", "merah", "biru", "hijau", "kuning", "hitam",
    "putih", "abu", "coklat", "ungu", "jingga", "kucing", "anjing", "burung", "pohon", "bunga",
    "taman", "sungai", "gunung", "pantai", "kota", "desa", "dosen", "teman", "keluarga", "ibu",
    "ayah", "kakak", "adik", "guru", "dokter", "ujian", "tugas", "kuliah", "nilai", "kelas",
    "halaman", "kalender", "jadwal", "alarm", "tanggal", "waktu", "harga", "diskon", "ongkir",
    # English everyday non-command words
    "the", "is", "are", "was", "were", "have", "has", "had", "will", "would", "could", "should",
    "about", "today", "tomorrow", "yesterday", "morning", "evening", "night", "weather", "rain",
    "sunny", "cloudy", "hot", "cold", "water", "coffee", "tea", "food", "lunch", "dinner",
    "breakfast", "kitchen", "bedroom", "bathroom", "garden", "office", "school", "market", "store",
    "door", "window", "table", "chair", "book", "paper", "phone", "computer", "screen", "music",
    "song", "movie", "game", "picture", "photo", "email", "message", "friend", "family", "mother",
    "father", "brother", "sister", "teacher", "student", "homework", "exam", "meeting", "schedule",
    "clock", "calendar", "battery", "signal", "internet", "network", "browser", "camera", "app",
    "kitchen", "bedroom", "living", "room", "television", "radio", "fan", "conditioner", "fridge",
    "happy", "tired", "hungry", "thirsty", "busy", "boring", "nice", "good", "great", "awesome",
    "clean", "dirty", "big", "small", "heavy", "cheap", "expensive", "red", "blue", "green", "yellow",
    "black", "white", "cat", "dog", "bird", "tree", "flower", "river", "mountain", "beach", "city",
    "read", "write", "listen", "watch", "sleep", "drink", "eat", "cook", "wash", "buy", "sell",
    "open", "close", "find", "remember", "forget", "learn", "study", "work", "play", "sing", "laugh",
]

NEGATION_BASE: dict[str, list[str]] = {
    "FORWARD": ["maju", "maju 1 meter", "jalan maju", "lurus", "move forward", "go forward", "go straight"],
    "BACKWARD": ["mundur", "mundur 1 meter", "atret", "go backward", "go back", "reverse", "back up"],
    "LEFT": ["belok kiri", "ke kiri", "putar kiri", "turn left", "go left", "left"],
    "RIGHT": ["belok kanan", "ke kanan", "putar kanan", "putar balik", "turn right", "go right", "right", "u turn"],
    "LIGHT_ON": ["nyalakan lampu", "nyalain lampu", "hidupkan lampu", "nyalakan", "turn on lights", "turn on the light", "lights on"],
    "LIGHT_OFF": ["matikan lampu", "matiin lampu", "matikan", "turn off lights", "turn off the light", "lights off"],
    "AUTODIM_ON": ["nyalakan auto dim", "nyalain auto dim", "aktifkan auto dim", "mode auto dim", "auto dim", "lampu kedip", "turn on auto dim", "enable auto dim"],
    "AUTODIM_OFF": ["matikan auto dim", "matiin auto dim", "nonaktifkan auto dim", "turn off auto dim", "disable auto dim"],
    "SPEED_SET": ["ngebut", "gas pol", "tambah kecepatan", "go fast", "speed up"],
    "MODE_AVOID": ["mode avoid", "hindari rintangan", "enable avoid mode"],
    "MODE_FOLLOW": ["mode follow", "ikuti objek", "enable follow mode"],
    "MODE_SPIN": ["mode spin", "mode spinning", "mode berputar", "enable spin mode", "spin mode"],
    "MODE_PATROL": ["mode patroli", "patroli", "mode ronda", "enable patrol mode", "patrol mode"],
    "MODE_MANUAL": ["mode manual", "switch to manual"],
    "STOP": [
        "berhenti", "diam", "wait", "pause",
        "diam 1 detik", "diam 2 detik", "berhenti 1 detik",
        "1 detik", "2 detik", "3 detik", "wait 1 second", "wait 2 seconds",
    ],
}

CONSONANTS = "bcdfghjklmnpqrstvwxyz"
VOWELS = "aeiou"


def _random_pseudo_word(rng: random.Random) -> str:
    """Generate synthetic unseen OOV pseudo-word (safe gibberish / random syllables)."""
    if rng.random() < 0.45:
        length = rng.randint(5, 10)
        return "".join(rng.choice(CONSONANTS) for _ in range(length))
    syls = rng.randint(2, 4)
    return "".join(rng.choice(CONSONANTS) + rng.choice(VOWELS) for _ in range(syls))


def make_span(phrase: str, intent: str) -> tuple[list[str], list[str], list[str]]:
    pairs = tokenize_sequence(phrase)
    raw = [r for r, _ in pairs]
    model = [m for _, m in pairs]
    if not raw:
        return [], [], []
    if intent == "O":
        tags = ["O"] * len(raw)
    else:
        tags = [f"B-{intent}"] + [f"I-{intent}"] * (len(raw) - 1)
    return raw, model, tags


def append_segment(
    raw_all: list[str],
    model_all: list[str],
    tags_all: list[str],
    phrase: str,
    intent: str,
) -> None:
    if not phrase:
        return
    r, m, t = make_span(phrase, intent)
    raw_all.extend(r)
    model_all.extend(m)
    tags_all.extend(t)


def maybe_augment_typo(
    raw_tokens: list[str],
    model_tokens: list[str],
    tags: list[str],
    rng: random.Random,
    prob: float = 0.16,
) -> tuple[list[str], list[str], list[str]]:
    """Apply subtle ASR/STT typos or -nya suffix while keeping BIO tags aligned."""
    if rng.random() > prob:
        return raw_tokens, model_tokens, tags

    candidates = [
        i for i, mt in enumerate(model_tokens)
        if mt != NUM_TOKEN and mt.isalpha() and len(mt) >= 4
    ]
    if not candidates:
        return raw_tokens, model_tokens, tags

    idx = rng.choice(candidates)
    tok = model_tokens[idx]
    mode = rng.random()
    mutated = tok
    if tok in NOUN_NYA_TARGETS and mode < 0.35:
        mutated = tok + "nya"
    elif mode < 0.55:
        mutated = tok + tok[-1]
    elif len(tok) >= 5 and mode < 0.78:
        pos = rng.randint(1, len(tok) - 2)
        mutated = tok[:pos] + tok[pos + 1 :]
    elif len(tok) >= 4:
        pos = rng.randint(1, len(tok) - 3)
        mutated = tok[:pos] + tok[pos + 1] + tok[pos] + tok[pos + 2 :]

    if mutated == tok:
        return raw_tokens, model_tokens, tags

    new_raw = list(raw_tokens)
    new_model = list(model_tokens)
    new_raw[idx] = mutated
    new_model[idx] = mutated
    return new_raw, new_model, tags


def _pick_distinct_intents(rng: random.Random, k: int, allow_repeat_prob: float = 0.18) -> list[str]:
    if rng.random() < allow_repeat_prob:
        return [rng.choice(INTENTS) for _ in range(k)]
    return rng.sample(INTENTS, k)


def generate_dataset(output_path: str = "dataset_bio.jsonl", target_total: int = 60_000, seed: int = 42):
    rng = random.Random(seed)
    random.seed(seed)
    banks = build_phrase_banks()
    compact_banks = {
        intent: [p for p in phrases if len(tokenize_sequence(p)) <= 4]
        for intent, phrases in banks.items()
    }
    compact_short_connectors = ("lalu", "terus", "dan", "then", "and")
    nav_chain_intents = [
        "FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP", "LIGHT_ON", "LIGHT_OFF", "SPEED_SET"
    ]
    orphan_fillers_o = [
        "di yang", "yang", "di", "di sini", "tiap", "ya", "biar", "siang", "tiang",
        "dan", "lalu", "terus",
    ]
    orphan_unit_phrases_o = [
        "detik", "1 detik", "2 detik", "satu detik", "3 detik", "5 detik", "1 menit",
        "meter", "1 meter", "2 meter", "50 cm", "cm", "derajat", "90 derajat",
    ]

    n_single = 14_200
    n_two_zero_conn = 10_200
    n_chain_3_5 = 9_600
    n_chain_6_10 = 4_200
    n_orphan_unit_guard = 2_800
    n_negation = 5_000
    n_hard_neg = target_total - (
        n_single + n_two_zero_conn + n_chain_3_5 + n_chain_6_10 + n_orphan_unit_guard + n_negation
    )

    rows: list[dict] = []
    seen_model_keys: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    span_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()

    def try_add(raw: list[str], model: list[str], tags: list[str], category: str, allow_dup: bool = False) -> bool:
        if not raw or len(raw) > MAX_SEQ_LEN:
            return False
        key = (tuple(model), tuple(tags))
        if not allow_dup and key in seen_model_keys:
            return False
        seen_model_keys.add(key)
        rows.append({
            "raw_text": " ".join(raw),
            "tokens": raw,
            "model_tokens": model,
            "tags": tags,
            "category": category,
        })
        category_counts[category] += 1
        for tg in tags:
            if tg.startswith("B-"):
                span_counts[tg[2:]] += 1
        return True

    # 1a. Explicit short single-word + particle examples so particles ("dong", "ya", etc.) never drop commands!
    for intent, verbs in SHORT_CORE_VERBS.items():
        for verb in verbs:
            r, m, t = make_span(verb, intent)
            try_add(r, m, t, "single", allow_dup=True)
            for particle in SHORT_PARTICLES_O:
                raw, model, tags = [], [], []
                if rng.random() < 0.30:
                    append_segment(raw, model, tags, rng.choice(("tolong", "coba", "eh", "woy", "cuy", "bang")), "O")
                append_segment(raw, model, tags, verb, intent)
                append_segment(raw, model, tags, particle, "O")
                try_add(raw, model, tags, "single", allow_dup=True)

    # 1a-bis. Explicit disambiguation oversampling for commonly confused multi-word phrases
    disambig_phrases: dict[str, list[str]] = {
        "STOP": [
            "matikan mobil", "matikan mesin", "matikan motor", "matikan mobilnya",
            "matikan semua", "matiin mobil", "matiin mesin", "matiin motor",
            "diam", "diem", "diam 1 detik", "diam 2 detik",
        ],
        "LEFT": [
            "muter balik ke kiri", "putar balik ke kiri", "puter balik ke kiri",
            "balik arah ke kiri", "muter balik kiri", "putar balik kiri",
        ],
        "RIGHT": [
            "muter balik ke kanan", "putar balik ke kanan", "puter balik ke kanan",
            "balik arah ke kanan",
        ],
        "LIGHT_ON": [
            "nyalakan lampu", "nyalain lampu", "hidupkan lampu", "hidupin lampu",
            "nyalakan", "nyalain", "nyalakan lampu depan", "nyalakan lampu mobil",
            "lampu nyala", "lampu on", "turn on lights", "turn on light", "lights on",
        ],
        "LIGHT_OFF": [
            "matikan lampu", "matiin lampu", "padamkan lampu", "matikan", "matiin",
            "matikan lampu depan", "matikan lampu mobil", "matiin lampu mobil",
            "lampu mati", "lampu off", "turn off lights", "turn off light", "lights off",
        ],
        "AUTODIM_ON": [
            "auto dim", "autodim", "dim", "mode auto dim",
            "nyalakan auto dim", "nyalain auto dim", "hidupkan auto dim", "aktifkan auto dim",
            "nyalain dim", "nyalakan dim", "nyalakan lampu dim", "nyalain lampu kedip",
            "lampu kedip otomatis", "kedap kedip", "mode kedip",
            "enable auto dim", "turn on auto dim",
        ],
        "AUTODIM_OFF": [
            "matikan auto dim", "matiin auto dim", "nonaktifkan auto dim",
            "matikan dim", "matiin dim", "matikan lampu dim", "matiin lampu kedip",
            "matikan kedip", "auto dim off", "stop kedip",
            "disable auto dim", "turn off auto dim",
        ],
        "FORWARD": [
            "pergi ke depan", "jalan ke depan",
        ],
        "MODE_SPIN": [
            "mode spin", "mode spinning", "mode berputar", "spin mode", "spinning mode",
        ],
        "MODE_PATROL": [
            "mode patroli", "mode ronda", "patroli", "patrol mode",
        ],
    }
    for intent, phrases in disambig_phrases.items():
        for phrase in phrases:
            r, m, t = make_span(phrase, intent)
            try_add(r, m, t, "single", allow_dup=True)
            for _ in range(15):
                raw, model, tags = [], [], []
                if rng.random() < 0.65:
                    append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
                append_segment(raw, model, tags, phrase, intent)
                if rng.random() < 0.65:
                    suf_pool = SHORT_PARTICLES_O if rng.random() < 0.50 else SUFFIXES_O
                    append_segment(raw, model, tags, rng.choice(suf_pool), "O")
                try_add(raw, model, tags, "single", allow_dup=True)
            for _ in range(6):
                raw, model, tags = [], [], []
                other_intent = rng.choice([i for i in nav_chain_intents if i != intent])
                other_phrase = rng.choice(compact_banks[other_intent] or banks[other_intent])
                if rng.random() < 0.50:
                    append_segment(raw, model, tags, phrase, intent)
                    append_segment(raw, model, tags, other_phrase, other_intent)
                else:
                    append_segment(raw, model, tags, other_phrase, other_intent)
                    append_segment(raw, model, tags, phrase, intent)
                try_add(raw, model, tags, "two_zero_conn", allow_dup=True)

    # 1b. Balanced general single-action ID / EN / Slang / Code-Switch
    per_intent_target = max(1, n_single // len(INTENTS))
    current_per_intent = dict(span_counts)
    for intent in INTENTS:
        attempts = 0
        added = current_per_intent.get(intent, 0)
        while added < per_intent_target and attempts < per_intent_target * 10:
            attempts += 1
            raw, model, tags = [], [], []
            append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
            append_segment(raw, model, tags, rng.choice(banks[intent]), intent)
            append_segment(raw, model, tags, rng.choice(SUFFIXES_O), "O")
            raw, model, tags = maybe_augment_typo(raw, model, tags, rng)
            if try_add(raw, model, tags, "single"):
                added += 1

    # 2. 2-action sequences WITHOUT conjunctions (including move+speed combos!)
    priority_pairs = [
        ("LIGHT_ON", "FORWARD"), ("SPEED_SET", "FORWARD"), ("SPEED_SET", "BACKWARD"),
        ("FORWARD", "SPEED_SET"), ("BACKWARD", "SPEED_SET"),
        ("FORWARD", "RIGHT"), ("FORWARD", "LEFT"), ("FORWARD", "STOP"),
        ("BACKWARD", "LEFT"), ("BACKWARD", "RIGHT"), ("BACKWARD", "STOP"),
        ("RIGHT", "FORWARD"), ("LEFT", "FORWARD"), ("STOP", "LIGHT_OFF"),
        ("LIGHT_ON", "SPEED_SET"), ("MODE_MANUAL", "FORWARD"), ("RIGHT", "RIGHT"),
        ("FORWARD", "FORWARD"), ("STOP", "MODE_AVOID"), ("LIGHT_OFF", "MODE_MANUAL"),
        ("LIGHT_OFF", "LIGHT_ON"), ("LIGHT_ON", "LIGHT_OFF"),
        ("FORWARD", "LIGHT_OFF"), ("LEFT", "LIGHT_OFF"), ("RIGHT", "LIGHT_OFF"),
        ("LIGHT_ON", "MODE_PATROL"), ("LIGHT_OFF", "MODE_SPIN"),
        ("STOP", "MODE_SPIN"), ("STOP", "MODE_PATROL"),
        ("LIGHT_ON", "MODE_SPIN"), ("LIGHT_OFF", "MODE_PATROL"),
        ("LIGHT_ON", "AUTODIM_ON"), ("LIGHT_OFF", "AUTODIM_ON"),
        ("LIGHT_ON", "AUTODIM_OFF"), ("AUTODIM_ON", "LIGHT_OFF"),
        ("AUTODIM_OFF", "LIGHT_OFF"), ("AUTODIM_ON", "FORWARD"),
        ("AUTODIM_ON", "MODE_PATROL"), ("AUTODIM_ON", "MODE_SPIN"),
        ("FORWARD", "AUTODIM_ON"), ("STOP", "AUTODIM_OFF"),
    ]
    move_speed_phrases = [
        ("maju pelan", "FORWARD", "pelan", "SPEED_SET"),
        ("maju cepat", "FORWARD", "cepat", "SPEED_SET"),
        ("maju kenceng", "FORWARD", "kenceng", "SPEED_SET"),
        ("mundur pelan", "BACKWARD", "pelan", "SPEED_SET"),
        ("mundur cepat", "BACKWARD", "cepat", "SPEED_SET"),
        ("mundur kenceng", "BACKWARD", "kenceng", "SPEED_SET"),
        ("maju lebih cepat", "FORWARD", "lebih cepat", "SPEED_SET"),
        ("maju lebih pelan", "FORWARD", "lebih pelan", "SPEED_SET"),
        ("go forward slow", "FORWARD", "slow", "SPEED_SET"),
        ("go forward fast", "FORWARD", "fast", "SPEED_SET"),
    ]
    for full_p, i1, p2, i2 in move_speed_phrases:
        p1 = full_p[: -len(p2)].strip()
        for _ in range(12):
            raw, model, tags = [], [], []
            append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
            append_segment(raw, model, tags, p1, i1)
            append_segment(raw, model, tags, p2, i2)
            append_segment(raw, model, tags, rng.choice(SUFFIXES_O), "O")
            try_add(raw, model, tags, "two_zero_conn", allow_dup=True)

    attempts = 0
    while category_counts["two_zero_conn"] < n_two_zero_conn and attempts < n_two_zero_conn * 8:
        attempts += 1
        if rng.random() < 0.40:
            intents = list(rng.choice(priority_pairs))
        else:
            intents = _pick_distinct_intents(rng, 2, allow_repeat_prob=0.18)
        raw, model, tags = [], [], []
        append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
        for idx, intent in enumerate(intents):
            append_segment(raw, model, tags, rng.choice(banks[intent]), intent)
            if idx == 0 and rng.random() < 0.08:
                append_segment(raw, model, tags, rng.choice(("dulu", "aja", "now")), "O")
        append_segment(raw, model, tags, rng.choice(SUFFIXES_O), "O")
        raw, model, tags = maybe_augment_typo(raw, model, tags, rng)
        try_add(raw, model, tags, "two_zero_conn")

    # 3. 3-to-5 action chained sequences mixing zero-connectors + ID/EN/slang connectors
    attempts = 0
    while category_counts["chain_3_5"] < n_chain_3_5 and attempts < n_chain_3_5 * 8:
        attempts += 1
        k = rng.choices([3, 4, 5], weights=[0.50, 0.32, 0.18])[0]
        intents = _pick_distinct_intents(rng, k, allow_repeat_prob=0.20)
        raw, model, tags = [], [], []
        append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
        for idx, intent in enumerate(intents):
            append_segment(raw, model, tags, rng.choice(banks[intent]), intent)
            if idx < k - 1 and rng.random() < 0.52:
                append_segment(raw, model, tags, rng.choice(CONNECTORS_O), "O")
        append_segment(raw, model, tags, rng.choice(SUFFIXES_O), "O")
        raw, model, tags = maybe_augment_typo(raw, model, tags, rng)
        try_add(raw, model, tags, "chain_3_5")

    # 3b. 6-to-10 action long chains (fits MAX_SEQ_LEN=48 using compact phrases + repeats)
    attempts = 0
    while category_counts["chain_6_10"] < n_chain_6_10 and attempts < n_chain_6_10 * 10:
        attempts += 1
        k = rng.choices([6, 7, 8, 9, 10], weights=[0.24, 0.24, 0.26, 0.16, 0.10])[0]
        if rng.random() < 0.40:
            intents = [rng.choice(nav_chain_intents) for _ in range(k)]
        else:
            intents = [rng.choice(INTENTS) for _ in range(k)]
        raw, model, tags = [], [], []
        if rng.random() < 0.25:
            append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
        for idx, intent in enumerate(intents):
            phrase_pool = compact_banks[intent] or banks[intent]
            append_segment(raw, model, tags, rng.choice(phrase_pool), intent)
            if idx < k - 1 and rng.random() < 0.45 and len(raw) < MAX_SEQ_LEN - 4:
                append_segment(raw, model, tags, rng.choice(compact_short_connectors), "O")
        if rng.random() < 0.20:
            append_segment(raw, model, tags, rng.choice(SUFFIXES_O), "O")
        raw, model, tags = maybe_augment_typo(raw, model, tags, rng, prob=0.14)
        try_add(raw, model, tags, "chain_6_10")

    # 3c. Orphan unit/duration tokens & negated durations tagged O near action verbs (anti-bleed guardrail)
    negated_duration_phrases_o = [
        "jangan 1 detik", "jangan 2 detik", "jangan 3 detik",
        "jangan diam 1 detik", "jangan diam 2 detik", "jangan berhenti 1 detik",
        "gak usah 1 detik", "gak usah diam 2 detik", "tidak usah 1 detik",
        "bukan 1 detik", "jangan tunggu 2 detik",
        "don't wait 2 seconds", "do not stop 1 second",
    ]
    attempts = 0
    unit_action_pool = ["BACKWARD", "FORWARD", "LEFT", "RIGHT"]
    while category_counts["orphan_unit_guard"] < n_orphan_unit_guard and attempts < n_orphan_unit_guard * 10:
        attempts += 1
        raw, model, tags = [], [], []
        roll = rng.random()
        if roll < 0.25:
            # Pattern A: start-of-sentence optional filler + orphan unit (O) before 1-3 actions
            if rng.random() < 0.50:
                append_segment(raw, model, tags, rng.choice(orphan_fillers_o), "O")
            append_segment(raw, model, tags, rng.choice(orphan_unit_phrases_o), "O")
            n_after = rng.randint(1, 3)
            for idx in range(n_after):
                if idx == 0 and rng.random() < 0.70:
                    intent = rng.choice(["BACKWARD", "FORWARD"])
                else:
                    intent = rng.choice(nav_chain_intents)
                append_segment(raw, model, tags, rng.choice(compact_banks[intent] or banks[intent]), intent)
        elif roll < 0.70:
            # Pattern B: 1-3 actions -> filler (O) + orphan unit (O) -> 1-3 actions
            n_before = rng.randint(1, 3)
            for _ in range(n_before):
                intent = rng.choice(nav_chain_intents)
                append_segment(raw, model, tags, rng.choice(compact_banks[intent] or banks[intent]), intent)
            append_segment(raw, model, tags, rng.choice(orphan_fillers_o), "O")
            append_segment(raw, model, tags, rng.choice(orphan_unit_phrases_o), "O")
            n_after = rng.randint(1, 3)
            for idx in range(n_after):
                if idx == 0 and rng.random() < 0.50:
                    intent = rng.choice(unit_action_pool)
                    # Bias toward distance/time phrases like "mundur 1 meter", "maju 1 meter"
                    unit_choices = [p for p in (compact_banks[intent] or banks[intent]) if any(u in p for u in ("meter", "cm", "detik", "derajat"))]
                    phrase = rng.choice(unit_choices or compact_banks[intent] or banks[intent])
                else:
                    intent = rng.choice(nav_chain_intents)
                    phrase = rng.choice(compact_banks[intent] or banks[intent])
                append_segment(raw, model, tags, phrase, intent)
        else:
            # Pattern C: 1-3 actions -> negated duration phrase (O) -> 1-3 actions
            n_before = rng.randint(1, 3)
            for _ in range(n_before):
                intent = rng.choice(nav_chain_intents)
                append_segment(raw, model, tags, rng.choice(compact_banks[intent] or banks[intent]), intent)
            append_segment(raw, model, tags, rng.choice(negated_duration_phrases_o), "O")
            n_after = rng.randint(1, 3)
            for idx in range(n_after):
                if idx == 0 and rng.random() < 0.60:
                    intent = rng.choice(unit_action_pool)
                    unit_choices = [p for p in (compact_banks[intent] or banks[intent]) if any(u in p for u in ("meter", "cm", "detik", "derajat"))]
                    phrase = rng.choice(unit_choices or compact_banks[intent] or banks[intent])
                else:
                    intent = rng.choice(nav_chain_intents)
                    phrase = rng.choice(compact_banks[intent] or banks[intent])
                append_segment(raw, model, tags, phrase, intent)
        try_add(raw, model, tags, "orphan_unit_guard", allow_dup=True)

    # 4. Negations & Corrective commands
    neg_intents = list(NEGATION_BASE.keys())
    attempts = 0
    while category_counts["negation"] < n_negation and attempts < n_negation * 6:
        attempts += 1
        raw, model, tags = [], [], []
        is_english = rng.random() < 0.42
        neg_intent = rng.choice(neg_intents)
        neg_phrase = rng.choice(NEGATION_BASE[neg_intent])
        neg_prefix = rng.choice(PURE_NEGATION_PREFIXES_EN if is_english else PURE_NEGATION_PREFIXES_ID)

        append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
        if rng.random() < 0.50:
            append_segment(raw, model, tags, f"{neg_prefix} {neg_phrase}", "O")
            append_segment(raw, model, tags, rng.choice(SUFFIXES_O), "O")
        else:
            alt_intent = rng.choice([i for i in INTENTS if i != neg_intent])
            mid = rng.choice(CORRECT_MID_EN if is_english else CORRECT_MID_ID)
            if is_english:
                alt_phrase = rng.choice(banks[alt_intent])
                if mid == "but":
                    append_segment(raw, model, tags, f"{neg_prefix} {neg_phrase} but", "O")
                    append_segment(raw, model, tags, alt_phrase, alt_intent)
                else:
                    append_segment(raw, model, tags, f"{neg_prefix} {neg_phrase}", "O")
                    append_segment(raw, model, tags, alt_phrase, alt_intent)
                    if mid == "instead":
                        append_segment(raw, model, tags, "instead", "O")
            else:
                if rng.random() < 0.30:
                    append_segment(raw, model, tags, f"bukan {neg_phrase}", "O")
                    append_segment(raw, model, tags, mid or "tapi", "O")
                else:
                    append_segment(raw, model, tags, f"{neg_prefix} {neg_phrase}", "O")
                    if mid:
                        append_segment(raw, model, tags, mid, "O")
                append_segment(raw, model, tags, rng.choice(banks[alt_intent]), alt_intent)
            append_segment(raw, model, tags, rng.choice(SUFFIXES_O), "O")

        raw, model, tags = maybe_augment_typo(raw, model, tags, rng, prob=0.14)
        try_add(raw, model, tags, "negation", allow_dup=True)

    # 5a. Ensure bare ambiguous & key hard negatives appear multiple times cleanly
    for phrase in HARD_NEGATIVES:
        r, m, t = make_span(phrase, "O")
        try_add(r, m, t, "hard_neg", allow_dup=True)

    # 5b. Mix of hard negatives, dynamic anti-hallucination templates, open-vocab O, and pure OOV gibberish
    unsupported_mode_prefixes_o = (
        "mode", "aktifkan mode", "pindah ke mode", "ganti mode", "masuk mode", "set mode", "enable", "switch to",
    )
    unsupported_mode_nouns_o = (
        "kayang", "salto", "terbang", "joget", "menari", "nyanyi", "tidur", "makan",
        "drift", "turbo", "sport", "eco", "balap", "race", "tempur", "perang",
        "roket", "pesawat", "kapal", "selam", "hantu", "disco", "pesta", "camping",
        "offroad", "racing", "flight", "party", "sleep", "stealth", "battle",
    )
    unsupported_hw_verbs_o = (
        "nyalakan", "nyalain", "hidupkan", "hidupin", "aktifkan",
        "matikan", "matiin", "nonaktifkan", "buka", "tutup",
        "turn on", "turn off", "enable", "disable", "open", "close",
    )
    unsupported_hw_nouns_o = (
        "klakson", "wiper", "radio", "musik", "lagu", "speaker", "sirine", "buzzer",
        "kamera", "gps", "bluetooth", "hotspot", "wifi", "alarm", "ac", "ac kamar",
        "tv", "kipas", "kipas angin", "kompor", "kulkas", "mesin cuci", "setrika",
        "microwave", "printer", "proyektor", "laptop", "komputer", "hp", "bagasi",
        "kap mesin", "pintu", "pintu mobil", "jendela", "kaca", "sunroof", "jok",
        "horn", "music", "camera", "air conditioner", "fan", "television", "trunk", "hood", "door", "window",
    )
    unsupported_actions_o = (
        "kayang", "salto", "terbang", "lompat", "loncat", "koprol", "guling",
        "push up", "sit up", "pull up", "handstand", "berenang", "menari", "joget",
        "nyanyi", "drift", "ngepot", "wheelie", "standing", "tembak", "klakson",
        "bunyikan klakson", "backflip", "fly", "jump", "dance", "sing", "swim", "shoot", "honk",
    )
    dim_confuser_words_o = (
        "dimana", "di mana", "dimsum", "dimas", "dimakan", "diminum",
        "diminta", "dimulai", "dimensi", "dimiliki", "dimarahin", "dimasukin", "dimasak",
    )
    pergi_subjects_o = ("dimas", "dia", "aku", "kamu", "mereka", "ibu", "ayah", "teman")

    attempts = 0
    while category_counts["hard_neg"] < n_hard_neg and attempts < n_hard_neg * 5:
        attempts += 1
        raw, model, tags = [], [], []
        roll = rng.random()
        if roll < 0.30:
            base = rng.choice(HARD_NEGATIVES)
            if rng.random() < 0.30:
                base = f"{base} {rng.choice(CONNECTORS_O)} {rng.choice(HARD_NEGATIVES)}"
            append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
            append_segment(raw, model, tags, base, "O")
            append_segment(raw, model, tags, rng.choice(SHORT_PARTICLES_O if rng.random() < 0.40 else SUFFIXES_O), "O")
        elif roll < 0.55:
            # Dynamic Anti-Hallucination Templates (MUST remain O!)
            sub_roll = rng.random()
            if sub_roll < 0.28:
                append_segment(raw, model, tags, f"{rng.choice(unsupported_mode_prefixes_o)} {rng.choice(unsupported_mode_nouns_o)}", "O")
            elif sub_roll < 0.62:
                phrase = f"{rng.choice(unsupported_hw_verbs_o)} {rng.choice(unsupported_hw_nouns_o)}"
                if rng.random() < 0.35:
                    append_segment(raw, model, tags, rng.choice(("tolong", "coba", "please")), "O")
                append_segment(raw, model, tags, phrase, "O")
            elif sub_roll < 0.84:
                append_segment(raw, model, tags, rng.choice(PREFIXES_O), "O")
                append_segment(raw, model, tags, rng.choice(unsupported_actions_o), "O")
                append_segment(raw, model, tags, rng.choice(SHORT_PARTICLES_O if rng.random() < 0.50 else SUFFIXES_O), "O")
            else:
                if rng.random() < 0.50:
                    phrase = f"{rng.choice(dim_confuser_words_o)} {rng.choice(OPEN_VOCAB_O_WORDS)}"
                else:
                    phrase = f"{rng.choice(pergi_subjects_o)} pergi {rng.choice(('', rng.choice(OPEN_VOCAB_O_WORDS)))}".strip()
                append_segment(raw, model, tags, phrase, "O")
        elif roll < 0.80:
            # Open-vocabulary non-command everyday sentence (1-7 tokens)
            length = rng.randint(1, 7)
            words = [rng.choice(OPEN_VOCAB_O_WORDS) for _ in range(length)]
            append_segment(raw, model, tags, " ".join(words), "O")
        else:
            # Pure unseen gibberish / pseudo-words (anti-hallucination guard!)
            length = rng.randint(1, 4)
            words = [_random_pseudo_word(rng) for _ in range(length)]
            if rng.random() < 0.35:
                append_segment(raw, model, tags, rng.choice(("tolong", "coba", "mode", "please")), "O")
                append_segment(raw, model, tags, " ".join(words), "O")
                if rng.random() < 0.50:
                    append_segment(raw, model, tags, rng.choice(SHORT_PARTICLES_O), "O")
            else:
                append_segment(raw, model, tags, " ".join(words), "O")

        raw, model, tags = maybe_augment_typo(raw, model, tags, rng, prob=0.12)
        try_add(raw, model, tags, "hard_neg", allow_dup=True)

    rng.shuffle(rows)

    with open(output_path, mode="w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[OK] Saved {len(rows)} BIO sequences to '{output_path}'")
    print(f"Categories: {dict(category_counts)}")
    print("Intent span counts:")
    for intent in INTENTS:
        print(f"  - {intent:<12}: {span_counts[intent]}")
    print(f"Total BIO tags: {len(BIO_LABELS)}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    generate_dataset(os.path.join(script_dir, "dataset_bio.jsonl"))
