"""Shared bilingual NLP utilities with bit-exact parity with Android Kotlin."""

from __future__ import annotations

import re

MAX_SEQ_LEN = 48
MAX_SUBWORDS = 8
CHAR_BUCKETS = 2048

PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"
NUM_TOKEN = "<NUM>"

PAD_ID = 0
OOV_ID = 1
NUM_ID = 2

INTENTS: list[str] = [
    "AUTODIM_OFF",
    "AUTODIM_ON",
    "BACKWARD",
    "FORWARD",
    "LEFT",
    "LIGHT_OFF",
    "LIGHT_ON",
    "MODE_AVOID",
    "MODE_FOLLOW",
    "MODE_MANUAL",
    "MODE_PATROL",
    "MODE_SPIN",
    "RIGHT",
    "SPEED_SET",
    "STOP",
]

BIO_LABELS: list[str] = ["O"] + [
    f"{prefix}-{intent}" for intent in INTENTS for prefix in ("B", "I")
]

MS_PER_METER = 2250.0
MS_PER_CM = 25.0
DEFAULT_TURN_MS = 700
MS_PER_DEGREE = DEFAULT_TURN_MS / 90.0

SINGLE_NUM_WORDS: frozenset[str] = frozenset({
    # Indonesian
    "nol", "setengah", "seperempat",
    "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "sepuluh", "sebelas", "belas", "puluh", "seratus", "ratus",
    # English
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "half", "quarter",
})

_ID_UNITS = {
    "nol": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4,
    "lima": 5, "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9,
    "sepuluh": 10, "sebelas": 11,
}
_EN_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_CONTRACTION_MAP = [
    (re.compile(r"\bdon't\b"), "dont"),
    (re.compile(r"\bcan't\b"), "cant"),
    (re.compile(r"\bwon't\b"), "wont"),
    (re.compile(r"\bdoesn't\b"), "doesnt"),
    (re.compile(r"\bdidn't\b"), "didnt"),
    (re.compile(r"\bisn't\b"), "isnt"),
    (re.compile(r"\baren't\b"), "arent"),
    (re.compile(r"\bshouldn't\b"), "shouldnt"),
    (re.compile(r"\bwouldn't\b"), "wouldnt"),
]

_ATTACHED_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)"
    r"(centimeters|centimeter|sentimeter|degrees|degree|minutes|minute|seconds|second|"
    r"meters|meter|metres|metre|derajat|drajat|persen|percent|detik|sekon|menit|"
    r"senti|centi|mins|secs|min|sec|deg|dtk|pct|cm|m|s)\b"
)
_DECIMAL_COMMA_RE = re.compile(r"(\d),(\d)")
_NUMBER_LITERAL_RE = re.compile(r"^\d+(?:\.\d+)?$")
_DOT_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_NON_DECIMAL_DOT_RE = re.compile(r"(?<!\d)\.(?!\d)")
_NON_ASCII_WORD_RE = re.compile(r"[^a-z0-9.\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_U_TURN_HYPHEN_RE = re.compile(r"\bu-turn\b")

ORPHAN_PAUSE_CONFIDENCE = 0.75
WINDOW_OVERLAP = 24

UNIT_AND_FILLER_TOKENS: frozenset[str] = frozenset({
    # Distance
    "meter", "meters", "metre", "metres", "m",
    "cm", "centimeter", "centimeters", "sentimeter", "senti", "centi",
    # Time
    "detik", "sekon", "dtk", "menit",
    "second", "seconds", "sec", "secs", "s",
    "minute", "minutes", "min", "mins",
    # Angle
    "derajat", "drajat", "degree", "degrees", "deg",
    # Percent
    "persen", "percent", "pct",
    # Fillers / prepositions
    "selama", "sejauh", "for", "to", "ke", "di", "yang", "and", "a", "of",
})

ORPHAN_TIME_UNITS: frozenset[str] = frozenset({
    "detik", "sekon", "dtk", "menit",
    "second", "seconds", "sec", "secs",
    "minute", "minutes", "min", "mins",
})

NEGATION_GUARD_TOKENS: frozenset[str] = frozenset({
    "jangan", "tidak", "bukan", "gak", "ga", "nggak", "enggak", "gausah", "batal",
    "dont", "not", "never", "no",
})

DIAM_SLIP_BIGRAMS: frozenset[tuple[str, str]] = frozenset({
    ("di", "yang"),
    ("di", "am"),
})

DIAM_SLIP_UNIGRAMS: frozenset[str] = frozenset({
    "diyam",
})


def is_numeric_token(tok: str) -> bool:
    """Return True if token is a numeric literal or single number word."""
    return bool(_NUMBER_LITERAL_RE.match(tok)) or tok in SINGLE_NUM_WORDS


def is_parameter_only_token(tok: str) -> bool:
    """Return True if token is purely numeric, unit, or filler (never an action verb)."""
    return is_numeric_token(tok) or tok in UNIT_AND_FILLER_TOKENS

_CM_RE = re.compile(r"\b(?:cm|centimeters?|sentimeter|senti|centi)\b")
_METER_RE = re.compile(r"\b(?:meters?|metres?|m)\b")
_MINUTE_RE = re.compile(r"\b(?:menit|minutes?|mins?)\b")
_SECOND_RE = re.compile(r"\b(?:detik|sekon|dtk|seconds?|secs?|s)\b")
_DEGREE_RE = re.compile(r"\b(?:derajat|drajat|degrees?|deg)\b")
_PERCENT_RE = re.compile(r"\b(?:persen|percent|pct)\b")

_UTURN_RE = re.compile(
    r"\b(?:putar\s+balik|puter\s+balik|muter\s+balik|balik\s+arah|balik\s+kanan|balik\s+kiri|"
    r"u\s+turn|uturn|turn\s+around|flip\s+around)\b"
)
_NUDGE_PHRASES = ("a bit", "a little", "slightly", "dikit", "sedikit", "sebentar", "bentar")

_SLOW_KEYWORDS = (
    "pelan", "rendah", "kurangi", "kurangin", "turunin", "turunkan",
    "perlambat", "lebih pelan", "lambat", "santai", "slow", "slower", "low", "reduce",
)
_MEDIUM_KEYWORDS = ("sedang", "normal", "standar", "medium", "default", "half")


def normalize_raw_text(text: str) -> str:
    """Normalize punctuation, symbols, attached units, and English negation contractions."""
    s = text.lower().strip()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = _DECIMAL_COMMA_RE.sub(r"\1.\2", s)
    s = s.replace("\u00b0", " derajat ").replace("%", " persen ")
    s = _U_TURN_HYPHEN_RE.sub("u turn", s)
    for regex, replacement in _CONTRACTION_MAP:
        s = regex.sub(replacement, s)
    s = _ATTACHED_UNIT_RE.sub(r"\1 \2", s)
    s = _NON_DECIMAL_DOT_RE.sub(" ", s)
    s = _NON_ASCII_WORD_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def tokenize_sequence(text: str) -> list[tuple[str, str]]:
    """Return list of (raw_token, model_token) pairs with exact Kotlin parity."""
    normalized = normalize_raw_text(text)
    if not normalized:
        return []
    pairs: list[tuple[str, str]] = []
    for raw in normalized.split(" "):
        if not raw:
            continue
        if is_numeric_token(raw):
            pairs.append((raw, NUM_TOKEN))
        else:
            pairs.append((raw, raw))
    return pairs


def fnv1a_bucket(ngram: str, char_buckets: int = CHAR_BUCKETS) -> int:
    """FNV-1a 32-bit hash mapped into [1, char_buckets - 1] (0 reserved for PAD)."""
    h = 0x811C9DC5
    for byte in ngram.encode("utf-8"):
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return 1 + (h % (char_buckets - 1))


def extract_subword_ids(
    model_token: str,
    max_subwords: int = MAX_SUBWORDS,
    char_buckets: int = CHAR_BUCKETS,
) -> list[int]:
    """Extract up to max_subwords hashed char 3/4-grams wrapped with <token>."""
    if not model_token or model_token in (PAD_TOKEN, NUM_TOKEN):
        return [0] * max_subwords

    wrapped = f"<{model_token}>"
    ngrams: list[str] = []
    seen: set[str] = set()

    if len(wrapped) < 3:
        ngrams.append(wrapped)
    else:
        for n in (3, 4):
            for i in range(len(wrapped) - n + 1):
                ng = wrapped[i : i + n]
                if ng not in seen:
                    seen.add(ng)
                    ngrams.append(ng)
                    if len(ngrams) >= max_subwords:
                        break
            if len(ngrams) >= max_subwords:
                break

    ids = [fnv1a_bucket(ng, char_buckets) for ng in ngrams]
    if len(ids) < max_subwords:
        ids.extend([0] * (max_subwords - len(ids)))
    return ids[:max_subwords]


def encode_tokens(
    model_tokens: list[str],
    vocab: dict[str, int],
    max_seq_len: int = MAX_SEQ_LEN,
    max_subwords: int = MAX_SUBWORDS,
    char_buckets: int = CHAR_BUCKETS,
) -> tuple[list[int], list[list[int]]]:
    """Encode normalized model tokens into fixed-length (word_ids, subword_ids)."""
    oov_id = vocab.get(OOV_TOKEN, OOV_ID)
    word_ids = [PAD_ID] * max_seq_len
    subword_ids = [[0] * max_subwords for _ in range(max_seq_len)]

    limit = min(len(model_tokens), max_seq_len)
    for i in range(limit):
        tok = model_tokens[i]
        word_ids[i] = vocab.get(tok, oov_id)
        subword_ids[i] = extract_subword_ids(tok, max_subwords, char_buckets)
    return word_ids, subword_ids


def decode_bio_spans(
    raw_tokens: list[str],
    probs,
    bio_labels: list[str],
    token_threshold: float = 0.50,
    span_threshold: float = 0.60,
    recover_orphan_pause: bool = True,
) -> list[tuple[str, str, float]]:
    """Decode BIO softmax matrix into [(span_text, intent, mean_confidence)]."""
    steps = min(len(raw_tokens), len(probs))
    emitted: list[tuple[int, int, str, str, float]] = []
    consumed = [False] * steps

    cur_intent: str | None = None
    cur_start: int | None = None
    cur_end = 0
    cur_tokens: list[str] = []
    cur_probs: list[float] = []

    def flush() -> None:
        nonlocal cur_intent, cur_start, cur_end, cur_tokens, cur_probs
        if cur_intent is not None and cur_start is not None and cur_tokens:
            mean_conf = sum(cur_probs) / len(cur_probs)
            if mean_conf >= span_threshold and any(
                not is_parameter_only_token(tok) and tok not in NEGATION_GUARD_TOKENS
                for tok in cur_tokens
            ):
                emitted.append((cur_start, cur_end, " ".join(cur_tokens), cur_intent, mean_conf))
                for k in range(cur_start, cur_end):
                    consumed[k] = True
        cur_intent = None
        cur_start = None
        cur_end = 0
        cur_tokens = []
        cur_probs = []

    for t in range(steps):
        row = probs[t]
        best_idx = 0
        best_prob = float(row[0])
        for idx in range(1, len(row)):
            p = float(row[idx])
            if p > best_prob:
                best_prob = p
                best_idx = idx

        label = bio_labels[best_idx] if best_idx < len(bio_labels) else "O"
        if best_prob < token_threshold or label == "O":
            flush()
            continue

        if "-" not in label:
            flush()
            continue
        prefix, intent = label.split("-", 1)
        if prefix == "B":
            flush()
            cur_intent = intent
            cur_start = t
            cur_end = t + 1
            cur_tokens = [raw_tokens[t]]
            cur_probs = [best_prob]
        elif prefix == "I":
            if cur_intent == intent:
                cur_end = t + 1
                cur_tokens.append(raw_tokens[t])
                cur_probs.append(best_prob)
            else:
                # Never promote a stray I- tag on a pure unit/number/filler token into a new span
                if is_parameter_only_token(raw_tokens[t]):
                    flush()
                    continue
                flush()
                cur_intent = intent
                cur_start = t
                cur_end = t + 1
                cur_tokens = [raw_tokens[t]]
                cur_probs = [best_prob]
        else:
            flush()

    flush()

    if recover_orphan_pause and emitted:
        base_spans = list(emitted)
        i = 0
        while i < steps:
            if consumed[i] or not is_numeric_token(raw_tokens[i]):
                i += 1
                continue

            num_end = i
            while (
                num_end < steps
                and not consumed[num_end]
                and is_numeric_token(raw_tokens[num_end])
                and (num_end - i) < 3
            ):
                num_end += 1

            if num_end < steps and not consumed[num_end] and raw_tokens[num_end] in ORPHAN_TIME_UNITS:
                negated = False
                look = i - 1
                checked = 0
                while look >= 0 and checked < 3 and not consumed[look]:
                    if raw_tokens[look] in NEGATION_GUARD_TOKENS:
                        negated = True
                        break
                    look -= 1
                    checked += 1

                if not negated:
                    has_span_before = any(end <= i for _, end, _, _, _ in base_spans)
                    has_span_after = any(start > num_end for start, _, _, _, _ in base_spans)
                    preceded_by_diam_slip = (
                        i >= 2
                        and not consumed[i - 2]
                        and not consumed[i - 1]
                        and (raw_tokens[i - 2], raw_tokens[i - 1]) in DIAM_SLIP_BIGRAMS
                    ) or (
                        i >= 1
                        and not consumed[i - 1]
                        and raw_tokens[i - 1] in DIAM_SLIP_UNIGRAMS
                    )
                    if (has_span_before and has_span_after) or preceded_by_diam_slip:
                        span_text = " ".join(raw_tokens[i : num_end + 1])
                        emitted.append((i, num_end + 1, span_text, "STOP", ORPHAN_PAUSE_CONFIDENCE))
                        for k in range(i, num_end + 1):
                            consumed[k] = True

                i = num_end + 1
                continue

            i += 1

        emitted.sort(key=lambda item: item[0])

    return [(text, intent, conf) for _, _, text, intent, conf in emitted]


def stitch_windowed_probs(
    total_tokens: int,
    run_window,
    max_seq_len: int = MAX_SEQ_LEN,
    overlap: int = WINDOW_OVERLAP,
) -> list:
    """Stitch overlapping sliding-window token probability rows into one full-length sequence."""
    if total_tokens <= 0:
        return []
    if total_tokens <= max_seq_len:
        return list(run_window(0, total_tokens)[:total_tokens])

    eff_overlap = (min(overlap, max_seq_len // 2) // 2) * 2
    half = eff_overlap // 2
    stride = max(1, max_seq_len - eff_overlap)

    stitched: list = [None] * total_tokens
    win_start = 0
    while win_start < total_tokens:
        win_end = min(win_start + max_seq_len, total_tokens)
        win_probs = run_window(win_start, win_end)
        keep_start = 0 if win_start == 0 else win_start + half
        keep_end = total_tokens if win_end == total_tokens else win_end - half
        for g in range(keep_start, keep_end):
            stitched[g] = win_probs[g - win_start]
        if win_end == total_tokens:
            break
        win_start += stride

    return stitched


def _parse_word_number_at(tokens: list[str], start: int) -> float | None:
    """Parse composable Indonesian or English number words starting at index."""
    n = len(tokens)
    if start >= n:
        return None
    w = tokens[start]

    if w == "setengah":
        return 0.5
    if w == "seperempat":
        return 0.25
    if w == "half":
        return 0.5
    if w == "quarter":
        return 0.25

    # "one and a half", "two and a half"
    if w in _EN_UNITS and start + 3 < n and tokens[start + 1 : start + 4] == ["and", "a", "half"]:
        return float(_EN_UNITS[w]) + 0.5
    if w in _ID_UNITS and start + 1 < n and tokens[start + 1] == "setengah":
        return float(_ID_UNITS[w]) + 0.5

    # Indonesian composable numbers (e.g., "dua ratus dua puluh lima", "seratus delapan puluh")
    if w in _ID_UNITS or w == "seratus":
        total = 0.0
        idx = start
        if tokens[idx] == "seratus":
            total += 100.0
            idx += 1
        elif idx + 1 < n and tokens[idx] in _ID_UNITS and tokens[idx + 1] == "ratus":
            total += _ID_UNITS[tokens[idx]] * 100.0
            idx += 2

        if idx < n and tokens[idx] in _ID_UNITS:
            if idx + 1 < n and tokens[idx + 1] == "puluh":
                total += _ID_UNITS[tokens[idx]] * 10.0
                idx += 2
                if idx < n and tokens[idx] in _ID_UNITS:
                    total += _ID_UNITS[tokens[idx]]
                    idx += 1
            elif idx + 1 < n and tokens[idx + 1] == "belas":
                total += _ID_UNITS[tokens[idx]] + 10.0
                idx += 2
            else:
                total += _ID_UNITS[tokens[idx]]
                idx += 1

        if idx < n and tokens[idx] == "setengah":
            total += 0.5
            idx += 1
        if idx > start:
            return total

    # English composable numbers (e.g., "one hundred eighty", "forty five", "two hundred")
    if w in _EN_UNITS or w in _EN_TENS:
        total = 0.0
        idx = start
        if idx + 1 < n and tokens[idx] in _EN_UNITS and tokens[idx + 1] == "hundred":
            total += _EN_UNITS[tokens[idx]] * 100.0
            idx += 2
            if idx < n and tokens[idx] == "and":
                idx += 1

        if idx < n and tokens[idx] in _EN_TENS:
            total += _EN_TENS[tokens[idx]]
            idx += 1
            if idx < n and tokens[idx] in _EN_UNITS and _EN_UNITS[tokens[idx]] < 10:
                total += _EN_UNITS[tokens[idx]]
                idx += 1
        elif idx < n and tokens[idx] in _EN_UNITS:
            total += _EN_UNITS[tokens[idx]]
            idx += 1

        if idx + 2 < n and tokens[idx : idx + 3] == ["and", "a", "half"]:
            total += 0.5
            idx += 3
        if idx > start:
            return total

    return None


def extract_numeric_value(clause: str) -> float | None:
    """Extract first numeric literal or Indonesian/English compound number word."""
    text = normalize_raw_text(clause)
    if not text:
        return None

    digit_match = _DOT_NUMBER_RE.search(text)
    if digit_match:
        return float(digit_match.group(0))

    tokens = text.split(" ")
    for i in range(len(tokens)):
        val = _parse_word_number_at(tokens, i)
        if val is not None:
            return val
    return None


def extract_parameters(intent: str, clause: str) -> dict:
    """Convert (intent, span_text) to Wemos action dict matching Kotlin extractor."""
    text = normalize_raw_text(clause)
    val = extract_numeric_value(text)
    has_nudge = any(p in text for p in _NUDGE_PHRASES)

    if intent in ("FORWARD", "BACKWARD"):
        cmd = "forward" if intent == "FORWARD" else "backward"
        if val is None:
            if has_nudge:
                return {"cmd": cmd, "dur": int(round(25 * MS_PER_CM))}
            return {"cmd": cmd}
        if _CM_RE.search(text):
            dur = int(round(val * MS_PER_CM))
        elif _METER_RE.search(text):
            dur = int(round(val * MS_PER_METER))
        elif _MINUTE_RE.search(text):
            dur = int(round(val * 60_000.0))
        else:
            dur = int(round(val * 1_000.0))
        return {"cmd": cmd, "dur": max(100, min(30_000, dur))}

    if intent in ("LEFT", "RIGHT"):
        cmd = "left" if intent == "LEFT" else "right"
        if val is None:
            if _UTURN_RE.search(text):
                return {"cmd": cmd, "dur": DEFAULT_TURN_MS * 2}
            if has_nudge:
                return {"cmd": cmd, "dur": max(150, int(round(DEFAULT_TURN_MS * 0.45)))}
            return {"cmd": cmd, "dur": DEFAULT_TURN_MS}
        if _SECOND_RE.search(text):
            dur = int(round(val * 1_000.0))
        elif _MINUTE_RE.search(text):
            dur = int(round(val * 60_000.0))
        else:
            dur = int(round(val * MS_PER_DEGREE))
        return {"cmd": cmd, "dur": max(100, min(30_000, dur))}

    if intent == "STOP":
        if val is None:
            if has_nudge:
                return {"cmd": "stop", "dur": 1500}
            return {"cmd": "stop"}
        if _MINUTE_RE.search(text):
            dur = int(round(val * 60_000.0))
        else:
            dur = int(round(val * 1_000.0))
        return {"cmd": "stop", "dur": max(100, min(30_000, dur))}

    if intent == "LIGHT_ON":
        return {"cmd": "light", "state": 1}
    if intent == "LIGHT_OFF":
        return {"cmd": "light", "state": 0}
    if intent == "AUTODIM_ON":
        return {"cmd": "autodim", "state": 1}
    if intent == "AUTODIM_OFF":
        return {"cmd": "autodim", "state": 0}
    if intent == "MODE_MANUAL":
        return {"cmd": "mode", "val": 0}
    if intent == "MODE_AVOID":
        return {"cmd": "mode", "val": 1}
    if intent == "MODE_FOLLOW":
        return {"cmd": "mode", "val": 2}
    if intent == "MODE_SPIN":
        return {"cmd": "mode", "val": 3}
    if intent == "MODE_PATROL":
        return {"cmd": "mode", "val": 4}

    if intent == "SPEED_SET":
        if val is not None:
            if _PERCENT_RE.search(text):
                pct = max(0.0, min(100.0, val))
                pwm = int(round(100 + (pct / 100.0) * 155))
            else:
                pwm = int(round(max(100.0, min(255.0, val))))
            return {"cmd": "speed", "val": pwm}
        if any(k in text for k in _SLOW_KEYWORDS):
            return {"cmd": "speed", "val": 120}
        if any(k in text for k in _MEDIUM_KEYWORDS):
            return {"cmd": "speed", "val": 180}
        return {"cmd": "speed", "val": 255}

    return {"cmd": "unknown"}
