"""Vietnamese Telex/VNI Finite-State Machine & 2D Staggered QWERTY Geometry.

Models how Vietnamese syllables are typed as raw keystroke streams prior to IME
composition, and how physical key slips or broken IME state machines produce
realistic Vietnamese surface typos (e.g., 'học' -> 'hcọ', 'được' -> 'dduowch').
"""

from __future__ import annotations

import math
import random
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Tone indices: 0=ngang, 1=huyền, 2=sắc, 3=hỏi, 4=ngã, 5=nặng
TONE_TELEX: Dict[int, str] = {0: "", 1: "f", 2: "s", 3: "r", 4: "x", 5: "j"}
TELEX_TO_TONE: Dict[str, int] = {"f": 1, "s": 2, "r": 3, "x": 4, "j": 5}

TONE_VNI: Dict[int, str] = {0: "", 1: "2", 2: "1", 3: "3", 4: "4", 5: "5"}
VNI_TO_TONE: Dict[str, int] = {"2": 1, "1": 2, "3": 3, "4": 4, "5": 5}

VOWEL_TONE_TABLE: Dict[str, Tuple[str, str, str, str, str, str]] = {
    "a": ("a", "à", "á", "ả", "ã", "ạ"),
    "ă": ("ă", "ằ", "ắ", "ẳ", "ẵ", "ặ"),
    "â": ("â", "ầ", "ấ", "ẩ", "ẫ", "ậ"),
    "e": ("e", "è", "é", "ẻ", "ẽ", "ẹ"),
    "ê": ("ê", "ề", "ế", "ể", "ễ", "ệ"),
    "i": ("i", "ì", "í", "ỉ", "ĩ", "ị"),
    "o": ("o", "ò", "ó", "ỏ", "õ", "ọ"),
    "ô": ("ô", "ồ", "ố", "ổ", "ỗ", "ộ"),
    "ơ": ("ơ", "ờ", "ớ", "ở", "ỡ", "ợ"),
    "u": ("u", "ù", "ú", "ủ", "ũ", "ụ"),
    "ư": ("ư", "ừ", "ứ", "ử", "ữ", "ự"),
    "y": ("y", "ỳ", "ý", "ỷ", "ỹ", "ỵ"),
}

CHAR_TO_BASE_TONE: Dict[str, Tuple[str, int]] = {}
for _base, _forms in VOWEL_TONE_TABLE.items():
    for _tone_idx, _ch in enumerate(_forms):
        CHAR_TO_BASE_TONE[_ch] = (_base, _tone_idx)
        CHAR_TO_BASE_TONE[_ch.upper()] = (_base.upper(), _tone_idx)

MODIFIED_VOWELS = {"ă", "â", "ê", "ô", "ơ", "ư"}
BASE_MOD_TELEX: Dict[str, Tuple[str, str]] = {
    "ă": ("a", "w"),
    "â": ("a", "a"),
    "ê": ("e", "e"),
    "ô": ("o", "o"),
    "ơ": ("o", "w"),
    "ư": ("u", "w"),
}
BASE_MOD_VNI: Dict[str, Tuple[str, str]] = {
    "ă": ("a", "8"),
    "â": ("a", "6"),
    "ê": ("e", "6"),
    "ô": ("o", "6"),
    "ơ": ("o", "7"),
    "ư": ("u", "7"),
}
ALL_VN_VOWELS = set(CHAR_TO_BASE_TONE.keys())
ALL_VN_DIACRITIC_CHARS = (
    {ch for base, forms in VOWEL_TONE_TABLE.items() for ti, ch in enumerate(forms) if base in MODIFIED_VOWELS or ti != 0}
    | {"đ", "Đ"}
    | {
        ch.upper()
        for base, forms in VOWEL_TONE_TABLE.items()
        for ti, ch in enumerate(forms)
        if base in MODIFIED_VOWELS or ti != 0
    }
)


# ---------------------------------------------------------------------------
# 2D Staggered Physical ANSI QWERTY Keyboard Coordinates
# ---------------------------------------------------------------------------
_QWERTY_ROWS: List[Tuple[float, str]] = [
    (0.00, "1234567890"),
    (0.50, "qwertyuiop"),
    (0.75, "asdfghjkl"),
    (1.25, "zxcvbnm"),
]

QWERTY_COORDS: Dict[str, Tuple[float, float]] = {}
for _row_idx, (_stagger, _keys) in enumerate(_QWERTY_ROWS):
    for _col_idx, _k in enumerate(_keys):
        QWERTY_COORDS[_k] = (_col_idx + _stagger, float(_row_idx))


def build_qwerty_neighbors(sigma: float = 0.85, max_dist: float = 1.65) -> Dict[str, List[Tuple[str, float]]]:
    """Precomputes weighted Euclidean neighbors on a staggered QWERTY keyboard."""
    neighbors: Dict[str, List[Tuple[str, float]]] = {}
    for k1, (x1, y1) in QWERTY_COORDS.items():
        cand: List[Tuple[str, float]] = []
        total_w = 0.0
        for k2, (x2, y2) in QWERTY_COORDS.items():
            if k1 == k2:
                continue
            dist = math.hypot(x1 - x2, y1 - y2)
            if dist <= max_dist:
                w = math.exp(-(dist * dist) / (2.0 * sigma * sigma))
                cand.append((k2, w))
                total_w += w
        if total_w > 0:
            cand = [(k, w / total_w) for k, w in sorted(cand, key=lambda t: -t[1])]
        neighbors[k1] = cand
    return neighbors


QWERTY_NEIGHBORS = build_qwerty_neighbors()


def sample_qwerty_slip(ch: str, rng: random.Random) -> str:
    """Samples an adjacent physical key on QWERTY preserving letter case."""
    is_upper = ch.isupper()
    low = ch.lower()
    cand = QWERTY_NEIGHBORS.get(low)
    if not cand:
        return ch
    keys, weights = zip(*cand)
    chosen = rng.choices(keys, weights=weights, k=1)[0]
    return chosen.upper() if is_upper else chosen


# ---------------------------------------------------------------------------
# Vietnamese Syllable Analysis & Tone Stripper
# ---------------------------------------------------------------------------
def strip_vietnamese_diacritics(text: str) -> str:
    """Strips all Vietnamese tone marks and vowel/consonant modifiers to ASCII."""
    text = unicodedata.normalize("NFC", text)
    out: List[str] = []
    for ch in text:
        if ch == "đ":
            out.append("d")
        elif ch == "Đ":
            out.append("D")
        elif ch in CHAR_TO_BASE_TONE:
            base, _ = CHAR_TO_BASE_TONE[ch]
            ascii_map = {"ă": "a", "â": "a", "ê": "e", "ô": "o", "ơ": "o", "ư": "u"}
            low_b = base.lower()
            mapped = ascii_map.get(low_b, low_b)
            out.append(mapped.upper() if base.isupper() else mapped)
        else:
            out.append(ch)
    return "".join(out)


def has_vietnamese_diacritics(word: str) -> bool:
    """Returns True if word contains any Vietnamese diacritic or modified character."""
    word = unicodedata.normalize("NFC", word)
    return any(ch in ALL_VN_DIACRITIC_CHARS for ch in word)


VALID_VN_CODAS = {"", "c", "ch", "m", "n", "ng", "nh", "p", "t"}
VALID_VN_ONSETS = {
    "", "b", "c", "ch", "d", "đ", "g", "gh", "gi", "h", "k", "kh",
    "l", "m", "n", "ng", "ngh", "nh", "p", "ph", "qu", "r", "s", "t",
    "th", "tr", "v", "x",
}


def is_canonical_vietnamese_syllable(word: str) -> bool:
    """Heuristic phonological check for whether an alphabetic token is a standard Vietnamese syllable."""
    w = unicodedata.normalize("NFC", word).lower()
    if not w or not w.isalpha():
        return False
    # If it contains letters never used in standard Vietnamese words (f, j, w, z)
    if any(c in w for c in ("f", "j", "w", "z")):
        return False
    # Decompose onset + vowel cluster + coda
    idx = 0
    n = len(w)
    if w.startswith("ngh"):
        onset, idx = "ngh", 3
    elif w.startswith(("ch", "gh", "kh", "nh", "ph", "qu", "th", "tr")):
        onset, idx = w[:2], 2
    elif w.startswith("gi") and n > 2 and w[2] in ALL_VN_VOWELS:
        onset, idx = "gi", 2
    elif w.startswith("ng"):
        onset, idx = "ng", 2
    elif w[0] not in ALL_VN_VOWELS:
        onset, idx = w[0], 1
    else:
        onset, idx = "", 0

    if onset not in VALID_VN_ONSETS:
        return False

    v_start = idx
    while idx < n and w[idx] in ALL_VN_VOWELS:
        idx += 1
    vowels = w[v_start:idx]
    coda = w[idx:]
    if not vowels or len(vowels) > 3:
        return False
    if coda not in VALID_VN_CODAS:
        return False
    return True


# ---------------------------------------------------------------------------
# Inverse Telex / VNI Keystroke Serializer
# ---------------------------------------------------------------------------
@dataclass
class KeystrokeDecomposition:
    keys: List[str]
    original: str
    is_upper_mask: List[bool]
    mode: str = "telex"  # "telex" or "vni"


def syllable_to_keystrokes(
    syllable: str,
    mode: str = "telex",
    end_tone: bool = True,
    end_modifier: bool = False,
) -> List[str]:
    """Converts a Unicode NFC Vietnamese syllable into a realistic user keystroke stream.

    Args:
        syllable: Clean NFC syllable (e.g., 'học', 'được', 'trường').
        mode: 'telex' or 'vni'.
        end_tone: If True, places the tone key at the end of the syllable (most common habit).
        end_modifier: If True, places vowel modifiers ('w') after the vowel cluster.
    """
    s = unicodedata.normalize("NFC", syllable)
    keys: List[str] = []
    deferred_tones: List[str] = []
    deferred_mods: List[str] = []

    # Pre-scan to detect 'ươ' compound so Telex emits a single 'w' after 'uo'
    lower_bases: List[str] = []
    for ch in s:
        if ch in CHAR_TO_BASE_TONE:
            lower_bases.append(CHAR_TO_BASE_TONE[ch][0].lower())
        else:
            lower_bases.append(ch.lower())
    joined_bases = "".join(lower_bases)
    has_uow_compound = "ươ" in joined_bases and mode == "telex"
    uow_handled = False

    i = 0
    while i < len(s):
        ch = s[i]
        is_up = ch.isupper()
        low = ch.lower()

        if low == "đ":
            base_d = "D" if is_up else "d"
            mod_d = ("d" if mode == "telex" else "9")
            keys.append(base_d)
            keys.append(mod_d.upper() if is_up and mode == "telex" else mod_d)
            i += 1
            continue

        if ch in CHAR_TO_BASE_TONE:
            base_v, tone_idx = CHAR_TO_BASE_TONE[ch]
            low_v = base_v.lower()

            # Special compound 'ươ' in Telex: 'u' + 'o' + 'w'
            if (
                has_uow_compound
                and not uow_handled
                and low_v == "ư"
                and i + 1 < len(s)
                and s[i + 1] in CHAR_TO_BASE_TONE
                and CHAR_TO_BASE_TONE[s[i + 1]][0].lower() == "ơ"
            ):
                next_ch = s[i + 1]
                _, next_tone = CHAR_TO_BASE_TONE[next_ch]
                keys.append("U" if is_up else "u")
                keys.append("O" if next_ch.isupper() else "o")
                if end_modifier:
                    deferred_mods.append("w")
                else:
                    keys.append("w")
                active_tone = tone_idx if tone_idx != 0 else next_tone
                if active_tone != 0:
                    tk = TONE_TELEX[active_tone]
                    if end_tone:
                        deferred_tones.append(tk)
                    else:
                        keys.append(tk)
                uow_handled = True
                i += 2
                continue

            mod_table = BASE_MOD_TELEX if mode == "telex" else BASE_MOD_VNI
            if low_v in mod_table:
                raw_v, mod_k = mod_table[low_v]
                keys.append(raw_v.upper() if is_up else raw_v)
                if end_modifier and mod_k in ("w", "7", "8"):
                    deferred_mods.append(mod_k)
                else:
                    keys.append(mod_k)
            else:
                keys.append(low_v.upper() if is_up else low_v)

            if tone_idx != 0:
                tk = TONE_TELEX[tone_idx] if mode == "telex" else TONE_VNI[tone_idx]
                if end_tone:
                    deferred_tones.append(tk)
                else:
                    keys.append(tk)
        else:
            keys.append(ch)
        i += 1

    keys.extend(deferred_mods)
    keys.extend(deferred_tones)
    return keys


# ---------------------------------------------------------------------------
# Forward Unikey-like Telex / VNI Finite-State Machine Composer
# ---------------------------------------------------------------------------
def _select_tone_position(chars: List[str], coda_start: int) -> int:
    """Selects which vowel index in `chars[:coda_start]` receives the Vietnamese tone mark."""
    # Identify onset boundary (handle 'qu' and 'gi' + vowel)
    low_str = "".join(c.lower() for c in chars)
    v_indices: List[int] = []
    start = 0
    if low_str.startswith("qu") and len(chars) > 2 and chars[2].lower() in ALL_VN_VOWELS:
        start = 2
    elif low_str.startswith("gi") and len(chars) > 2 and chars[2].lower() in ALL_VN_VOWELS:
        start = 2

    for idx in range(start, coda_start):
        if chars[idx] in CHAR_TO_BASE_TONE:
            v_indices.append(idx)

    if not v_indices:
        # Fallback: check any vowel in word
        for idx, c in enumerate(chars):
            if c in CHAR_TO_BASE_TONE:
                v_indices.append(idx)
        if not v_indices:
            return -1

    if len(v_indices) == 1:
        return v_indices[0]

    bases = [CHAR_TO_BASE_TONE[chars[idx]][0].lower() for idx in v_indices]

    # Rule 1: 'ươ' cluster -> tone goes on 'ơ'
    for k in range(len(bases) - 1):
        if bases[k] == "ư" and bases[k + 1] == "ơ":
            return v_indices[k + 1]

    # Rule 2: Modified vowel ('ă', 'â', 'ê', 'ô', 'ơ', 'ư') takes priority
    mod_positions = [v_indices[k] for k, b in enumerate(bases) if b in MODIFIED_VOWELS]
    if len(mod_positions) >= 1:
        return mod_positions[-1]

    # Rule 3: 3 vowels -> middle vowel
    if len(v_indices) == 3:
        return v_indices[1]

    # Rule 4: 2 unmodified vowels
    has_coda = coda_start < len(chars)
    if has_coda:
        return v_indices[1]
    pair = "".join(bases)
    if pair in ("oa", "oe", "uy"):
        return v_indices[0]  # Traditional style ('hòa', 'khỏe', 'thủy')
    return v_indices[0]


def _apply_tone_to_char(ch: str, tone_idx: int) -> str:
    base, _ = CHAR_TO_BASE_TONE[ch]
    is_up = base.isupper()
    composed = VOWEL_TONE_TABLE[base.lower()][tone_idx]
    return composed.upper() if is_up else composed


def _set_base_preserving_tone(ch: str, new_base_low: str) -> str:
    base, tone_idx = CHAR_TO_BASE_TONE[ch]
    is_up = ch.isupper()
    composed = VOWEL_TONE_TABLE[new_base_low][tone_idx]
    return composed.upper() if is_up else composed


def compose_keystrokes_fsm(
    keys: List[str],
    mode: str = "telex",
    unikey_standalone_w: bool = False,
) -> str:
    """Simulates a forward Unikey/EVKey Telex or VNI Finite-State Machine on a keystroke sequence.

    Crucially reproduces real-world Vietnamese IME behaviors:
    - ['h', 'c', 'o', 'j'] -> 'hcọ' (transposed 'c' & 'o' still lets 'j' attach tone to 'o'!)
    - Pressing the same modifier/tone twice cancels composition and emits literal key
      (e.g., ['h', 'o', 'c', 'j', 'j'] -> 'hocj', ['d', 'd', 'd'] -> 'dd')
    - 'uow' -> 'ươ' when appropriate, or 'ow' -> 'ơ', 'uw' -> 'ư', 'aw' -> 'ă'.
    - When `unikey_standalone_w=True`, models Unikey behavior on English/foreign words typed
      while Vietnamese Telex is accidentally left ON (e.g., 'meeting' -> 'mêting', 'wao' -> 'ưao',
      'review' -> 'reviư', 'folder' -> 'foldẻ', 'google' -> 'gôgle', 'task' -> 'ták').
    """
    buf: List[str] = []
    active_tone: int = 0
    tone_cancelled: bool = False

    tone_map = TELEX_TO_TONE if mode == "telex" else VNI_TO_TONE

    for k in keys:
        kl = k.lower()

        # 1. Handle 'dd' / 'd9' -> 'đ' (with triple-'d' cancel back to 'dd')
        if (mode == "telex" and kl == "d") or (mode == "vni" and kl == "9"):
            # Look for 'd' or 'đ' at start of syllable or immediately preceding
            if mode == "telex":
                if buf and buf[-1].lower() == "d":
                    buf[-1] = "Đ" if buf[-1].isupper() else "đ"
                    continue
                if buf and buf[-1].lower() == "đ":
                    # Triple 'd' cancels back to 'dd'
                    buf[-1] = "D" if buf[-1].isupper() else "d"
                    buf.append(k)
                    continue
            else:
                # VNI '9' converts leading 'd' -> 'đ'
                d_idx = next((idx for idx, c in enumerate(buf) if c.lower() == "d"), -1)
                if d_idx != -1:
                    buf[d_idx] = "Đ" if buf[d_idx].isupper() else "đ"
                    continue

        # 2. Handle double-vowel circumflex in Telex ('aa'->'â', 'ee'->'ê', 'oo'->'ô')
        if mode == "telex" and kl in ("a", "e", "o"):
            target_mod = {"a": "â", "e": "ê", "o": "ô"}[kl]
            # Find most recent matching vowel in buffer
            matched_idx = -1
            for idx in range(len(buf) - 1, -1, -1):
                if buf[idx] in CHAR_TO_BASE_TONE:
                    b_low, _ = CHAR_TO_BASE_TONE[buf[idx]]
                    b_low = b_low.lower()
                    if b_low in (kl, target_mod):
                        matched_idx = idx
                        break
            if matched_idx != -1:
                b_low, _ = CHAR_TO_BASE_TONE[buf[matched_idx]]
                b_low = b_low.lower()
                if b_low == kl:
                    buf[matched_idx] = _set_base_preserving_tone(buf[matched_idx], target_mod)
                    continue
                elif b_low == target_mod:
                    # Cancel circumflex on triple key: 'â' + 'a' -> 'aa'
                    buf[matched_idx] = _set_base_preserving_tone(buf[matched_idx], kl)
                    buf.append(k)
                    continue

        # 3. Handle Telex 'w' or VNI '6'/'7'/'8'
        if (mode == "telex" and kl == "w") or (mode == "vni" and kl in ("6", "7", "8")):
            vowel_positions = [idx for idx, c in enumerate(buf) if c in CHAR_TO_BASE_TONE]
            if vowel_positions:
                if mode == "telex":
                    # Check 'uo' -> 'ươ' (unless 'qu' + 'o')
                    applied = False
                    if len(vowel_positions) >= 2:
                        i1, i2 = vowel_positions[-2], vowel_positions[-1]
                        b1 = CHAR_TO_BASE_TONE[buf[i1]][0].lower()
                        b2 = CHAR_TO_BASE_TONE[buf[i2]][0].lower()
                        is_qu = i1 >= 1 and buf[i1 - 1].lower() == "q" and b1 == "u"
                        if i2 == i1 + 1 and b1 in ("u", "ư") and b2 == "o" and not is_qu:
                            buf[i1] = _set_base_preserving_tone(buf[i1], "ư")
                            buf[i2] = _set_base_preserving_tone(buf[i2], "ơ")
                            applied = True
                        elif i2 == i1 + 1 and b1 == "ư" and b2 == "ơ":
                            # Double 'w' cancels 'ươ' -> 'uow'
                            buf[i1] = _set_base_preserving_tone(buf[i1], "u")
                            buf[i2] = _set_base_preserving_tone(buf[i2], "o")
                            buf.append(k)
                            applied = True
                    if not applied:
                        for vp in reversed(vowel_positions):
                            b_low = CHAR_TO_BASE_TONE[buf[vp]][0].lower()
                            is_qu_u = vp >= 1 and buf[vp - 1].lower() == "q" and b_low == "u"
                            if is_qu_u:
                                continue
                            if b_low in ("a", "o", "u"):
                                new_b = {"a": "ă", "o": "ơ", "u": "ư"}[b_low]
                                buf[vp] = _set_base_preserving_tone(buf[vp], new_b)
                                applied = True
                                break
                            elif b_low in ("ă", "ơ", "ư"):
                                orig_b = {"ă": "a", "ơ": "o", "ư": "u"}[b_low]
                                buf[vp] = _set_base_preserving_tone(buf[vp], orig_b)
                                buf.append(k)
                                applied = True
                                break
                    if applied:
                        continue
                    if unikey_standalone_w:
                        buf.append("Ư" if k.isupper() else "ư")
                        continue
                else:
                    # VNI '6' (circumflex), '7' (horn), '8' (breve)
                    applied = False
                    for vp in reversed(vowel_positions):
                        b_low = CHAR_TO_BASE_TONE[buf[vp]][0].lower()
                        if kl == "6" and b_low in ("a", "e", "o"):
                            buf[vp] = _set_base_preserving_tone(buf[vp], {"a": "â", "e": "ê", "o": "ô"}[b_low])
                            applied = True
                            break
                        elif kl == "7" and b_low in ("o", "u"):
                            buf[vp] = _set_base_preserving_tone(buf[vp], {"o": "ơ", "u": "ư"}[b_low])
                            applied = True
                            break
                        elif kl == "8" and b_low == "a":
                            buf[vp] = _set_base_preserving_tone(buf[vp], "ă")
                            applied = True
                            break
                    if applied:
                        continue
            elif mode == "telex" and unikey_standalone_w:
                buf.append("Ư" if k.isupper() else "ư")
                continue

        # 4. Handle Tone Key ('s', 'f', 'r', 'x', 'j' or '1'..'5')
        if kl in tone_map and not tone_cancelled:
            has_vowel = any(c in CHAR_TO_BASE_TONE for c in buf)
            if has_vowel:
                new_tone = tone_map[kl]
                if active_tone == new_tone:
                    # Pressing same tone key twice cancels tone and emits literal key!
                    active_tone = 0
                    tone_cancelled = True
                    for idx, c in enumerate(buf):
                        if c in CHAR_TO_BASE_TONE:
                            buf[idx] = _apply_tone_to_char(c, 0)
                    buf.append(k)
                else:
                    active_tone = new_tone
                continue

        buf.append(k)

    # Place active_tone onto the appropriate vowel if active_tone != 0
    if active_tone != 0:
        # Clear any existing tones first
        for idx, c in enumerate(buf):
            if c in CHAR_TO_BASE_TONE:
                buf[idx] = _apply_tone_to_char(c, 0)
        # Find where trailing consonant coda starts
        coda_start = len(buf)
        while coda_start > 0 and buf[coda_start - 1] not in CHAR_TO_BASE_TONE:
            coda_start -= 1
        t_pos = _select_tone_position(buf, coda_start)
        if t_pos != -1:
            buf[t_pos] = _apply_tone_to_char(buf[t_pos], active_tone)

    return unicodedata.normalize("NFC", "".join(buf))


def corrupt_english_with_telex(word: str) -> str:
    """Simulates typing an English/foreign ASCII word while Vietnamese Telex IME is left ON.

    Examples:
        'meeting'  -> 'mêting'
        'wao'      -> 'ưao'
        'feedback' -> 'fêdback'
        'google'   -> 'gôgle'
        'review'   -> 'reviư'
        'folder'   -> 'foldẻ'
        'task'     -> 'ták'
    """
    if not word or not word.isascii() or not word.isalpha():
        return word
    return compose_keystrokes_fsm(list(word), mode="telex", unikey_standalone_w=True)

