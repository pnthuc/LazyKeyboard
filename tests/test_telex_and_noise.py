"""Unit tests for Vietnamese Telex/VNI Finite-State Machine, QWERTY geometry, and Noise Generator."""

from lazykeyboard.noise_generator import LazyKeyboardNoiseGenerator, NaiveVSECNoiseGenerator
from lazykeyboard.protected_spans import classify_protected_token, get_protected_mask
from lazykeyboard.telex_fsm import (
    QWERTY_NEIGHBORS,
    compose_keystrokes_fsm,
    strip_vietnamese_diacritics,
    syllable_to_keystrokes,
)


def test_telex_roundtrip_standard_syllables():
    words = [
        "học", "được", "trường", "người", "nữa", "giữa", "quốc", "việt",
        "tiếng", "hoàng", "mãi", "nghiêng", "khuya", "phải", "đâu",
    ]
    for w in words:
        keys = syllable_to_keystrokes(w, mode="telex", end_tone=True)
        recomposed = compose_keystrokes_fsm(keys, mode="telex")
        assert recomposed == w, f"Roundtrip failed for {w}: keys={keys} -> {recomposed}"


def test_first_principles_hco_and_dduowch():
    # 1. 'học' -> ['h', 'o', 'c', 'j']; swapping 'o' and 'c' -> ['h', 'c', 'o', 'j'] -> 'hcọ'!
    keys_hoc = syllable_to_keystrokes("học", mode="telex", end_tone=True)
    assert keys_hoc == ["h", "o", "c", "j"]
    swapped = ["h", "c", "o", "j"]
    assert compose_keystrokes_fsm(swapped, mode="telex") == "hcọ"

    # 2. 'được' -> ['d', 'd', 'u', 'o', 'w', 'c', 'j']; 'h' is top horizontal neighbor of 'j' on QWERTY!
    keys_duoc = syllable_to_keystrokes("được", mode="telex", end_tone=True)
    assert keys_duoc == ["d", "d", "u", "o", "w", "c", "j"]
    j_neighbors = [k for k, _ in QWERTY_NEIGHBORS["j"]]
    assert "h" in j_neighbors
    slipped_raw = "".join(keys_duoc[:-1] + ["h"])
    assert slipped_raw == "dduowch"


def test_double_tone_cancellation():
    # Pressing 'j' twice in Unikey cancels tone and outputs literal 'j': 'hocj'
    assert compose_keystrokes_fsm(["h", "o", "c", "j", "j"], mode="telex") == "hocj"
    assert compose_keystrokes_fsm(["d", "d", "d", "i"], mode="telex") == "ddi"


def test_protected_spans_detection():
    sent = "t ko đi học được đâu, mai còn phải meeting ở VNU nữa"
    tokens = sent.split()
    mask = get_protected_mask(tokens)
    prot_map = {tok.strip(","): cat for tok, cat in zip(tokens, mask) if cat is not None}
    assert prot_map["t"] == "abbrev"
    assert prot_map["ko"] == "abbrev"
    assert prot_map["meeting"] == "english"
    assert prot_map["VNU"] == "entity"
    assert classify_protected_token("học", token_index=3) is None
    assert classify_protected_token("được", token_index=4) is None


def test_sentence_noise_preserves_protected_tokens():
    gen = LazyKeyboardNoiseGenerator(seed=123)
    clean = "t ko đi học được đâu, mai còn phải meeting với team VNU nữa"
    for _ in range(30):
        meta = gen.corrupt_sentence(clean, min_errors=2)
        noisy_toks = meta.noisy_text.split()
        assert "t" in noisy_toks
        assert "ko" in noisy_toks
        assert "meeting" in noisy_toks
        assert "team" in noisy_toks
        assert "VNU" in noisy_toks
        assert meta.noisy_text != clean


def test_strip_diacritics():
    assert strip_vietnamese_diacritics("Đội ngũ nghiên cứu Tiếng Việt") == "Doi ngu nghien cuu Tieng Viet"
