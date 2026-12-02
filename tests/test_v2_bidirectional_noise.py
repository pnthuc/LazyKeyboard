"""Unit tests for Phase 2 Bidirectional IME (Reverse-Telex on English) and Noise Generator v2."""

from lazykeyboard.noise_generator_v2 import LazyKeyboardNoiseGeneratorV2
from lazykeyboard.telex_fsm import corrupt_english_with_telex


def test_reverse_ime_english_corruption_from_first_principles():
    assert corrupt_english_with_telex("meeting") == "mêting"
    assert corrupt_english_with_telex("wao") == "ưao"
    assert corrupt_english_with_telex("feedback") == "fêdback"
    assert corrupt_english_with_telex("google") == "gôgle"
    assert corrupt_english_with_telex("review") == "rêviư"
    assert corrupt_english_with_telex("view") == "vieư"
    assert corrupt_english_with_telex("folder") == "fỏlde"
    assert corrupt_english_with_telex("task") == "ták"


def test_lazy_unaccented_regime_preserves_style():
    gen = LazyKeyboardNoiseGeneratorV2(seed=42)
    clean = "sao chả thấy thay đổi j bth vậy"
    meta = gen.corrupt_sentence_v2(clean, force_regime="lazy_unaccented")
    toks = meta.noisy_text.split()
    assert "j" in toks
    assert "bth" in toks
    assert meta.noisy_text != clean


def test_mixed_bidirectional_corrupts_english_with_telex():
    gen = LazyKeyboardNoiseGeneratorV2(seed=7, reverse_ime_english_prob=1.0)
    clean = "mai còn phải meeting và gửi feedback cho team nữa"
    meta = gen.corrupt_sentence_v2(clean, force_regime="mixed_bidirectional")
    assert "mêting" in meta.noisy_text
    assert "fêdback" in meta.noisy_text
    phenoms = {a.phenomenon for a in meta.annotations}
    assert "reverse_ime_english" in phenoms
