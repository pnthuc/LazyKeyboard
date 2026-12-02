"""Bidirectional IME + Lazy Unaccented Noise Generator v2 (Phase 2 Research).

Extends Phase 1 `LazyKeyboardNoiseGenerator` with 4 authentic real-world typing phenomena:
1. Reverse-IME Corruption on English Code-Switching (`reverse_ime_english`):
   User forgets to disable Vietnamese Telex while typing English ('meeting' -> 'mêting',
   'review' -> 'reviư', 'google' -> 'gôgle', 'folder' -> 'foldẻ', 'wao' -> 'ưao').
2. Clause/Sentence-level Lazy Unaccented Typing (`lazy_unaccented_clause`):
   Fast mobile/desktop typing omitting 75%-100% of diacritics across an utterance
   ('xin chao', 'm la ai', 'sao cha thay thay doi j', 'co j hot hon bth a').
3. Free-order Delayed Modifiers & VIQR Punctuation Tones (`delayed_free_modifier`):
   Trailing 'd' for 'đ' ('đâu' -> 'daud'), trailing extra Telex keys ('được' -> 'dduocjw'),
   or punctuation tone markers ('còn' -> 'con`', 'phải' -> 'phai?').
4. Expressive Key-hold Repetition (`expressive_key_repeat`):
   Repeated trailing tone/vowel keys in informal chat ('mà' -> 'mafff', 'nhé' -> 'nhesss').
"""

from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from lazykeyboard.noise_generator import LazyKeyboardNoiseGenerator, _split_affixes
from lazykeyboard.protected_spans import COMMON_ENGLISH_CODESWITCH, get_protected_mask, strip_punct
from lazykeyboard.telex_fsm import (
    CHAR_TO_BASE_TONE,
    TONE_TELEX,
    corrupt_english_with_telex,
    has_vietnamese_diacritics,
    sample_qwerty_slip,
    strip_vietnamese_diacritics,
    syllable_to_keystrokes,
)


@dataclass
class TokenErrorAnnotation:
    token_idx: int
    noisy_token: str
    clean_token: str
    phenomenon: str


@dataclass
class NoiseMetadataV2:
    noisy_text: str
    clean_text: str
    regime: str  # "clean_identity", "lazy_unaccented", "mixed_bidirectional"
    annotations: List[TokenErrorAnnotation] = field(default_factory=list)


class LazyKeyboardNoiseGeneratorV2:
    """Bidirectional Vietnamese-English IME + Biomechanical Noise Generator (v2)."""

    def __init__(
        self,
        seed: int = 2026,
        extra_protected_vocab: Optional[Set[str]] = None,
        word_error_prob: float = 0.32,
        reverse_ime_english_prob: float = 0.45,
        lazy_unaccented_sentence_prob: float = 0.24,
    ) -> None:
        self.rng = random.Random(seed)
        self.extra_protected_vocab = extra_protected_vocab or set()
        self.word_error_prob = word_error_prob
        self.reverse_ime_english_prob = reverse_ime_english_prob
        self.lazy_unaccented_sentence_prob = lazy_unaccented_sentence_prob
        self.v1_gen = LazyKeyboardNoiseGenerator(seed=seed + 7, extra_protected_vocab=self.extra_protected_vocab)

    def corrupt_delayed_or_expressive(self, word: str) -> Tuple[str, str]:
        """Applies free-order delayed Telex modifiers ('daud', 'dduocjw', 'con`') or key-hold ('mafff')."""
        w = unicodedata.normalize("NFC", word)
        low = w.lower()

        # Case A: Word starts with 'đ' -> user types single 'd' at start and delayed 'd' at end ('đâu' -> 'daud')
        if low.startswith("đ") and len(w) >= 2 and self.rng.random() < 0.45:
            stripped = strip_vietnamese_diacritics(w)
            return stripped + ("D" if w[0].isupper() else "d"), "delayed_free_modifier"

        # Case B: Expressive repeated tone key at end ('mà' -> 'mafff', 'quá' -> 'quasss')
        tones_found = [CHAR_TO_BASE_TONE[c][1] for c in w if c in CHAR_TO_BASE_TONE and CHAR_TO_BASE_TONE[c][1] != 0]
        if tones_found and self.rng.random() < 0.30:
            tk = TONE_TELEX[tones_found[-1]]
            repeats = self.rng.choice([2, 3])
            base_no_tone = strip_vietnamese_diacritics(w)
            return base_no_tone + (tk * repeats), "expressive_key_repeat"

        # Case C: VIQR punctuation tone ('còn' -> 'con`', 'phải' -> 'phai?', 'cũng' -> 'cung~')
        viqr_map = {1: "`", 2: "'", 3: "?", 4: "~", 5: "."}
        if tones_found and tones_found[-1] in (1, 3, 4) and self.rng.random() < 0.30:
            return strip_vietnamese_diacritics(w) + viqr_map[tones_found[-1]], "delayed_free_modifier"

        # Case D: Extra trailing modifier leak ('được' -> 'dduocjw', 'trường' -> 'truongwf')
        keys = syllable_to_keystrokes(w, mode="telex", end_tone=True, end_modifier=True)
        if len(keys) >= 3:
            # Swap last two modifier/tone keys so both leak uncomposed
            k_copy = keys[:]
            k_copy[-2], k_copy[-1] = k_copy[-1], k_copy[-2]
            cand = "".join(k_copy)
            if cand != w:
                return cand, "delayed_free_modifier"

        return strip_vietnamese_diacritics(w), "lazy_unaccented_clause"

    def corrupt_sentence_v2(
        self,
        sentence: str,
        force_regime: Optional[str] = None,
        min_errors: int = 1,
    ) -> NoiseMetadataV2:
        """Corrupts a clean conversational sentence under v2 Bidirectional + Lazy Unaccented channel."""
        clean = unicodedata.normalize("NFC", " ".join(sentence.strip().split()))
        if not clean:
            return NoiseMetadataV2(noisy_text="", clean_text="", regime="clean_identity")

        tokens = clean.split(" ")
        prot_mask = get_protected_mask(tokens, extra_protected_vocab=self.extra_protected_vocab)

        regime = force_regime
        if regime is None:
            regime = (
                "lazy_unaccented"
                if self.rng.random() < self.lazy_unaccented_sentence_prob
                else "mixed_bidirectional"
            )

        if regime == "clean_identity":
            return NoiseMetadataV2(noisy_text=clean, clean_text=clean, regime="clean_identity")

        noisy_tokens = tokens[:]
        annotations: List[TokenErrorAnnotation] = []

        # REGIME 1: Clause / Sentence-level Lazy Unaccented Typing ('xin chao', 'sao cha thay thay doi j')
        if regime == "lazy_unaccented":
            drop_rate = self.rng.uniform(0.75, 1.0)
            for idx, (tok, cat) in enumerate(zip(tokens, prot_mask)):
                pre, core, post = _split_affixes(tok)
                if cat is None and core.isalpha():
                    if has_vietnamese_diacritics(core) and self.rng.random() < drop_rate:
                        bad = strip_vietnamese_diacritics(core)
                        # 18% chance of an accompanying fast-typing char drop or QWERTY slip ('xin chao' -> 'xn xhao')
                        if len(bad) >= 3 and self.rng.random() < 0.18:
                            if self.rng.random() < 0.5:
                                cut = self.rng.randrange(1, len(bad))
                                bad = bad[:cut] + bad[cut + 1 :]
                            else:
                                p = self.rng.randrange(len(bad))
                                bad = bad[:p] + sample_qwerty_slip(bad[p], self.rng) + bad[p + 1 :]
                        noisy_tokens[idx] = f"{pre}{bad}{post}"
                        if noisy_tokens[idx] != tok:
                            annotations.append(
                                TokenErrorAnnotation(idx, noisy_tokens[idx], tok, "lazy_unaccented_clause")
                            )
                elif cat == "english" and core.lower() in COMMON_ENGLISH_CODESWITCH and self.rng.random() < 0.25:
                    rev = corrupt_english_with_telex(core)
                    if rev != core:
                        noisy_tokens[idx] = f"{pre}{rev}{post}"
                        annotations.append(
                            TokenErrorAnnotation(idx, noisy_tokens[idx], tok, "reverse_ime_english")
                        )

            if annotations:
                return NoiseMetadataV2(
                    noisy_text=" ".join(noisy_tokens),
                    clean_text=clean,
                    regime="lazy_unaccented",
                    annotations=annotations,
                )

        # REGIME 2: Mixed Bidirectional IME + QWERTY + Delayed/Expressive
        vn_candidates: List[int] = []
        en_candidates: List[int] = []
        for idx, (tok, cat) in enumerate(zip(tokens, prot_mask)):
            _, core, _ = _split_affixes(tok)
            if cat is None and len(core) >= 2 and core.isalpha():
                vn_candidates.append(idx)
            elif cat == "english" and core.isascii() and core.isalpha() and len(core) >= 3:
                if corrupt_english_with_telex(core) != core:
                    en_candidates.append(idx)

        # Corrupt English code-switched tokens via Reverse-IME ('meeting' -> 'mêting')
        for idx in en_candidates:
            if self.rng.random() < self.reverse_ime_english_prob:
                pre, core, post = _split_affixes(tokens[idx])
                rev = corrupt_english_with_telex(core)
                if rev != core:
                    noisy_tokens[idx] = f"{pre}{rev}{post}"
                    annotations.append(
                        TokenErrorAnnotation(idx, noisy_tokens[idx], tokens[idx], "reverse_ime_english")
                    )

        # Corrupt Vietnamese words via extended v2 mechanisms
        selected_vn = [i for i in vn_candidates if self.rng.random() < self.word_error_prob]
        needed = max(0, min_errors - len(annotations) - len(selected_vn))
        if needed > 0 and vn_candidates:
            rem = [i for i in vn_candidates if i not in selected_vn]
            self.rng.shuffle(rem)
            selected_vn.extend(rem[:needed])

        v2_mechs = [
            "pre_ime_transpose",
            "broken_telex_qwerty",
            "raw_telex_leak",
            "delayed_or_expressive",
            "qwerty_key_slip",
            "diacritic_drop_shift",
            "char_omit_or_dup",
        ]
        v2_weights = [0.20, 0.18, 0.16, 0.18, 0.12, 0.10, 0.06]

        for idx in selected_vn:
            pre, core, post = _split_affixes(tokens[idx])
            chosen_m = self.rng.choices(v2_mechs, weights=v2_weights, k=1)[0]
            if chosen_m == "delayed_or_expressive" and has_vietnamese_diacritics(core):
                bad_core, phenom = self.corrupt_delayed_or_expressive(core)
            else:
                fallback_m = "qwerty_key_slip" if chosen_m == "delayed_or_expressive" else chosen_m
                bad_core, phenom = self.v1_gen.corrupt_syllable(core, force_mechanism=fallback_m)
            noisy_tokens[idx] = f"{pre}{bad_core}{post}"
            if noisy_tokens[idx] != tokens[idx]:
                annotations.append(TokenErrorAnnotation(idx, noisy_tokens[idx], tokens[idx], phenom))

        return NoiseMetadataV2(
            noisy_text=" ".join(noisy_tokens),
            clean_text=clean,
            regime="mixed_bidirectional",
            annotations=annotations,
        )
