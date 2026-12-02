"""Vietnamese Noise Generators for RQ1: LazyKeyboard Biomechanical/IME FSM vs. Naive VSEC.

Implements:
1. `LazyKeyboardNoiseGenerator`: Models pre-IME keystroke streams, broken Telex/VNI
   finite-state machines, physical staggered QWERTY Euclidean key slips, tone drops,
   and whitespace boundary slips while respecting protected conversational spans.
2. `NaiveVSECNoiseGenerator`: Faithful baseline reproducing VSEC's 8% random character
   error generator (90% substitution, 5% deletion, 5% insertion/transposition) without
   Telex FSM or protected conversational entity awareness.
"""

from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from lazykeyboard.protected_spans import get_protected_mask, strip_punct
from lazykeyboard.telex_fsm import (
    ALL_VN_VOWELS,
    CHAR_TO_BASE_TONE,
    TONE_TELEX,
    VOWEL_TONE_TABLE,
    compose_keystrokes_fsm,
    has_vietnamese_diacritics,
    is_canonical_vietnamese_syllable,
    sample_qwerty_slip,
    strip_vietnamese_diacritics,
    syllable_to_keystrokes,
)


def _split_affixes(token: str) -> Tuple[str, str, str]:
    """Splits leading and trailing punctuation from a whitespace token."""
    start = 0
    end = len(token)
    while start < end and not token[start].isalnum():
        start += 1
    while end > start and not token[end - 1].isalnum():
        end -= 1
    return token[:start], token[start:end], token[end:]


@dataclass
class NoiseMetadata:
    noisy_text: str
    clean_text: str
    num_corrupted_words: int = 0
    error_types: List[str] = field(default_factory=list)
    protected_spans: List[str] = field(default_factory=list)


@dataclass
class LazyKeyboardNoiseConfig:
    word_error_prob: float = 0.28
    max_corrupted_ratio: float = 0.55
    space_merge_prob: float = 0.03
    space_split_prob: float = 0.02
    vni_ratio: float = 0.10
    # Distribution over word-level motor/IME error mechanisms:
    mechanism_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "pre_ime_transpose": 0.22,     # e.g. 'học' -> ['h','c','o','j'] -> 'hcọ'
            "raw_telex_leak": 0.20,        # e.g. 'được' -> 'dduowcj' / 'hocj'
            "broken_telex_qwerty": 0.18,   # e.g. 'được' -> 'dduowch' (raw Telex + QWERTY slip)
            "double_key_cancel": 0.10,     # e.g. 'trường' -> 'trươngf' / 'vieetj'
            "qwerty_key_slip": 0.14,       # e.g. 'phải' -> 'phảu' / 'ohải'
            "diacritic_drop_shift": 0.10,  # e.g. 'được' -> 'đươc' / 'duoc' / wrong tone
            "char_omit_or_dup": 0.06,      # fast-typing dropped or doubled consonant/vowel
        }
    )


class LazyKeyboardNoiseGenerator:
    """Realistic Vietnamese biomechanical QWERTY + Telex/VNI FSM noise generator."""

    def __init__(
        self,
        config: Optional[LazyKeyboardNoiseConfig] = None,
        seed: int = 42,
        extra_protected_vocab: Optional[set[str]] = None,
    ) -> None:
        self.config = config or LazyKeyboardNoiseConfig()
        self.rng = random.Random(seed)
        self.extra_protected_vocab = extra_protected_vocab or set()

    def corrupt_syllable(self, word: str, force_mechanism: Optional[str] = None) -> Tuple[str, str]:
        """Applies a single realistic motor/IME perturbation to a clean Vietnamese word."""
        word = unicodedata.normalize("NFC", word)
        if len(word) < 2:
            return word, "none"

        mode = "vni" if self.rng.random() < self.config.vni_ratio else "telex"
        end_tone = self.rng.random() < 0.85
        end_mod = self.rng.random() < 0.35
        keys = syllable_to_keystrokes(word, mode=mode, end_tone=end_tone, end_modifier=end_mod)

        if force_mechanism is not None:
            mech = force_mechanism
        else:
            mechs = list(self.config.mechanism_weights.keys())
            weights = [self.config.mechanism_weights[m] for m in mechs]
            # If word has no diacritics, shift probability away from diacritic-only errors
            if not has_vietnamese_diacritics(word):
                mechs = ["pre_ime_transpose", "qwerty_key_slip", "char_omit_or_dup"]
                weights = [0.40, 0.40, 0.20]
            mech = self.rng.choices(mechs, weights=weights, k=1)[0]

        corrupted = word

        if mech == "pre_ime_transpose" and len(keys) >= 3:
            # Swap two adjacent keystrokes BEFORE running the Telex/VNI FSM composer!
            # Naturally produces 'hcọ' from ['h','o','c','j'] -> ['h','c','o','j']!
            valid_positions = list(range(1, len(keys) - 1)) if len(keys) >= 4 else list(range(len(keys) - 1))
            pos = self.rng.choice(valid_positions)
            k_copy = keys[:]
            k_copy[pos], k_copy[pos + 1] = k_copy[pos + 1], k_copy[pos]
            corrupted = compose_keystrokes_fsm(k_copy, mode=mode)
            if corrupted == word:
                # Fallback raw swap on surface characters
                chars = list(word)
                p2 = self.rng.randrange(len(chars) - 1)
                chars[p2], chars[p2 + 1] = chars[p2 + 1], chars[p2]
                corrupted = "".join(chars)

        elif mech == "raw_telex_leak":
            # IME temporarily disabled or syllable buffer flushed raw keystrokes
            corrupted = "".join(keys)

        elif mech == "broken_telex_qwerty":
            # Raw or partially composed Telex combined with a physical QWERTY key slip
            # Naturally produces 'dduowch' from 'được' (['d','d','u','o','w','c','j'] -> slip 'j'->'h')!
            k_copy = keys[:]
            slip_idx = len(k_copy) - 1 if self.rng.random() < 0.65 else self.rng.randrange(len(k_copy))
            k_copy[slip_idx] = sample_qwerty_slip(k_copy[slip_idx], self.rng)
            if self.rng.random() < 0.70:
                corrupted = "".join(k_copy)
            else:
                corrupted = compose_keystrokes_fsm(k_copy, mode=mode)

        elif mech == "double_key_cancel":
            # User accidentally double-taps a modifier/tone key, cancelling IME composition
            k_copy = keys[:]
            mod_Positions = [
                idx for idx, k in enumerate(k_copy)
                if k.lower() in ("s", "f", "r", "x", "j", "w", "d", "a", "e", "o", "1", "2", "3", "4", "5", "6", "7", "8", "9")
            ]
            if mod_Positions:
                pos = mod_Positions[-1]
                k_copy.insert(pos + 1, k_copy[pos])
                corrupted = compose_keystrokes_fsm(k_copy, mode=mode)
            if corrupted == word:
                corrupted = "".join(keys)

        elif mech == "qwerty_key_slip":
            # Physical slip on QWERTY keystroke stream followed by normal IME composition
            k_copy = keys[:]
            pos = self.rng.randrange(len(k_copy))
            k_copy[pos] = sample_qwerty_slip(k_copy[pos], self.rng)
            corrupted = compose_keystrokes_fsm(k_copy, mode=mode)

        elif mech == "diacritic_drop_shift":
            r = self.rng.random()
            if r < 0.50:
                # Complete diacritic drop on fast typing
                corrupted = strip_vietnamese_diacritics(word)
            elif r < 0.80 and len(keys) >= 2:
                # Drop only the final tone/modifier keystroke (e.g., 'được' -> 'đươc')
                corrupted = compose_keystrokes_fsm(keys[:-1], mode=mode)
            else:
                # Wrong tone key pressed
                tone_keys = [idx for idx, k in enumerate(keys) if k.lower() in ("s", "f", "r", "x", "j")]
                k_copy = keys[:]
                if tone_keys:
                    ti = tone_keys[-1]
                    alt = [t for t in ("s", "f", "r", "x", "j") if t != k_copy[ti].lower()]
                    k_copy[ti] = self.rng.choice(alt)
                else:
                    k_copy.append(self.rng.choice(["s", "f", "j"]))
                corrupted = compose_keystrokes_fsm(k_copy, mode="telex")

        elif mech == "char_omit_or_dup":
            if self.rng.random() < 0.55 and len(keys) >= 3:
                pos = self.rng.randrange(1, len(keys))
                k_copy = keys[:pos] + keys[pos + 1 :]
                corrupted = compose_keystrokes_fsm(k_copy, mode=mode)
            else:
                pos = self.rng.randrange(len(word))
                corrupted = word[: pos + 1] + word[pos] + word[pos + 1 :]

        if corrupted == word:
            # Guarantee perturbation if chosen for corruption
            if has_vietnamese_diacritics(word):
                corrupted = "".join(keys)
            elif len(word) >= 2:
                pos = self.rng.randrange(len(word))
                corrupted = word[:pos] + sample_qwerty_slip(word[pos], self.rng) + word[pos + 1 :]

        return unicodedata.normalize("NFC", corrupted), mech

    def corrupt_sentence(
        self,
        sentence: str,
        min_errors: int = 0,
        force_heavy_telex: bool = False,
    ) -> NoiseMetadata:
        """Corrupts standard Vietnamese syllables in a conversational sentence while preserving style spans."""
        clean_sentence = unicodedata.normalize("NFC", " ".join(sentence.strip().split()))
        if not clean_sentence:
            return NoiseMetadata(noisy_text="", clean_text="")

        tokens = clean_sentence.split(" ")
        prot_mask = get_protected_mask(tokens, extra_protected_vocab=self.extra_protected_vocab)

        protected_spans = [
            strip_punct(tok) for tok, cat in zip(tokens, prot_mask) if cat is not None and strip_punct(tok)
        ]

        eligible_indices: List[int] = []
        for idx, (tok, cat) in enumerate(zip(tokens, prot_mask)):
            if cat is not None:
                continue
            _, core, _ = _split_affixes(tok)
            if len(core) >= 2 and core.isalpha():
                eligible_indices.append(idx)

        if not eligible_indices:
            return NoiseMetadata(
                noisy_text=clean_sentence,
                clean_text=clean_sentence,
                num_corrupted_words=0,
                protected_spans=protected_spans,
            )

        word_prob = 0.65 if force_heavy_telex else self.config.word_error_prob
        selected: List[int] = [idx for idx in eligible_indices if self.rng.random() < word_prob]

        if len(selected) < min_errors:
            remaining = [i for i in eligible_indices if i not in selected]
            self.rng.shuffle(remaining)
            selected.extend(remaining[: min_errors - len(selected)])

        max_allowed = max(min_errors, int(round(len(tokens) * (0.80 if force_heavy_telex else self.config.max_corrupted_ratio))))
        if len(selected) > max_allowed:
            selected = self.rng.sample(selected, max_allowed)

        selected_set = set(selected)
        noisy_tokens: List[str] = []
        error_types: List[str] = []

        heavy_mechs = ["raw_telex_leak", "broken_telex_qwerty", "pre_ime_transpose", "double_key_cancel"]

        for idx, tok in enumerate(tokens):
            if idx in selected_set:
                pre, core, post = _split_affixes(tok)
                forced = self.rng.choice(heavy_mechs) if force_heavy_telex else None
                bad_core, mech = self.corrupt_syllable(core, force_mechanism=forced)
                if bad_core != core:
                    error_types.append(mech)
                noisy_tokens.append(f"{pre}{bad_core}{post}")
            else:
                noisy_tokens.append(tok)

        # Optional whitespace fusion / split between non-protected Vietnamese syllables
        if not force_heavy_telex and len(noisy_tokens) >= 4:
            r_space = self.rng.random()
            if r_space < self.config.space_merge_prob:
                cand_merges = [
                    i for i in range(len(noisy_tokens) - 1)
                    if prot_mask[i] is None
                    and prot_mask[i + 1] is None
                    and noisy_tokens[i].isalpha()
                    and noisy_tokens[i + 1].isalpha()
                ]
                if cand_merges:
                    mi = self.rng.choice(cand_merges)
                    noisy_tokens = (
                        noisy_tokens[:mi]
                        + [noisy_tokens[mi] + noisy_tokens[mi + 1]]
                        + noisy_tokens[mi + 2 :]
                    )
                    error_types.append("space_merge")
            elif r_space < self.config.space_merge_prob + self.config.space_split_prob:
                cand_splits = [
                    i for i in range(len(noisy_tokens))
                    if prot_mask[i] is None and noisy_tokens[i].isalpha() and len(noisy_tokens[i]) >= 4
                ]
                if cand_splits:
                    si = self.rng.choice(cand_splits)
                    w = noisy_tokens[si]
                    cut = self.rng.randrange(1, len(w))
                    noisy_tokens = noisy_tokens[:si] + [w[:cut], w[cut:]] + noisy_tokens[si + 1 :]
                    error_types.append("space_split")

        return NoiseMetadata(
            noisy_text=" ".join(noisy_tokens),
            clean_text=clean_sentence,
            num_corrupted_words=len(error_types),
            error_types=error_types,
            protected_spans=protected_spans,
        )


# ---------------------------------------------------------------------------
# Baseline Naive Random Error Generator (VSEC 2021 style: 8% word error, 90/5/5)
# ---------------------------------------------------------------------------
_VN_ALPHABET = list(
    "abcdefghijklmnopqrstuvwxyz"
    "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
)


class NaiveVSECNoiseGenerator:
    """Reproduces traditional VSEC-style random character corruption (8% rate, 90/5/5).

    Lacks Telex/VNI state-machine modeling, lacks physical QWERTY adjacency, and
    randomly corrupts tokens without conversational entity awareness.
    """

    def __init__(self, word_error_prob: float = 0.15, seed: int = 42) -> None:
        self.word_error_prob = word_error_prob
        self.rng = random.Random(seed)

    def corrupt_word_naive(self, word: str) -> str:
        if not word:
            return word
        chars = list(word)
        r = self.rng.random()
        if r < 0.90:
            # Random character/diacritic substitution
            pos = self.rng.randrange(len(chars))
            rep = self.rng.choice(_VN_ALPHABET)
            chars[pos] = rep.upper() if chars[pos].isupper() else rep
        elif r < 0.95 and len(chars) >= 2:
            # Random character deletion
            pos = self.rng.randrange(len(chars))
            del chars[pos]
        else:
            # Random character insertion
            pos = self.rng.randrange(len(chars) + 1)
            chars.insert(pos, self.rng.choice(_VN_ALPHABET))
        return unicodedata.normalize("NFC", "".join(chars))

    def corrupt_sentence(self, sentence: str, min_errors: int = 0) -> NoiseMetadata:
        clean_sentence = unicodedata.normalize("NFC", " ".join(sentence.strip().split()))
        if not clean_sentence:
            return NoiseMetadata(noisy_text="", clean_text="")
        tokens = clean_sentence.split(" ")
        eligible = [i for i, t in enumerate(tokens) if len(_split_affixes(t)[1]) >= 2]
        selected = [i for i in eligible if self.rng.random() < self.word_error_prob]
        if len(selected) < min_errors and eligible:
            rem = [i for i in eligible if i not in selected]
            self.rng.shuffle(rem)
            selected.extend(rem[: min_errors - len(selected)])
        sel_set = set(selected)
        out: List[str] = []
        errs: List[str] = []
        for idx, tok in enumerate(tokens):
            if idx in sel_set:
                pre, core, post = _split_affixes(tok)
                bad = self.corrupt_word_naive(core)
                if bad != core:
                    errs.append("naive_random_char")
                out.append(f"{pre}{bad}{post}")
            else:
                out.append(tok)
        return NoiseMetadata(
            noisy_text=" ".join(out),
            clean_text=clean_sentence,
            num_corrupted_words=len(errs),
            error_types=errs,
        )
