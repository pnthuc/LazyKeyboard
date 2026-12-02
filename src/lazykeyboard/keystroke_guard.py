"""Keystroke-Space & QWERTY-Weighted Surgical Per-Token Plausibility Guardrail.

Unifies the forward IME/QWERTY noise automata with inference-time verification:
For each aligned token edit (src_i -> pred_i), projects both tokens into canonical
Telex, VNI, Reverse-IME, and ASCII-skeleton spaces, computing QWERTY-aware
Damerau-Levenshtein plausibility. Blocks hallucinations and protected-span
over-corrections surgically per token without discarding valid corrections elsewhere
in the same sentence.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Set

from lazykeyboard.guardrail import is_strict_protected_token
from lazykeyboard.metrics import align_to_target
from lazykeyboard.protected_spans import COMMON_ENGLISH_CODESWITCH, strip_punct
from lazykeyboard.telex_fsm import (
    QWERTY_NEIGHBORS,
    corrupt_english_with_telex,
    has_vietnamese_diacritics,
    is_canonical_vietnamese_syllable,
    strip_vietnamese_diacritics,
    syllable_to_keystrokes,
)

# Precompute unambiguous Reverse-IME bijections: corrupted forms of common English words
# that carry Vietnamese diacritics yet are phonologically IMPOSSIBLE as Vietnamese syllables
# (e.g., 'mêting'->'meeting', 'fêdback'->'feedback', 'gôgle'->'google', 'rêviư'->'review';
# excludes valid Vietnamese homographs like 'tét' from 'test').
_UNAMBIGUOUS_REVERSE_IME_MAP = {}
for _en_w in list(COMMON_ENGLISH_CODESWITCH) + ["wao"]:
    _corr = corrupt_english_with_telex(_en_w)
    if (
        _corr != _en_w
        and has_vietnamese_diacritics(_corr)
        and not is_canonical_vietnamese_syllable(_corr)
    ):
        _UNAMBIGUOUS_REVERSE_IME_MAP[_corr.lower()] = _en_w

_VIQR_TRAIL_MAP = {"`": "f", "'": "s", "?": "r", "~": "x"}
_REPEAT_TRAIL_RE = re.compile(r"([sfrxj])\1+$", re.IGNORECASE)

# Precompute fast O(1) QWERTY neighbor lookup set
_QWERTY_ADJ_SET = {
    (k1, k2)
    for k1, nbrs in QWERTY_NEIGHBORS.items()
    for k2, w in nbrs
    if w >= 0.08
}


def _qwerty_damerau_similarity(a: str, b: str) -> float:
    """Computes normalized [0, 1] Damerau-Levenshtein similarity where adjacent QWERTY
    substitutions cost 0.45 and adjacent transpositions cost 0.50.
    """
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0

    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = float(i)
    for j in range(lb + 1):
        dp[0][j] = float(j)

    for i in range(1, la + 1):
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            if ca == cb:
                sub_cost = 0.0
            elif (ca, cb) in _QWERTY_ADJ_SET:
                sub_cost = 0.45
            else:
                sub_cost = 1.0

            best = min(
                dp[i - 1][j] + 1.0,          # deletion
                dp[i][j - 1] + 1.0,          # insertion
                dp[i - 1][j - 1] + sub_cost, # substitution
            )
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, dp[i - 2][j - 2] + 0.50)  # transposition
            dp[i][j] = best

    max_len = float(max(la, lb))
    return max(0.0, 1.0 - (dp[la][lb] / max_len))


def _normalize_noisy_keystream(token: str) -> str:
    """Normalizes VIQR trailing punctuation (`con`` -> `conf`) and key-hold repeats (`mafff` -> `maf`)."""
    t = token.strip()
    if len(t) >= 2 and t[-1] in _VIQR_TRAIL_MAP and t[:-1].isalnum():
        t = t[:-1] + _VIQR_TRAIL_MAP[t[-1]]
    t = strip_punct(t).lower()
    t = _REPEAT_TRAIL_RE.sub(r"\1", t)
    return "".join(syllable_to_keystrokes(t, mode="telex", end_tone=True))


def token_edit_plausibility(src_tok: str, pred_tok: str) -> float:
    """Returns plausibility score in [0.0, 1.0] that `pred_tok` is the intended word for `src_tok`."""
    s_clean = strip_punct(src_tok).lower()
    p_clean = strip_punct(pred_tok).lower()
    if not s_clean or not p_clean:
        return 1.0 if s_clean == p_clean else 0.0
    if s_clean == p_clean:
        return 1.0

    # 1. Pure diacritic / tone restoration ('chao' -> 'chào', 'la' -> 'là', 'dau' -> 'đâu')
    s_ascii = strip_vietnamese_diacritics(s_clean)
    p_ascii = strip_vietnamese_diacritics(p_clean)
    if s_ascii == p_ascii:
        return 1.0

    # 2. Reverse-IME English restoration ('mêting' -> 'meeting', 'ưao' -> 'wao', 'rêviư' -> 'review')
    if p_clean.isascii() and p_clean.isalpha():
        rev_telex = corrupt_english_with_telex(p_clean).lower()
        if rev_telex == s_clean:
            return 1.0
        rev_sim = _qwerty_damerau_similarity(s_clean, rev_telex)
    else:
        rev_sim = 0.0

    # 3. Forward Telex & VNI keystroke-space similarity ('hcọ'->'học', 'dduowch'->'được', 'd9i'->'đi', 'mafff'->'mà')
    s_keys_t = _normalize_noisy_keystream(src_tok)
    p_keys_t = "".join(syllable_to_keystrokes(p_clean, mode="telex", end_tone=True))
    p_keys_t_imm = "".join(syllable_to_keystrokes(p_clean, mode="telex", end_tone=False))
    p_keys_v = "".join(syllable_to_keystrokes(p_clean, mode="vni", end_tone=True))

    sim_ascii = _qwerty_damerau_similarity(s_ascii, p_ascii)
    sim_telex_end = _qwerty_damerau_similarity(s_keys_t, p_keys_t)
    sim_telex_imm = _qwerty_damerau_similarity(s_keys_t, p_keys_t_imm)
    sim_vni = _qwerty_damerau_similarity(s_clean, p_keys_v)

    # Handle free-order delayed 'd' ('daud' -> 'đâu' where 'ddau' has 'd' at end)
    sim_bag = 0.0
    if len(s_ascii) == len(p_ascii) + 1 and s_ascii.endswith("d") and p_clean.startswith("đ"):
        if s_ascii[:-1] == p_ascii:
            sim_bag = 0.95

    return max(sim_ascii, sim_telex_end, sim_telex_imm, sim_vni, rev_sim, sim_bag)


def apply_keystroke_guardrail(
    src: str,
    pred: str,
    extra_protected_vocab: Optional[Set[str]] = None,
    min_plausibility: float = 0.50,
) -> str:
    """Applies surgical per-token protected-span locking and keystroke-plausibility verification."""
    src_n = unicodedata.normalize("NFC", " ".join(src.strip().split()))
    pred_n = unicodedata.normalize("NFC", " ".join(pred.strip().split()))
    if not src_n or not pred_n:
        return src_n

    src_toks = src_n.split(" ")
    pred_toks = pred_n.split(" ")

    # Severe structural length drift -> fall back safely to input
    if abs(len(pred_toks) - len(src_toks)) > max(3, int(0.35 * len(src_toks))):
        return src_n

    # Case A: 1-to-1 token alignment (most common) -> surgical per-token verification!
    if len(src_toks) == len(pred_toks):
        out: List[str] = []
        for idx, (s_t, p_t) in enumerate(zip(src_toks, pred_toks)):
            p_clean_low = strip_punct(p_t).lower()
            if p_clean_low in _UNAMBIGUOUS_REVERSE_IME_MAP:
                # Model left an unambiguous Reverse-IME corrupted loanword ('mêting') untouched -> restore!
                target_en = _UNAMBIGUOUS_REVERSE_IME_MAP[p_clean_low]
                p_t = re.sub(re.escape(strip_punct(p_t)), target_en, p_t, count=1, flags=re.IGNORECASE)
            if s_t == p_t:
                out.append(p_t)
                continue
            if is_strict_protected_token(s_t, token_index=idx, extra_protected_vocab=extra_protected_vocab):
                out.append(s_t)
                continue
            if token_edit_plausibility(s_t, p_t) >= min_plausibility:
                out.append(p_t)
            else:
                # Implausible semantic hallucination -> reject ONLY this token, keep other valid fixes!
                out.append(s_t)
        return " ".join(out)

    # Case B: Legitimate whitespace split/merge (len differs by 1..3)
    # Align `pred_toks` onto `src_toks` slots so protected tokens stay locked and implausible edits revert
    aligned_pred = align_to_target(pred_toks, src_toks)
    repaired: List[str] = []
    for idx, (s_t, p_slot) in enumerate(zip(src_toks, aligned_pred)):
        if p_slot.startswith("<MERGED:") or not p_slot:
            # Keep model's whole sequence if it's a plausible space merge/split overall
            s_full_ascii = strip_vietnamese_diacritics(src_n.lower().replace(" ", ""))
            p_full_ascii = strip_vietnamese_diacritics(pred_n.lower().replace(" ", ""))
            if _qwerty_damerau_similarity(s_full_ascii, p_full_ascii) >= 0.72:
                return pred_n
            return src_n
        if is_strict_protected_token(s_t, token_index=idx, extra_protected_vocab=extra_protected_vocab):
            repaired.append(s_t)
        elif " " in p_slot:
            # 1 noisy merged token split into 2 clean words ('tựdưng' -> 'tự dưng')
            joined_p = p_slot.replace(" ", "")
            if token_edit_plausibility(s_t, joined_p) >= min_plausibility:
                repaired.append(p_slot)
            else:
                repaired.append(s_t)
        else:
            if token_edit_plausibility(s_t, p_slot) >= min_plausibility:
                repaired.append(p_slot)
            else:
                repaired.append(s_t)
    return " ".join(repaired)
