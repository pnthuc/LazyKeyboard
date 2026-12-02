"""Lightweight Post-Decoding Selective Guardrail for RQ3.

Prevents over-correction of verified intentional conversational tokens (abbreviations,
known English code-switching, proper nouns/acronyms, pure numeric tokens) and blocks
structural hallucinations while NEVER locking broken Telex (e.g., 'dduowch', 'thwr')
or VNI digit-keystroke typos (e.g., 'd9i', 'ho5c').
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional, Set

from lazykeyboard.metrics import is_sentence_hallucinated
from lazykeyboard.protected_spans import (
    COMMON_ENGLISH_CODESWITCH,
    INTENTIONAL_ABBREVIATIONS,
    strip_punct,
)

_URL_HANDLE_RE = re.compile(r"^(https?://|www\.|@|#)", re.IGNORECASE)
_NUMERIC_TOKEN_RE = re.compile(r"^\d+([.,:/-]\d+)*(k|m|b|h|p|s|%|đ|vnd|usd|gb|mb|ms)?$", re.IGNORECASE)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.strip().split()))


def is_strict_protected_token(
    token: str,
    token_index: int = 0,
    extra_protected_vocab: Optional[Set[str]] = None,
) -> bool:
    """Strict high-precision check for tokens that must not be altered by the corrector.

    Unlike dataset-building heuristics, this intentionally excludes generic unknown
    ASCII strings (which could be raw Telex like 'dduowch' or 'vuwaf') and excludes
    letter-digit-letter strings (which could be VNI typos like 'd9i' or 'ho5c').
    """
    if _URL_HANDLE_RE.match(token):
        return True

    clean = unicodedata.normalize("NFC", strip_punct(token))
    if not clean:
        return True

    if _NUMERIC_TOKEN_RE.match(clean):
        return True

    low = clean.lower()
    if low in INTENTIONAL_ABBREVIATIONS or low in COMMON_ENGLISH_CODESWITCH:
        return True
    if extra_protected_vocab and low in extra_protected_vocab:
        return True

    # All-caps acronym (e.g., TH, VNU, FPT, API, GPU)
    if len(clean) >= 2 and clean.isupper() and any(c.isalpha() for c in clean):
        return True

    # CamelCase brand/entity (e.g., TocoToco, YouTube, TikTok)
    if len(clean) >= 2 and clean.isalpha() and any(c.isupper() for c in clean[1:]):
        return True

    # Mid-sentence capitalized proper noun without VNI digits (e.g., Đà, Nẵng, Minh)
    if token_index > 0 and len(clean) >= 2 and clean[0].isupper() and clean.isalpha():
        return True

    return False


def apply_selective_guardrail(
    src: str,
    pred: str,
    extra_protected_vocab: Optional[Set[str]] = None,
) -> str:
    """Applies surgical per-token keystroke-space plausibility & protected-span verification."""
    from lazykeyboard.keystroke_guard import apply_keystroke_guardrail

    return apply_keystroke_guardrail(src, pred, extra_protected_vocab=extra_protected_vocab)

