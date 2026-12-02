"""Comprehensive Evaluation Metrics for Selective Vietnamese Typo Correction.

Computes:
1. VSEC Syllable-level Detection & Correction Metrics: DP, DR, DF, CP, CR, CF.
2. Nôm-compatible Metrics: Word Accuracy (WA), Diacritic Recall (DiaR), Sentence Exact Match (EM).
3. LazyKeyboard Style & Safety Metrics:
   - Style Preservation Rate (SPR) overall + per category (abbrev, english, entity)
   - Over-Correction Rate (OCR) on clean input tokens
   - Hallucination Rate (HR) at sentence level
"""

from __future__ import annotations

import difflib
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from lazykeyboard.protected_spans import get_protected_mask, strip_punct
from lazykeyboard.telex_fsm import has_vietnamese_diacritics, strip_vietnamese_diacritics


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.strip().split()))


def _char_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    a_s = strip_vietnamese_diacritics(a.lower())
    b_s = strip_vietnamese_diacritics(b.lower())
    return difflib.SequenceMatcher(None, a_s, b_s).ratio()


def align_to_target(other_toks: List[str], tgt_toks: List[str]) -> List[str]:
    """Aligns `other_toks` (either `src` or `pred`) onto `tgt_toks` indices (length == len(tgt_toks)).

    Handles 1-to-1 cases directly, and gracefully groups merged/split tokens via SequenceMatcher
    on ASCII-stripped forms when lengths differ.
    """
    if len(other_toks) == len(tgt_toks):
        return list(other_toks)
    if not tgt_toks:
        return []
    if not other_toks:
        return [""] * len(tgt_toks)

    o_keys = [strip_vietnamese_diacritics(t.lower()) for t in other_toks]
    t_keys = [strip_vietnamese_diacritics(t.lower()) for t in tgt_toks]
    sm = difflib.SequenceMatcher(None, t_keys, o_keys, autojunk=False)

    aligned: List[str] = [""] * len(tgt_toks)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                aligned[i1 + offset] = other_toks[j1 + offset]
        elif tag == "replace":
            t_len = i2 - i1
            o_len = j2 - j1
            if t_len == o_len:
                for offset in range(t_len):
                    aligned[i1 + offset] = other_toks[j1 + offset]
            elif t_len == 1:
                # Multiple other tokens merged into 1 target slot (e.g., space split 'h ọc' -> 'học')
                aligned[i1] = " ".join(other_toks[j1:j2])
            elif o_len == 1:
                # Single merged token in other corresponds to multiple target tokens ('đihọc' -> 'đi', 'học')
                # Assign merged token to first target slot and mark remaining slots with empty/mismatch
                # unless `other` wasn't tgt; wait: if both src and pred are aligned the same way, compare works!
                aligned[i1] = other_toks[j1]
                for k in range(i1 + 1, i2):
                    aligned[k] = f"<MERGED:{other_toks[j1]}>"
            else:
                # General M-to-N proportional distribution
                for offset in range(t_len):
                    o_idx = j1 + min(offset, o_len - 1)
                    if offset == t_len - 1 and o_len > t_len:
                        aligned[i1 + offset] = " ".join(other_toks[o_idx:j2])
                    else:
                        aligned[i1 + offset] = other_toks[o_idx]
        elif tag == "delete":
            # Target tokens missing in `other`
            for idx in range(i1, i2):
                aligned[idx] = ""
        elif tag == "insert":
            # Extra tokens in `other` not in target -> attach to adjacent target slot so false alarm is counted!
            extra = " ".join(other_toks[j1:j2])
            attach = max(0, min(i1 - 1, len(tgt_toks) - 1))
            aligned[attach] = (aligned[attach] + " " + extra).strip()

    return aligned


def is_sentence_hallucinated(src: str, pred: str) -> bool:
    """Detects structural drift or fabricated out-of-context tokens in model prediction."""
    src_toks = _norm(src).split() if _norm(src) else []
    pred_toks = _norm(pred).split() if _norm(pred) else []
    if not src_toks:
        return bool(pred_toks)
    # 1. Severe length explosion or truncation (e.g. prompt echo or unfinished generation)
    if abs(len(pred_toks) - len(src_toks)) > max(3, int(0.35 * len(src_toks))):
        return True

    # 2. Check aligned token similarity: an unrelated multi-char word appearing out of nowhere
    aligned_pred = align_to_target(pred_toks, src_toks)
    unexplained_tokens = 0
    for s_tok, p_tok in zip(src_toks, aligned_pred):
        s_clean = strip_punct(s_tok)
        p_clean = strip_punct(p_tok.replace("<MERGED:", "").rstrip(">"))
        if len(s_clean) >= 2 and len(p_clean) >= 3 and s_clean.lower() != p_clean.lower():
            sim = _char_similarity(s_clean, p_clean)
            if sim < 0.30:
                unexplained_tokens += 1
    return unexplained_tokens >= 2 or (unexplained_tokens >= 1 and len(src_toks) <= 4)


@dataclass
class EvaluationReport:
    num_sentences: int
    # VSEC Metrics (%)
    dp: float
    dr: float
    df: float
    cp: float
    cr: float
    cf: float
    # Nôm-compatible Metrics (%)
    word_accuracy: float
    diacritic_recall: float
    sentence_exact_match: float
    # LazyKeyboard Style & Safety Metrics (%)
    style_preservation_rate: float
    spr_abbrev: float
    spr_english: float
    spr_entity: float
    over_correction_rate: float
    hallucination_rate: float
    # Raw counts for statistical transparency
    total_tokens: int
    total_true_errors: int
    total_flagged_errors: int
    total_protected_tokens: int

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "num_sentences": self.num_sentences,
            "DP": round(self.dp, 2),
            "DR": round(self.dr, 2),
            "DF": round(self.df, 2),
            "CP": round(self.cp, 2),
            "CR": round(self.cr, 2),
            "CF": round(self.cf, 2),
            "WordAcc": round(self.word_accuracy, 2),
            "DiacriticRecall": round(self.diacritic_recall, 2),
            "ExactMatch": round(self.sentence_exact_match, 2),
            "SPR": round(self.style_preservation_rate, 2),
            "SPR_abbrev": round(self.spr_abbrev, 2),
            "SPR_english": round(self.spr_english, 2),
            "SPR_entity": round(self.spr_entity, 2),
            "OCR": round(self.over_correction_rate, 2),
            "HallucinationRate": round(self.hallucination_rate, 2),
            "total_tokens": self.total_tokens,
            "total_true_errors": self.total_true_errors,
            "total_flagged_errors": self.total_flagged_errors,
            "total_protected_tokens": self.total_protected_tokens,
        }


def evaluate_predictions(
    sources: List[str],
    targets: List[str],
    predictions: List[str],
    extra_protected_vocab: Optional[set[str]] = None,
) -> EvaluationReport:
    """Computes full VSEC + Nôm + LazyKeyboard selective preservation metrics."""
    assert len(sources) == len(targets) == len(predictions), "Mismatched list lengths!"

    total_tokens = 0
    matched_words = 0
    exact_sentences = 0
    hallucinated_sentences = 0

    true_errors = 0
    flagged_errors = 0
    tp_detect = 0
    tp_correct = 0

    clean_input_tokens = 0
    over_corrected_tokens = 0

    diacritic_target_tokens = 0
    diacritic_recalled_tokens = 0

    prot_totals = {"all": 0, "abbrev": 0, "english": 0, "entity": 0}
    prot_kept = {"all": 0, "abbrev": 0, "english": 0, "entity": 0}

    for src_raw, tgt_raw, pred_raw in zip(sources, targets, predictions):
        src = _norm(src_raw)
        tgt = _norm(tgt_raw)
        pred = _norm(pred_raw)

        if pred == tgt:
            exact_sentences += 1
        if is_sentence_hallucinated(src, pred):
            hallucinated_sentences += 1

        tgt_toks = tgt.split(" ") if tgt else []
        src_toks = src.split(" ") if src else []
        pred_toks = pred.split(" ") if pred else []

        if not tgt_toks:
            continue

        aligned_src = align_to_target(src_toks, tgt_toks)
        aligned_pred = align_to_target(pred_toks, tgt_toks)
        prot_mask = get_protected_mask(tgt_toks, extra_protected_vocab=extra_protected_vocab)

        for s_u, t_u, p_u, p_cat in zip(aligned_src, tgt_toks, aligned_pred, prot_mask):
            total_tokens += 1
            if p_u == t_u:
                matched_words += 1

            if has_vietnamese_diacritics(t_u):
                diacritic_target_tokens += 1
                if p_u == t_u:
                    diacritic_recalled_tokens += 1

            has_err = (s_u != t_u)
            is_flagged = (p_u != s_u)

            if has_err:
                true_errors += 1
            else:
                clean_input_tokens += 1
                if is_flagged:
                    over_corrected_tokens += 1

            if is_flagged:
                flagged_errors += 1

            if has_err and is_flagged:
                tp_detect += 1
                if p_u == t_u:
                    tp_correct += 1

            # Protected conversational style preservation (evaluated on clean protected spans)
            if not has_err and p_cat in ("abbrev", "english", "entity"):
                prot_totals["all"] += 1
                prot_totals[p_cat] += 1
                if p_u == t_u:
                    prot_kept["all"] += 1
                    prot_kept[p_cat] += 1

    def _pct(num: int, den: int, default: float = 100.0) -> float:
        return (100.0 * num / den) if den > 0 else default

    def _f1(p: float, r: float) -> float:
        return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    dp = _pct(tp_detect, flagged_errors, default=100.0 if true_errors == 0 else 0.0)
    dr = _pct(tp_detect, true_errors, default=100.0)
    df = _f1(dp, dr)

    cp = _pct(tp_correct, flagged_errors, default=100.0 if true_errors == 0 else 0.0)
    cr = _pct(tp_correct, true_errors, default=100.0)
    cf = _f1(cp, cr)

    n_sent = len(targets)
    return EvaluationReport(
        num_sentences=n_sent,
        dp=dp,
        dr=dr,
        df=df,
        cp=cp,
        cr=cr,
        cf=cf,
        word_accuracy=_pct(matched_words, total_tokens, default=100.0),
        diacritic_recall=_pct(diacritic_recalled_tokens, diacritic_target_tokens, default=100.0),
        sentence_exact_match=_pct(exact_sentences, n_sent, default=100.0),
        style_preservation_rate=_pct(prot_kept["all"], prot_totals["all"], default=100.0),
        spr_abbrev=_pct(prot_kept["abbrev"], prot_totals["abbrev"], default=100.0),
        spr_english=_pct(prot_kept["english"], prot_totals["english"], default=100.0),
        spr_entity=_pct(prot_kept["entity"], prot_totals["entity"], default=100.0),
        over_correction_rate=_pct(over_corrected_tokens, clean_input_tokens, default=0.0),
        hallucination_rate=_pct(hallucinated_sentences, n_sent, default=0.0),
        total_tokens=total_tokens,
        total_true_errors=true_errors,
        total_flagged_errors=flagged_errors,
        total_protected_tokens=prot_totals["all"],
    )
