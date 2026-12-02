"""Statistical Significance Testing (Paired Bootstrap) & Phenomenon-Level Recall Analysis (RQ4/RQ5).

Implements vectorized Koehn (2004) / Berg-Kirkpatrick et al. (2012) paired bootstrap
resampling (B=1,000) for Correction F1 (CF) and Style Preservation Rate (SPR), plus
exact per-phenomenon recall breakdown on `test_realworld_v2.jsonl`.
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from lazykeyboard.metrics import align_to_target
from lazykeyboard.protected_spans import get_protected_mask


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.strip().split()))


def _sentence_sufficient_stats(
    sources: List[str],
    targets: List[str],
    predictions: List[str],
    extra_vocab: Optional[Set[str]] = None,
) -> np.ndarray:
    """Computes per-sentence counts [tp_cor, true_err, flag_err, prot_kept, prot_tot] of shape (N, 5)."""
    n = len(targets)
    mat = np.zeros((n, 5), dtype=np.float64)

    for i, (sr, tr, pr) in enumerate(zip(sources, targets, predictions)):
        src = _norm(sr)
        tgt = _norm(tr)
        pred = _norm(pr)
        t_toks = tgt.split(" ") if tgt else []
        if not t_toks:
            continue
        s_aligned = align_to_target(src.split(" ") if src else [], t_toks)
        p_aligned = align_to_target(pred.split(" ") if pred else [], t_toks)
        p_mask = get_protected_mask(t_toks, extra_protected_vocab=extra_vocab)

        tp_c = 0
        t_err = 0
        f_err = 0
        pk = 0
        pt = 0
        for s_u, t_u, p_u, cat in zip(s_aligned, t_toks, p_aligned, p_mask):
            has_e = s_u != t_u
            is_f = p_u != s_u
            if has_e:
                t_err += 1
            if is_f:
                f_err += 1
            if has_e and is_f and p_u == t_u:
                tp_c += 1
            if not has_e and cat in ("abbrev", "english", "entity"):
                pt += 1
                if p_u == t_u:
                    pk += 1
        mat[i] = [tp_c, t_err, f_err, pk, pt]

    return mat


def _compute_cf_spr_from_sums(sums: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized CF (%) and SPR (%) from array of shape (B, 5)."""
    tp_c = sums[:, 0]
    t_err = sums[:, 1]
    f_err = sums[:, 2]
    pk = sums[:, 3]
    pt = sums[:, 4]

    cp = np.where(f_err > 0, 100.0 * tp_c / np.maximum(1.0, f_err), 0.0)
    cr = np.where(t_err > 0, 100.0 * tp_c / np.maximum(1.0, t_err), 100.0)
    cf = np.where((cp + cr) > 0, 2.0 * cp * cr / np.maximum(1e-9, cp + cr), 0.0)
    spr = np.where(pt > 0, 100.0 * pk / np.maximum(1.0, pt), 100.0)
    return cf, spr


def paired_bootstrap_test(
    sources: List[str],
    targets: List[str],
    preds_baseline: List[str],
    preds_system: List[str],
    extra_vocab: Optional[Set[str]] = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, float | List[float]]:
    """Runs B=1,000 paired bootstrap resamples comparing `preds_system` vs. `preds_baseline`."""
    mat_a = _sentence_sufficient_stats(sources, targets, preds_baseline, extra_vocab=extra_vocab)
    mat_b = _sentence_sufficient_stats(sources, targets, preds_system, extra_vocab=extra_vocab)

    n = len(targets)
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(n_boot, n))

    sums_a = mat_a[boot_indices].sum(axis=1)  # (B, 5)
    sums_b = mat_b[boot_indices].sum(axis=1)  # (B, 5)

    cf_a, spr_a = _compute_cf_spr_from_sums(sums_a)
    cf_b, spr_b = _compute_cf_spr_from_sums(sums_b)

    delta_cf = cf_b - cf_a
    delta_spr = spr_b - spr_a

    # Two-sided paired bootstrap p-value
    p_cf = float(2.0 * min(np.mean(delta_cf <= 0.0), np.mean(delta_cf >= 0.0)))
    p_spr = float(2.0 * min(np.mean(delta_spr <= 0.0), np.mean(delta_spr >= 0.0)))

    return {
        "baseline_cf_mean": round(float(np.mean(cf_a)), 2),
        "baseline_cf_ci95": [round(float(np.percentile(cf_a, 2.5)), 2), round(float(np.percentile(cf_a, 97.5)), 2)],
        "system_cf_mean": round(float(np.mean(cf_b)), 2),
        "system_cf_ci95": [round(float(np.percentile(cf_b, 2.5)), 2), round(float(np.percentile(cf_b, 97.5)), 2)],
        "delta_cf": round(float(np.mean(delta_cf)), 2),
        "delta_cf_ci95": [round(float(np.percentile(delta_cf, 2.5)), 2), round(float(np.percentile(delta_cf, 97.5)), 2)],
        "p_value_cf": round(min(1.0, p_cf), 4),
        "delta_spr": round(float(np.mean(delta_spr)), 2),
        "delta_spr_ci95": [round(float(np.percentile(delta_spr, 2.5)), 2), round(float(np.percentile(delta_spr, 97.5)), 2)],
        "p_value_spr": round(min(1.0, p_spr), 4),
    }


PHENOMENON_GROUP_MAP = {
    "pre_ime_transpose": "1_PreIME_Swap",
    "broken_telex_qwerty": "2_Broken_Telex_QWERTY",
    "raw_telex_leak": "3_Raw_Telex_VNI",
    "double_key_cancel": "3_Raw_Telex_VNI",
    "delayed_free_modifier": "4_Delayed_Modifier",
    "expressive_key_repeat": "5_Expressive_Repeat",
    "reverse_ime_english": "6_Reverse_IME_English",
    "lazy_unaccented_clause": "7_Lazy_Unaccented",
    "qwerty_key_slip": "8_QWERTY_Char_Slip",
    "diacritic_drop_shift": "8_QWERTY_Char_Slip",
    "char_omit_or_dup": "8_QWERTY_Char_Slip",
}


def evaluate_phenomenon_breakdown(
    v2_rows: List[Dict],
    predictions: List[str],
) -> Dict[str, Dict[str, float | int]]:
    """Computes exact token recovery recall stratified by the 8 v2 error phenomena."""
    totals: Dict[str, int] = defaultdict(int)
    hits: Dict[str, int] = defaultdict(int)

    for row, pred_raw in zip(v2_rows, predictions):
        clean_toks = _norm(row["clean"]).split(" ")
        pred_toks = _norm(pred_raw).split(" ") if _norm(pred_raw) else []
        aligned_pred = align_to_target(pred_toks, clean_toks)

        for ann in row.get("annotations", []):
            t_idx = ann["token_idx"]
            if t_idx >= len(clean_toks):
                continue
            grp = PHENOMENON_GROUP_MAP.get(ann["phenomenon"], "8_QWERTY_Char_Slip")
            totals[grp] += 1
            if aligned_pred[t_idx] == ann["clean_token"]:
                hits[grp] += 1

    out: Dict[str, Dict[str, float | int]] = {}
    for grp in sorted(set(PHENOMENON_GROUP_MAP.values())):
        tot = totals[grp]
        h = hits[grp]
        rec = (100.0 * h / tot) if tot > 0 else 0.0
        out[grp] = {
            "total": tot,
            "recovered": h,
            "recall_pct": round(rec, 2),
        }
    return out
