"""Unit tests for Paired Bootstrap Significance Testing, Phenomenon Breakdown, and Fast-Path Gate."""

from lazykeyboard.fast_engine import is_obviously_clean_sentence
from lazykeyboard.statistics import evaluate_phenomenon_breakdown, paired_bootstrap_test


def test_paired_bootstrap_detects_improvement():
    src = ["t ko đi hcọ dduowch", "mai còn phair mêting", "xin chao mn"] * 20
    tgt = ["t ko đi học được", "mai còn phải meeting", "xin chào mn"] * 20
    pred_weak = ["t ko đi học dduowch", "mai còn phải mêting", "xin chao mn"] * 20
    pred_strong = ["t ko đi học được", "mai còn phải meeting", "xin chào mn"] * 20

    res = paired_bootstrap_test(src, tgt, pred_weak, pred_strong, n_boot=200, seed=42)
    assert res["delta_cf"] > 30.0
    assert res["p_value_cf"] == 0.0


def test_phenomenon_breakdown_recall():
    rows = [
        {
            "noisy": "mai con` phair mêting",
            "clean": "mai còn phải meeting",
            "annotations": [
                {"token_idx": 1, "noisy_token": "con`", "clean_token": "còn", "phenomenon": "delayed_free_modifier"},
                {"token_idx": 2, "noisy_token": "phair", "clean_token": "phải", "phenomenon": "raw_telex_leak"},
                {"token_idx": 3, "noisy_token": "mêting", "clean_token": "meeting", "phenomenon": "reverse_ime_english"},
            ],
        }
    ]
    preds = ["mai còn phải meeting"]
    bd = evaluate_phenomenon_breakdown(rows, preds)
    assert bd["4_Delayed_Modifier"]["recall_pct"] == 100.0
    assert bd["3_Raw_Telex_VNI"]["recall_pct"] == 100.0
    assert bd["6_Reverse_IME_English"]["recall_pct"] == 100.0


def test_fast_path_gate_conservative():
    # Clean accented Vietnamese + protected words -> True (safe to skip neural pass)
    assert is_obviously_clean_sentence("t ko đi học được đâu, mai còn phải meeting nữa")
    # Unaccented lazy Vietnamese -> False (MUST go to neural model!)
    assert not is_obviously_clean_sentence("xin chao")
    assert not is_obviously_clean_sentence("m la ai")
    # Broken Telex -> False (MUST go to neural model!)
    assert not is_obviously_clean_sentence("t ko đi hcọ dduowch đâu")
