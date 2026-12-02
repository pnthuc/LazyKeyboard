"""Unit tests for VSEC, Nôm, and LazyKeyboard Selective Preservation metrics."""

from lazykeyboard.metrics import evaluate_predictions


def test_perfect_selective_correction():
    src = ["t ko đi hcọ dduowch đâu, mai còn phải meeting nữa"]
    tgt = ["t ko đi học được đâu, mai còn phải meeting nữa"]
    pred = ["t ko đi học được đâu, mai còn phải meeting nữa"]

    rep = evaluate_predictions(src, tgt, pred)
    assert rep.dp == 100.0
    assert rep.dr == 100.0
    assert rep.cf == 100.0
    assert rep.style_preservation_rate == 100.0
    assert rep.over_correction_rate == 0.0
    assert rep.hallucination_rate == 0.0
    assert rep.sentence_exact_match == 100.0


def test_over_correcting_formalizer_penalized():
    src = ["t ko đi hcọ dduowch đâu, mai còn phải meeting nữa"]
    tgt = ["t ko đi học được đâu, mai còn phải meeting nữa"]
    # Formalizer expands 't' -> 'tôi', 'ko' -> 'không', and Vietnamese-ifies 'meeting' -> 'mít tinh'
    pred = ["tôi không đi học được đâu, mai còn phải mít tinh nữa"]

    rep = evaluate_predictions(src, tgt, pred)
    assert rep.dr == 100.0  # Found both true typos ('hcọ', 'dduowch')
    assert rep.cr == 100.0  # Fixed both true typos
    assert rep.dp < 50.0    # Flagged 5 tokens (or spans) when only 2 were errors!
    assert rep.style_preservation_rate == 0.0
    assert rep.over_correction_rate > 0.0


def test_hallucination_detection():
    src = ["t ko đi hcọ dduowch"]
    tgt = ["t ko đi học được"]
    pred = ["t ko đi học được vì trời mưa rất to hôm nay ở Hà Nội"]

    rep = evaluate_predictions(src, tgt, pred)
    assert rep.hallucination_rate == 100.0
