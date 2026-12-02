"""Unit tests for the strict Selective Post-Decoding Guardrail."""

from lazykeyboard.guardrail import apply_selective_guardrail, is_strict_protected_token


def test_guardrail_does_not_block_telex_or_vni_corrections():
    assert not is_strict_protected_token("dduowch", token_index=4)
    assert not is_strict_protected_token("hcọ", token_index=3)
    assert not is_strict_protected_token("d9i", token_index=3)
    assert not is_strict_protected_token("ho5c", token_index=4)

    src = "t ko đi hcọ dduowch đâu, mai còn phải meeting nữa"
    raw_pred = "tôi không đi học được đâu, mai còn phải mít nữa"
    # Same token count example:
    raw_pred_1to1 = "ta không đi học được đâu, mai còn phải họp nữa"
    guarded = apply_selective_guardrail(src, raw_pred_1to1)
    assert guarded == "t ko đi học được đâu, mai còn phải meeting nữa"
