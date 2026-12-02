"""Unit tests for the Surgical Keystroke-Space Plausibility Guardrail."""

from lazykeyboard.keystroke_guard import apply_keystroke_guardrail, token_edit_plausibility


def test_plausibility_accepts_all_valid_ime_and_qwerty_phenomena():
    assert token_edit_plausibility("hcọ", "học") >= 0.80
    assert token_edit_plausibility("dduowch", "được") >= 0.80
    assert token_edit_plausibility("dduocjw", "được") >= 0.70
    assert token_edit_plausibility("daud", "đâu") >= 0.90
    assert token_edit_plausibility("mafff", "mà") == 1.0
    assert token_edit_plausibility("con`", "còn") == 1.0
    assert token_edit_plausibility("mêting", "meeting") == 1.0
    assert token_edit_plausibility("ưao", "wao") == 1.0
    assert token_edit_plausibility("rêviư", "review") == 1.0
    assert token_edit_plausibility("xn", "xin") >= 0.65
    assert token_edit_plausibility("xhao", "chào") >= 0.80
    assert token_edit_plausibility("d9i", "đi") == 1.0
    assert token_edit_plausibility("ho5c", "học") >= 0.80
    assert token_edit_plausibility("sanh", "xanh") >= 0.70


def test_plausibility_rejects_semantic_hallucinations():
    assert token_edit_plausibility("dduocjw", "chuyển") < 0.45
    assert token_edit_plausibility("update", "Thiếu") < 0.45
    assert token_edit_plausibility("thwr", "nghiên") < 0.45
    assert token_edit_plausibility("slied", "sướt") < 0.45


def test_surgical_per_token_guard_preserves_good_fixes_while_blocking_single_hallucination():
    src = "bên công ty TH vuwaf update API mosiw treen server test rooif nha"
    # Suppose model fixed 'vuwaf'->'vừa', 'mosiw'->'mới', 'treen'->'trên' accurately,
    # tried to over-correct 'nha'->'nhà', and hallucinated 'rooif'->'thử':
    raw_pred = "bên công ty TH vừa update API mới trên server test thử nhà"
    guarded = apply_keystroke_guardrail(src, raw_pred)
    # Keeps 'vừa', 'mới', 'trên' AND locks 'nha' AND reverts ONLY hallucinated 'thử'->'rooif'!
    assert guarded == "bên công ty TH vừa update API mới trên server test rooif nha"


def test_unambiguous_reverse_ime_loanword_bijection():
    assert apply_keystroke_guardrail("mai con` phair mêting", "mai còn phải mêting") == "mai còn phải meeting"
    assert apply_keystroke_guardrail("gửi fêdback trên gôgle", "gửi fêdback trên gôgle") == "gửi feedback trên google"

