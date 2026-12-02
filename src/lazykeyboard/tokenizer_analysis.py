"""Intrinsic Tokenizer Fragmentation Analysis for RQ2.

Quantifies Subword Fertility (tokens per whitespace word) and Relative Sequence
Inflation across clean Vietnamese vs. progressively severe Telex/QWERTY noise regimes
for BARTpho-syllable, ViT5-base, Qwen2.5-0.5B, and ByT5-small.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer

from lazykeyboard.noise_generator import LazyKeyboardNoiseGenerator


CANDIDATE_TOKENIZERS: Dict[str, str] = {
    "BARTpho-syllable": "vinai/bartpho-syllable",
    "ViT5-base": "VietAI/vit5-base",
    "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "ByT5-small": "google/byt5-small",
}


def compute_fertility(tokenizer, sentences: List[str]) -> Dict[str, float]:
    """Computes average tokens/word (fertility), tokens/sentence, and chars/token."""
    total_words = 0
    total_tokens = 0
    total_chars = 0

    for s in sentences:
        words = s.strip().split()
        if not words:
            continue
        ids = tokenizer.encode(s, add_special_tokens=False)
        total_words += len(words)
        total_tokens += len(ids)
        total_chars += len(s)

    fertility = total_tokens / max(1, total_words)
    avg_seq_len = total_tokens / max(1, len(sentences))
    chars_per_tok = total_chars / max(1, total_tokens)
    return {
        "fertility_tokens_per_word": round(fertility, 3),
        "avg_tokens_per_sentence": round(avg_seq_len, 2),
        "chars_per_token": round(chars_per_tok, 3),
    }


def run_tokenizer_fragmentation_study(
    clean_sentences: List[str],
    output_json_path: Path,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Runs the RQ2 Tokenizer Fragmentation benchmark across 4 noise regimes."""
    gen_diacritic = LazyKeyboardNoiseGenerator(seed=101)
    gen_qwerty_swap = LazyKeyboardNoiseGenerator(seed=202)
    gen_heavy_telex = LazyKeyboardNoiseGenerator(seed=303)

    regimes: Dict[str, List[str]] = {
        "1_clean": clean_sentences,
        "2_diacritic_drop": [],
        "3_pre_ime_swap_qwerty": [],
        "4_heavy_telex_deformity": [],
    }

    for s in clean_sentences:
        # Regime 2: Diacritic drop/shift on ~50% of words
        toks = s.split()
        r2 = [
            gen_diacritic.corrupt_syllable(w, force_mechanism="diacritic_drop_shift")[0]
            if w.isalpha() and len(w) >= 2 else w
            for w in toks
        ]
        regimes["2_diacritic_drop"].append(" ".join(r2))

        # Regime 3: Pre-IME transpose / QWERTY slip (e.g. 'học' -> 'hcọ')
        r3 = [
            gen_qwerty_swap.corrupt_syllable(w, force_mechanism="pre_ime_transpose")[0]
            if w.isalpha() and len(w) >= 2 else w
            for w in toks
        ]
        regimes["3_pre_ime_swap_qwerty"].append(" ".join(r3))

        # Regime 4: Broken Telex + QWERTY slip (e.g. 'được' -> 'dduowch')
        r4 = [
            gen_heavy_telex.corrupt_syllable(w, force_mechanism="broken_telex_qwerty")[0]
            if w.isalpha() and len(w) >= 2 else w
            for w in toks
        ]
        regimes["4_heavy_telex_deformity"].append(" ".join(r4))

    example_probe = "t ko đi hcọ dduowch đâu, mai còn phải meeting nữa"
    results: Dict[str, Dict] = {"models": {}, "example_probe": {"sentence": example_probe, "splits": {}}}

    for label, hf_id in CANDIDATE_TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(hf_id)
        model_res: Dict[str, Dict[str, float]] = {}
        base_fert = None
        for reg_name, sents in regimes.items():
            stats = compute_fertility(tok, sents)
            if base_fert is None:
                base_fert = stats["fertility_tokens_per_word"]
            stats["relative_inflation_vs_clean"] = round(
                stats["fertility_tokens_per_word"] / max(1e-6, base_fert), 3
            )
            model_res[reg_name] = stats

        results["models"][label] = model_res
        # Also record exact token decomposition on the prompt's canonical example!
        probe_ids = tok.encode(example_probe, add_special_tokens=False)
        if label == "ByT5-small":
            probe_pieces = [chr(i - 3) if 3 <= i < 259 else f"<{i}>" for i in probe_ids[:40]]
        else:
            probe_pieces = [tok.decode([i]) for i in probe_ids]
        results["example_probe"]["splits"][label] = {
            "num_tokens": len(probe_ids),
            "pieces_preview": probe_pieces[:35],
        }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results
