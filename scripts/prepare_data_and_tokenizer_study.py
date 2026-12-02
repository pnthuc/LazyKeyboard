"""Builds all LazyKeyboard experimental datasets and runs the RQ2 Tokenizer Fragmentation study."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from lazykeyboard.dataset_builder import build_all_datasets
from lazykeyboard.tokenizer_analysis import run_tokenizer_fragmentation_study


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    results_dir = root / "results"

    print("[1/2] Building LazyKeyboard datasets from ViLexNorm + Code-Switching + VSEC...")
    summary = build_all_datasets(data_dir, seed=42)
    print("Dataset Summary:", json.dumps(summary, indent=2))

    # Load 500 clean conversational sentences from test splits for Tokenizer Fragmentation Study
    clean_sample = []
    with (data_dir / "test_conv_mixed.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            clean_sample.append(json.loads(line)["clean"])
    with (data_dir / "test_heavy_telex.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            clean_sample.append(json.loads(line)["clean"])
    clean_sample = clean_sample[:500]

    print("[2/2] Running RQ2 Tokenizer Fragmentation Study across 4 architectures...")
    frag_res = run_tokenizer_fragmentation_study(
        clean_sample, results_dir / "tokenizer_fragmentation.json"
    )
    print("Tokenizer Fragmentation Summary:")
    for model_name, regimes in frag_res["models"].items():
        c_f = regimes["1_clean"]["fertility_tokens_per_word"]
        h_f = regimes["4_heavy_telex_deformity"]["fertility_tokens_per_word"]
        infl = regimes["4_heavy_telex_deformity"]["relative_inflation_vs_clean"]
        print(f"  {model_name:18s} | Clean: {c_f:.3f} tok/w | Heavy Telex: {h_f:.3f} tok/w | Inflation: {infl:.2f}x")


if __name__ == "__main__":
    main()
