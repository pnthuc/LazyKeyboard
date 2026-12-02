"""Refreshes post-decoding Guardrail metrics (with fixed strict guardrail) and uniform bs=1 GPU Latency/VRAM."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from lazykeyboard.guardrail import apply_selective_guardrail
from lazykeyboard.inference import _generate_batch
from lazykeyboard.metrics import align_to_target, evaluate_predictions
from scripts.evaluate_all import DIAGNOSTIC_SHOWCASE, load_jsonl


def run_fast_suite_and_latency(
    model_path: str,
    arch_type: str,
    suites: Dict[str, List[Dict]],
    rq3_rows: List[Dict],
    latency_probes: List[str],
    extra_vocab: set[str],
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tok_kwargs = {"fix_mistral_regex": True} if "qwen" in model_path.lower() else {}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    if arch_type == "causal":
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device).eval()
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, dtype=dtype).to(device).eval()
        if getattr(model.config, "decoder_start_token_id", None) is None:
            model.config.decoder_start_token_id = (
                tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.pad_token_id
            )

    num_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    is_byt5 = "byt5" in model_path.lower() or model.config.vocab_size == 384

    # 1. Uniform single-sentence interactive latency (bs=1) on identical 30 conversational sentences
    for w in latency_probes[:3]:
        _ = _generate_batch(model, tokenizer, [w], arch_type, "", is_byt5, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    lat_ms: List[float] = []
    for s in latency_probes:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = _generate_batch(model, tokenizer, [s], arch_type, "", is_byt5, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    bs1_vram_mb = round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else 0.0

    # 2. Qualitative showcase
    show_srcs = [x["noisy"] for x in DIAGNOSTIC_SHOWCASE]
    show_raw = _generate_batch(model, tokenizer, show_srcs, arch_type, "", is_byt5, device)
    show_grd = [apply_selective_guardrail(s, p, extra_protected_vocab=extra_vocab) for s, p in zip(show_srcs, show_raw)]

    # 3. Batched suite evaluation
    eff_bs = 12 if (is_byt5 or arch_type == "causal") else 32
    suite_results: Dict[str, Dict] = {}

    for s_name, rows in suites.items():
        srcs = [r["noisy"] for r in rows]
        tgts = [r["clean"] for r in rows]
        preds: List[str] = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        tb0 = time.perf_counter()
        for i in range(0, len(srcs), eff_bs):
            preds.extend(_generate_batch(model, tokenizer, srcs[i : i + eff_bs], arch_type, "", is_byt5, device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_b = max(1e-6, time.perf_counter() - tb0)
        grd = [apply_selective_guardrail(s, p, extra_protected_vocab=extra_vocab) for s, p in zip(srcs, preds)]

        raw_rep = evaluate_predictions(srcs, tgts, preds, extra_protected_vocab=extra_vocab).to_dict()
        grd_rep = evaluate_predictions(srcs, tgts, grd, extra_protected_vocab=extra_vocab).to_dict()

        suite_results[s_name] = {
            "raw": raw_rep,
            "guarded": grd_rep,
            "hardware": {
                "num_params_m": num_params_m,
                "latency_mean_ms": round(float(np.mean(lat_ms)), 2),
                "latency_p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
                "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
                "throughput_sent_per_sec": round(len(srcs) / dt_b, 2),
                "peak_vram_mb": bs1_vram_mb,
            },
        }

    # 4. Refresh RQ3 full-sentence guarded metrics if applicable
    rq3_full_patch = None
    if rq3_rows:
        f_srcs = [r["full_noisy"] for r in rq3_rows]
        f_tgts = [r["full_clean"] for r in rq3_rows]
        f_preds: List[str] = []
        for i in range(0, len(f_srcs), eff_bs):
            f_preds.extend(_generate_batch(model, tokenizer, f_srcs[i : i + eff_bs], arch_type, "", is_byt5, device))
        f_grd = [apply_selective_guardrail(s, p, extra_protected_vocab=extra_vocab) for s, p in zip(f_srcs, f_preds)]

        # Score span recovery on guarded
        correct_all = 0
        b_tot = {"low": 0, "medium": 0, "high": 0}
        b_hit = {"low": 0, "medium": 0, "high": 0}
        for row, pred in zip(rq3_rows, f_grd):
            b = row["style_density_bucket"]
            b_tot[b] += 1
            ref_toks = row["full_clean"].split()
            aligned_p = align_to_target(pred.strip().split(), ref_toks)
            s1, s2 = row["focus_span_indices"]
            if " ".join(aligned_p[s1:s2]) == row["focus_clean"]:
                correct_all += 1
                b_hit[b] += 1

        rq3_full_patch = {
            "full_sentence_guarded": {
                "overall_span_exact_acc": round(100.0 * correct_all / len(rq3_rows), 2),
                "low_style_density_acc": round(100.0 * b_hit["low"] / max(1, b_tot["low"]), 2),
                "medium_style_density_acc": round(100.0 * b_hit["medium"] / max(1, b_tot["medium"]), 2),
                "high_style_density_acc": round(100.0 * b_hit["high"] / max(1, b_tot["high"]), 2),
            },
            "full_sentence_metrics_raw": evaluate_predictions(f_srcs, f_tgts, f_preds, extra_protected_vocab=extra_vocab).to_dict(),
            "full_sentence_metrics_guarded": evaluate_predictions(f_srcs, f_tgts, f_grd, extra_protected_vocab=extra_vocab).to_dict(),
        }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "suites": suite_results,
        "showcase": list(zip(show_raw, show_grd)),
        "rq3_patch": rq3_full_patch,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    models_dir = root / "models"
    results_dir = root / "results"

    extra_vocab = set(json.loads((data_dir / "extra_protected_vocab.json").read_text(encoding="utf-8")))
    suites = {
        "test_conv_mixed": load_jsonl(data_dir / "test_conv_mixed.jsonl"),
        "test_heavy_telex": load_jsonl(data_dir / "test_heavy_telex.jsonl"),
        "test_clean_preservation": load_jsonl(data_dir / "test_clean_preservation.jsonl"),
        "test_vsec_real": load_jsonl(data_dir / "test_vsec_real.jsonl"),
    }
    rq3_rows = load_jsonl(data_dir / "test_context_ablation.jsonl")
    rq3_existing = json.loads((results_dir / "rq3_context_ablation_results.json").read_text(encoding="utf-8"))

    # Select 30 standard-length (10..24 words) conversational sentences for clean latency comparison
    latency_probes = [
        r["noisy"] for r in suites["test_conv_mixed"] if 10 <= len(r["noisy"].split()) <= 24
    ][:30]

    model_registry = [
        {"key": "nom_small", "label": "Nôm-Small (BARTpho off-the-shelf)", "path": "nrl-ai/vn-spell-correction-small", "arch": "seq2seq"},
        {"key": "nom_base", "label": "Nôm-Base (ViT5 off-the-shelf)", "path": "nrl-ai/vn-spell-correction-base", "arch": "seq2seq"},
        {"key": "vit5_naive_vsec", "label": "ViT5-base (Naive VSEC Noise)", "path": str(models_dir / "vit5_naive_vsec" / "merged"), "arch": "seq2seq"},
        {"key": "bartpho_lazykb", "label": "BARTpho-syllable-base (LazyKB FSM)", "path": str(models_dir / "bartpho_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "vit5_lazykb", "label": "ViT5-base (LazyKB FSM)", "path": str(models_dir / "vit5_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "byt5_lazykb", "label": "ByT5-small (LazyKB FSM)", "path": str(models_dir / "byt5_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "qwen25_lazykb", "label": "Qwen2.5-0.5B-Instruct (LazyKB FSM)", "path": str(models_dir / "qwen25_lazykb" / "merged"), "arch": "causal"},
    ]

    all_benchmark: Dict[str, Dict] = {}
    flat_csv: List[Dict] = []
    qualitative = [dict(item, predictions={}) for item in DIAGNOSTIC_SHOWCASE]

    for m in model_registry:
        k = m["key"]
        need_rq3 = k in rq3_existing
        print(f"[REFRESH] {m['label']}...", flush=True)
        out = run_fast_suite_and_latency(
            m["path"], m["arch"], suites, rq3_rows if need_rq3 else [], latency_probes, extra_vocab
        )
        all_benchmark[k] = {"label": m["label"], "arch": m["arch"], "suites": out["suites"]}

        hw = out["suites"]["test_conv_mixed"]["hardware"]
        cm_r = out["suites"]["test_conv_mixed"]["raw"]
        cm_g = out["suites"]["test_conv_mixed"]["guarded"]
        print(
            f"  Conv-Mixed: Raw CF={cm_r['CF']:.2f}% SPR={cm_r['SPR']:.2f}% -> Guarded CF={cm_g['CF']:.2f}% SPR={cm_g['SPR']:.2f}% OCR={cm_g['OCR']:.2f}% "
            f"| P50={hw['latency_p50_ms']:.1f}ms | VRAM={hw['peak_vram_mb']:.0f}MB",
            flush=True,
        )

        for idx, (rp, gp) in enumerate(out["showcase"]):
            qualitative[idx]["predictions"][k] = {"raw": rp, "guarded": gp}

        for s_name, s_entry in out["suites"].items():
            for variant, rep_d in [("raw", s_entry["raw"]), ("guarded", s_entry["guarded"])]:
                flat_csv.append({
                    "model_key": k,
                    "model_label": m["label"],
                    "suite": s_name,
                    "variant": variant,
                    **rep_d,
                    **s_entry["hardware"],
                })

        if need_rq3 and out["rq3_patch"]:
            rq3_existing[k].update(out["rq3_patch"])

    (results_dir / "main_benchmark_results.json").write_text(
        json.dumps(all_benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(flat_csv).to_csv(results_dir / "main_benchmark_results.csv", index=False, encoding="utf-8-sig")
    (results_dir / "qualitative_cases.json").write_text(
        json.dumps(qualitative, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "rq3_context_ablation_results.json").write_text(
        json.dumps(rq3_existing, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[REFRESH COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
