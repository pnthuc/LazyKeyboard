"""Phase 2 Comprehensive Evaluation: RQ4 Factorial Ablation, 8-Phenomenon Breakdown,
Paired Bootstrap Significance Tests (B=1,000), and RQ5 Real-Time Multi-Backend Optimization.
"""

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

from lazykeyboard.fast_engine import benchmark_deployment_backends, generate_tight_seq2seq
from lazykeyboard.guardrail import apply_selective_guardrail
from lazykeyboard.inference import _generate_batch
from lazykeyboard.metrics import evaluate_predictions
from lazykeyboard.statistics import evaluate_phenomenon_breakdown, paired_bootstrap_test


USER_LIVE_PROBES = [
    {"noisy": "xin chao", "clean": "xin chào"},
    {"noisy": "xn xhao", "clean": "xin chào"},
    {"noisy": "m la ai", "clean": "m là ai"},
    {"noisy": "sao cha thay thay doi j", "clean": "sao chả thấy thay đổi j"},
    {"noisy": "co j hot hon bth a", "clean": "có j hot hơn bth à"},
    {"noisy": "đi hc ko", "clean": "đi hc ko"},
    {"noisy": "đi hco ko", "clean": "đi học ko"},
    {"noisy": "t ko đi hcọ dduowch đâu", "clean": "t ko đi học được đâu"},
    {"noisy": "t ko di dduocjw daud", "clean": "t ko đi được đâu"},
    {"noisy": "t ko đi hcoj dau", "clean": "t ko đi học đâu"},
    {"noisy": "đi học đi maf", "clean": "đi học đi mà"},
    {"noisy": "mafff", "clean": "mà"},
    {"noisy": "ưao", "clean": "wao"},
    {"noisy": "mai con` phair mêting", "clean": "mai còn phải meeting"},
    {"noisy": "t ko đi hcọ dduowch đâu, mai còn phải meeting nữa", "clean": "t ko đi học được đâu, mai còn phải meeting nữa"},
]


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def predict_model_on_list(
    model_path: str,
    arch_type: str,
    texts: List[str],
    extra_vocab: set[str],
    measure_bs1_probes: List[str] | None = None,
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
            model.config.decoder_start_token_id = tokenizer.bos_token_id or tokenizer.pad_token_id

    num_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    is_byt5 = "byt5" in model_path.lower() or model.config.vocab_size == 384

    hw_stats = None
    if measure_bs1_probes:
        for w in measure_bs1_probes[:3]:
            _ = _generate_batch(model, tokenizer, [w], arch_type, "", is_byt5, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        lats = []
        for s in measure_bs1_probes:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = _generate_batch(model, tokenizer, [s], arch_type, "", is_byt5, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
        vram_mb = round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else 0.0
        hw_stats = {
            "num_params_m": num_params_m,
            "latency_mean_ms": round(float(np.mean(lats)), 2),
            "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
            "peak_vram_mb": vram_mb,
        }

    eff_bs = 12 if (is_byt5 or arch_type == "causal") else 32
    raw_preds: List[str] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    tb0 = time.perf_counter()
    for i in range(0, len(texts), eff_bs):
        chunk = texts[i : i + eff_bs]
        if arch_type == "seq2seq" and not is_byt5:
            raw_preds.extend(generate_tight_seq2seq(model, tokenizer, chunk, device, extra_margin=8))
        else:
            raw_preds.extend(_generate_batch(model, tokenizer, chunk, arch_type, "", is_byt5, device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - tb0)

    grd_preds = [apply_selective_guardrail(s, p, extra_protected_vocab=extra_vocab) for s, p in zip(texts, raw_preds)]

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "raw_preds": raw_preds,
        "grd_preds": grd_preds,
        "throughput": round(len(texts) / dt, 2),
        "hw_stats": hw_stats,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    models_dir = root / "models"
    results_dir = root / "results"

    extra_vocab = set(json.loads((data_dir / "extra_protected_vocab.json").read_text(encoding="utf-8")))
    bench_v1 = json.loads((results_dir / "main_benchmark_results.json").read_text(encoding="utf-8"))

    suites_v1 = {
        "test_conv_mixed": load_jsonl(data_dir / "test_conv_mixed.jsonl"),
        "test_heavy_telex": load_jsonl(data_dir / "test_heavy_telex.jsonl"),
        "test_clean_preservation": load_jsonl(data_dir / "test_clean_preservation.jsonl"),
        "test_vsec_real": load_jsonl(data_dir / "test_vsec_real.jsonl"),
    }
    v2_rows = load_jsonl(data_dir / "test_realworld_v2.jsonl")
    v2_srcs = [r["noisy"] for r in v2_rows]
    v2_tgts = [r["clean"] for r in v2_rows]

    latency_probes = [
        r["noisy"] for r in suites_v1["test_conv_mixed"] if 10 <= len(r["noisy"].split()) <= 24
    ][:30]

    phase2_new_models = [
        {"key": "nom_small_lazykb_v2", "label": "LazyKB-v2-Small (Continual 132M, 6K)", "path": str(models_dir / "nom_small_lazykb_v2" / "merged"), "arch": "seq2seq"},
        {"key": "vit5_cold_v2", "label": "ViT5-base Cold-Start (LazyKB-v2, 6K)", "path": str(models_dir / "vit5_cold_v2" / "merged"), "arch": "seq2seq"},
        {"key": "nom_base_lazykb_v2", "label": "LazyKB-v2-Base (Continual 226M, 6K)", "path": str(models_dir / "nom_base_lazykb_v2" / "merged"), "arch": "seq2seq"},
        {"key": "lazykb_flagship_small_v3", "label": "LazyKB-Flagship-v3-Small (132M, 24K, r=64)", "path": str(models_dir / "lazykb_flagship_small_v3" / "merged"), "arch": "seq2seq"},
        {"key": "lazykb_flagship_base_v3", "label": "LazyKB-Flagship-v3-Base (226M, 24K, r=64)", "path": str(models_dir / "lazykb_flagship_base_v3" / "merged"), "arch": "seq2seq"},
    ]

    # 1. Evaluate the 3 new Phase 2 models on all 4 Phase 1 suites so all 10 models share exact tables!
    for m in phase2_new_models:
        k = m["key"]
        print(f"\n[EVAL V1 SUITES] {m['label']}...", flush=True)
        bench_v1[k] = {"label": m["label"], "arch": m["arch"], "suites": {}}
        hw_cached = None
        for s_idx, (s_name, rows) in enumerate(suites_v1.items()):
            srcs = [r["noisy"] for r in rows]
            tgts = [r["clean"] for r in rows]
            res = predict_model_on_list(
                m["path"], m["arch"], srcs, extra_vocab,
                measure_bs1_probes=latency_probes if s_idx == 0 else None,
            )
            if res["hw_stats"] is not None:
                hw_cached = res["hw_stats"]
            raw_rep = evaluate_predictions(srcs, tgts, res["raw_preds"], extra_protected_vocab=extra_vocab).to_dict()
            grd_rep = evaluate_predictions(srcs, tgts, res["grd_preds"], extra_protected_vocab=extra_vocab).to_dict()
            bench_v1[k]["suites"][s_name] = {
                "raw": raw_rep,
                "guarded": grd_rep,
                "hardware": {**hw_cached, "throughput_sent_per_sec": res["throughput"]},
            }
            print(
                f"  -> {s_name:24s} | Raw CF={raw_rep['CF']:6.2f}% SPR={raw_rep['SPR']:6.2f}% "
                f"| Guarded CF={grd_rep['CF']:6.2f}% SPR={grd_rep['SPR']:6.2f}% OCR={grd_rep['OCR']:5.2f}%",
                flush=True,
            )

    (results_dir / "main_benchmark_results_v2.json").write_text(
        json.dumps(bench_v1, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Export unified CSV across all 10 models
    csv_rows = []
    for k, entry in bench_v1.items():
        for s_name, s_val in entry["suites"].items():
            for variant in ("raw", "guarded"):
                csv_rows.append({
                    "model_key": k,
                    "model_label": entry["label"],
                    "suite": s_name,
                    "variant": variant,
                    **s_val[variant],
                    **s_val["hardware"],
                })
    pd.DataFrame(csv_rows).to_csv(results_dir / "main_benchmark_results_v2.csv", index=False, encoding="utf-8-sig")

    # 2. Evaluate all 9 models on `test_realworld_v2` (8-phenomenon breakdown + stored predictions for bootstrap!)
    all_v2_models = [
        {"key": "nom_small", "label": "Nôm-Small (Off-the-shelf 132M)", "path": "nrl-ai/vn-spell-correction-small", "arch": "seq2seq"},
        {"key": "nom_base", "label": "Nôm-Base (Off-the-shelf 226M)", "path": "nrl-ai/vn-spell-correction-base", "arch": "seq2seq"},
        {"key": "vit5_naive_vsec", "label": "ViT5-base (Naive VSEC)", "path": str(models_dir / "vit5_naive_vsec" / "merged"), "arch": "seq2seq"},
        {"key": "bartpho_lazykb", "label": "BARTpho-Cold (LazyKB-v1)", "path": str(models_dir / "bartpho_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "vit5_lazykb", "label": "ViT5-Cold (LazyKB-v1)", "path": str(models_dir / "vit5_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "byt5_lazykb", "label": "ByT5-small (LazyKB-v1)", "path": str(models_dir / "byt5_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "qwen25_lazykb", "label": "Qwen2.5-0.5B (LazyKB-v1)", "path": str(models_dir / "qwen25_lazykb" / "merged"), "arch": "causal"},
        {"key": "vit5_cold_v2", "label": "ViT5-Cold (LazyKB-v2, 6K)", "path": str(models_dir / "vit5_cold_v2" / "merged"), "arch": "seq2seq"},
        {"key": "nom_small_lazykb_v2", "label": "LazyKB-v2-Small (Continual 132M, 6K)", "path": str(models_dir / "nom_small_lazykb_v2" / "merged"), "arch": "seq2seq"},
        {"key": "nom_base_lazykb_v2", "label": "LazyKB-v2-Base (Continual 226M, 6K)", "path": str(models_dir / "nom_base_lazykb_v2" / "merged"), "arch": "seq2seq"},
        {"key": "lazykb_flagship_small_v3", "label": "LazyKB-Flagship-v3-Small (132M, 24K)", "path": str(models_dir / "lazykb_flagship_small_v3" / "merged"), "arch": "seq2seq"},
        {"key": "lazykb_flagship_base_v3", "label": "LazyKB-Flagship-v3-Base (226M, 24K)", "path": str(models_dir / "lazykb_flagship_base_v3" / "merged"), "arch": "seq2seq"},
    ]

    v2_eval_summary: Dict[str, Dict] = {}
    stored_v2_preds: Dict[str, List[str]] = {}
    live_probe_srcs = [p["noisy"] for p in USER_LIVE_PROBES]
    live_probe_comparison = [dict(p, outputs={}) for p in USER_LIVE_PROBES]

    for m in all_v2_models:
        k = m["key"]
        print(f"[EVAL REALWORLD-V2] {m['label']}...", flush=True)
        res = predict_model_on_list(m["path"], m["arch"], v2_srcs, extra_vocab)
        raw_metrics = evaluate_predictions(v2_srcs, v2_tgts, res["raw_preds"], extra_protected_vocab=extra_vocab).to_dict()
        grd_metrics = evaluate_predictions(v2_srcs, v2_tgts, res["grd_preds"], extra_protected_vocab=extra_vocab).to_dict()
        phenom_raw = evaluate_phenomenon_breakdown(v2_rows, res["raw_preds"])
        phenom_grd = evaluate_phenomenon_breakdown(v2_rows, res["grd_preds"])

        # Use guarded predictions as primary safe deployment predictions (or raw for unguarded comparison)
        stored_v2_preds[k] = res["raw_preds"]
        stored_v2_preds[f"{k}_grd"] = res["grd_preds"]

        v2_eval_summary[k] = {
            "label": m["label"],
            "raw": raw_metrics,
            "guarded": grd_metrics,
            "phenomena_raw": phenom_raw,
            "phenomena_guarded": phenom_grd,
        }
        print(
            f"  -> RealWorld-v2 | Raw CF={raw_metrics['CF']:6.2f}% SPR={raw_metrics['SPR']:6.2f}% "
            f"| Guarded CF={grd_metrics['CF']:6.2f}% SPR={grd_metrics['SPR']:6.2f}% "
            f"| RevIME-Eng={phenom_raw['6_Reverse_IME_English']['recall_pct']:5.1f}% "
            f"| LazyUnacc={phenom_raw['7_Lazy_Unaccented']['recall_pct']:5.1f}%",
            flush=True,
        )

        if k in (
            "nom_base", "vit5_lazykb", "qwen25_lazykb", "vit5_cold_v2",
            "nom_small_lazykb_v2", "nom_base_lazykb_v2",
            "lazykb_flagship_small_v3", "lazykb_flagship_base_v3",
        ):
            lp_res = predict_model_on_list(m["path"], m["arch"], live_probe_srcs, extra_vocab)
            for idx, (rp, gp) in enumerate(zip(lp_res["raw_preds"], lp_res["grd_preds"])):
                live_probe_comparison[idx]["outputs"][k] = {"raw": rp, "guarded": gp}

    (results_dir / "realworld_v2_results.json").write_text(
        json.dumps(v2_eval_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "live_user_probes_comparison.json").write_text(
        json.dumps(live_probe_comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Paired Bootstrap Significance Tests (B=1,000) on RealWorld-v2
    hypothesis_pairs = [
        ("H1a_FSMv1_vs_NaiveVSEC", "vit5_naive_vsec", "vit5_lazykb"),
        ("H1b_FSMv2_vs_FSMv1_ColdViT5", "vit5_lazykb", "vit5_cold_v2"),
        ("H4a_OrthographicPrior_Continual_vs_ColdViT5v2", "vit5_cold_v2", "nom_base_lazykb_v2"),
        ("H4b_ContinualBase_v2_vs_OffTheShelf_NomBase", "nom_base", "nom_base_lazykb_v2"),
        ("H4c_FlagshipV3_24K_vs_ContinualV2_6K", "nom_base_lazykb_v2", "lazykb_flagship_base_v3"),
        ("H4d_FlagshipV3_Base226M_vs_Qwen25_494M", "qwen25_lazykb", "lazykb_flagship_base_v3"),
        ("H4e_FlagshipV3_Small132M_vs_Qwen25_494M", "qwen25_lazykb", "lazykb_flagship_small_v3"),
    ]
    bootstrap_results = {}
    for h_name, base_k, sys_k in hypothesis_pairs:
        bootstrap_results[h_name] = {
            "raw": paired_bootstrap_test(
                v2_srcs, v2_tgts, stored_v2_preds[base_k], stored_v2_preds[sys_k], extra_vocab=extra_vocab
            ),
            "guarded": paired_bootstrap_test(
                v2_srcs, v2_tgts, stored_v2_preds[f"{base_k}_grd"], stored_v2_preds[f"{sys_k}_grd"], extra_vocab=extra_vocab
            ),
        }
        b_raw = bootstrap_results[h_name]["raw"]
        print(
            f"[BOOTSTRAP {h_name}] Delta CF = {b_raw['delta_cf']:+.2f}% {b_raw['delta_cf_ci95']} (p={b_raw['p_value_cf']:.4f}) | "
            f"Delta SPR = {b_raw['delta_spr']:+.2f}% (p={b_raw['p_value_spr']:.4f})",
            flush=True,
        )

    (results_dir / "bootstrap_significance_tests.json").write_text(
        json.dumps(bootstrap_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4. RQ5 Multi-Backend Real-Time Deployment Optimization (GPU SDPA + Gate vs CPU FP32 vs CPU INT8)
    clean_probes = [r["clean"] for r in suites_v1["test_clean_preservation"][:15]]
    mixed_stream = []
    for c_s, n_s in zip(clean_probes, latency_probes[:15]):
        mixed_stream.extend([c_s, n_s])

    rq5_opt = {}
    for m_key, m_dir in [
        ("lazykb_flagship_small_v3", str(models_dir / "lazykb_flagship_small_v3" / "merged")),
        ("lazykb_flagship_base_v3", str(models_dir / "lazykb_flagship_base_v3" / "merged")),
    ]:
        print(f"\n[RQ5 OPTIMIZATION BENCHMARK] {m_key}...", flush=True)
        rq5_opt[m_key] = benchmark_deployment_backends(
            m_dir, latency_probes, mixed_stream, extra_vocab=extra_vocab
        )
        print(json.dumps(rq5_opt[m_key], indent=2), flush=True)

    (results_dir / "rq5_deployment_optimization.json").write_text(
        json.dumps(rq5_opt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n[PHASE 2 EVALUATION & OPTIMIZATION COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
