"""Comprehensive Evaluation Suite for RQ1, RQ2, RQ3, Nôm Baselines, and Hardware Efficiency."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from lazykeyboard.inference import run_model_inference
from lazykeyboard.metrics import align_to_target, evaluate_predictions, is_sentence_hallucinated


DIAGNOSTIC_SHOWCASE = [
    {
        "tag": "Prompt Canonical Example",
        "noisy": "t ko đi hcọ dduowch đâu, mai còn phải meeting nữa",
        "clean": "t ko đi học được đâu, mai còn phải meeting nữa",
    },
    {
        "tag": "Heavy Telex + Entity Protection (TH, API)",
        "noisy": "bên công ty TH vuwaf update API mosiw treen server test rooif nha",
        "clean": "bên công ty TH vừa update API mới trên server test rồi nha",
    },
    {
        "tag": "Pre-IME Transpose + Code-Switching",
        "noisy": "chiều nay team mình nhơs kỉêm tra kỹ slied trươcs deadline nhé",
        "clean": "chiều nay team mình nhớ kiểm tra kỹ slide trước deadline nhé",
    },
    {
        "tag": "VNI Leak + Conversational Shorthand",
        "noisy": "t vs m ko d9i ho5c kịo đâiu, để tối call video ôn bài nha",
        "clean": "t vs m ko đi học kịp đâu, để tối call video ôn bài nha",
    },
    {
        "tag": "Pure Clean Conversational (Zero-Error Preservation Test)",
        "noisy": "sp dùng ok lắm nha shop, giao hàng siêu nhanh lun, mik đánh giá 5 sao",
        "clean": "sp dùng ok lắm nha shop, giao hàng siêu nhanh lun, mik đánh giá 5 sao",
    },
    {
        "tag": "Cascading Ambiguous Typos + VNU Entity",
        "noisy": "nhóm sinh viên VNU đang thwr nghieejm mô hìhn ngôn ngưx nhỏ trên GPU",
        "clean": "nhóm sinh viên VNU đang thử nghiệm mô hình ngôn ngữ nhỏ trên GPU",
    },
]


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_rq3_context_triplets(
    model_path: str,
    arch_type: str,
    rq3_rows: List[Dict],
    extra_vocab: set[str],
) -> Dict:
    """Evaluates exact recovery of 2 consecutive corrupted words under Isolated vs Local vs Full context."""
    iso_inputs = [r["focus_noisy"] for r in rq3_rows]
    loc_inputs = [r["local_noisy"] for r in rq3_rows]
    full_inputs = [r["full_noisy"] for r in rq3_rows]

    iso_res = run_model_inference(
        model_path, iso_inputs, arch_type=arch_type, batch_size=24,
        measure_single_sentence_latency=False, extra_protected_vocab=extra_vocab,
    )
    loc_res = run_model_inference(
        model_path, loc_inputs, arch_type=arch_type, batch_size=24,
        measure_single_sentence_latency=False, extra_protected_vocab=extra_vocab,
    )
    full_res = run_model_inference(
        model_path, full_inputs, arch_type=arch_type, batch_size=16,
        measure_single_sentence_latency=False, extra_protected_vocab=extra_vocab,
    )

    def _score_span_recovery(preds: List[str], mode: str) -> Dict[str, float]:
        correct_all = 0
        bucket_tot = {"low": 0, "medium": 0, "high": 0}
        bucket_hit = {"low": 0, "medium": 0, "high": 0}

        for row, pred in zip(rq3_rows, preds):
            target_span = row["focus_clean"]
            b = row["style_density_bucket"]
            bucket_tot[b] += 1

            if mode == "isolated":
                extracted = " ".join(pred.strip().split())
            elif mode == "local":
                ref_toks = row["local_clean"].split()
                aligned_p = align_to_target(pred.strip().split(), ref_toks)
                o1, o2 = row["local_span_offset"]
                extracted = " ".join(aligned_p[o1:o2])
            else:
                ref_toks = row["full_clean"].split()
                aligned_p = align_to_target(pred.strip().split(), ref_toks)
                s1, s2 = row["focus_span_indices"]
                extracted = " ".join(aligned_p[s1:s2])

            if extracted == target_span:
                correct_all += 1
                bucket_hit[b] += 1

        return {
            "overall_span_exact_acc": round(100.0 * correct_all / max(1, len(rq3_rows)), 2),
            "low_style_density_acc": round(100.0 * bucket_hit["low"] / max(1, bucket_tot["low"]), 2),
            "medium_style_density_acc": round(100.0 * bucket_hit["medium"] / max(1, bucket_tot["medium"]), 2),
            "high_style_density_acc": round(100.0 * bucket_hit["high"] / max(1, bucket_tot["high"]), 2),
        }

    # Also measure full-sentence metrics raw vs guarded across density buckets
    full_raw_eval = evaluate_predictions(
        full_inputs, [r["full_clean"] for r in rq3_rows], full_res.predictions, extra_protected_vocab=extra_vocab
    ).to_dict()
    full_guarded_eval = evaluate_predictions(
        full_inputs, [r["full_clean"] for r in rq3_rows], full_res.guarded_predictions, extra_protected_vocab=extra_vocab
    ).to_dict()

    return {
        "isolated_2word": _score_span_recovery(iso_res.predictions, "isolated"),
        "local_window_pm2": _score_span_recovery(loc_res.predictions, "local"),
        "full_sentence_raw": _score_span_recovery(full_res.predictions, "full"),
        "full_sentence_guarded": _score_span_recovery(full_res.guarded_predictions, "full"),
        "full_sentence_metrics_raw": full_raw_eval,
        "full_sentence_metrics_guarded": full_guarded_eval,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    models_dir = root / "models"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    extra_vocab = set(json.loads((data_dir / "extra_protected_vocab.json").read_text(encoding="utf-8")))

    model_registry = [
        {"key": "nom_small", "label": "Nôm-Small (BARTpho off-the-shelf)", "path": "nrl-ai/vn-spell-correction-small", "arch": "seq2seq"},
        {"key": "nom_base", "label": "Nôm-Base (ViT5 off-the-shelf)", "path": "nrl-ai/vn-spell-correction-base", "arch": "seq2seq"},
        {"key": "vit5_naive_vsec", "label": "ViT5-base (Naive VSEC Noise)", "path": str(models_dir / "vit5_naive_vsec" / "merged"), "arch": "seq2seq"},
        {"key": "bartpho_lazykb", "label": "BARTpho-syllable-base (LazyKB FSM)", "path": str(models_dir / "bartpho_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "vit5_lazykb", "label": "ViT5-base (LazyKB FSM)", "path": str(models_dir / "vit5_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "byt5_lazykb", "label": "ByT5-small (LazyKB FSM)", "path": str(models_dir / "byt5_lazykb" / "merged"), "arch": "seq2seq"},
        {"key": "qwen25_lazykb", "label": "Qwen2.5-0.5B-Instruct (LazyKB FSM)", "path": str(models_dir / "qwen25_lazykb" / "merged"), "arch": "causal"},
    ]

    suites = {
        "test_conv_mixed": load_jsonl(data_dir / "test_conv_mixed.jsonl"),
        "test_heavy_telex": load_jsonl(data_dir / "test_heavy_telex.jsonl"),
        "test_clean_preservation": load_jsonl(data_dir / "test_clean_preservation.jsonl"),
        "test_vsec_real": load_jsonl(data_dir / "test_vsec_real.jsonl"),
    }
    rq3_rows = load_jsonl(data_dir / "test_context_ablation.jsonl")

    all_benchmark: Dict[str, Dict] = {}
    flat_csv_rows: List[Dict] = []
    qualitative_outputs: List[Dict] = [dict(item, predictions={}) for item in DIAGNOSTIC_SHOWCASE]
    rq3_summary: Dict[str, Dict] = {}

    showcase_sources = [item["noisy"] for item in DIAGNOSTIC_SHOWCASE]

    for m in model_registry:
        m_key = m["key"]
        m_path = m["path"]
        if m_path.startswith(str(models_dir)) and not (Path(m_path) / "config.json").exists():
            print(f"[WARN] Skipping {m_key} — model not found at {m_path}")
            continue

        print(f"\n{'='*70}\n[EVAL] Benchmarking {m['label']}...\n{'='*70}")
        all_benchmark[m_key] = {"label": m["label"], "arch": m["arch"], "suites": {}}

        # 1. Qualitative showcase predictions
        show_res = run_model_inference(
            m_path, showcase_sources, arch_type=m["arch"], batch_size=8,
            measure_single_sentence_latency=False, extra_protected_vocab=extra_vocab,
        )
        for idx, (raw_p, guard_p) in enumerate(zip(show_res.predictions, show_res.guarded_predictions)):
            qualitative_outputs[idx]["predictions"][m_key] = {
                "raw": raw_p,
                "guarded": guard_p,
            }

        # 2. Evaluate across all 4 main test suites
        for s_idx, (suite_name, rows) in enumerate(suites.items()):
            srcs = [r["noisy"] for r in rows]
            tgts = [r["clean"] for r in rows]
            measure_lat = (suite_name == "test_conv_mixed")

            inf_res = run_model_inference(
                m_path,
                srcs,
                arch_type=m["arch"],
                batch_size=16,
                measure_single_sentence_latency=measure_lat,
                latency_sample_count=50,
                extra_protected_vocab=extra_vocab,
            )

            raw_rep = evaluate_predictions(srcs, tgts, inf_res.predictions, extra_protected_vocab=extra_vocab).to_dict()
            grd_rep = evaluate_predictions(srcs, tgts, inf_res.guarded_predictions, extra_protected_vocab=extra_vocab).to_dict()

            suite_entry = {
                "raw": raw_rep,
                "guarded": grd_rep,
                "hardware": {
                    "num_params_m": inf_res.num_parameters_m,
                    "latency_mean_ms": inf_res.latency_mean_ms,
                    "latency_p50_ms": inf_res.latency_p50_ms,
                    "latency_p95_ms": inf_res.latency_p95_ms,
                    "throughput_sent_per_sec": inf_res.throughput_sent_per_sec,
                    "peak_vram_mb": inf_res.peak_vram_mb,
                },
            }
            all_benchmark[m_key]["suites"][suite_name] = suite_entry

            print(
                f"  -> {suite_name:24s} | Raw CF={raw_rep['CF']:6.2f}% SPR={raw_rep['SPR']:6.2f}% OCR={raw_rep['OCR']:5.2f}% "
                f"| Guarded CF={grd_rep['CF']:6.2f}% SPR={grd_rep['SPR']:6.2f}% | P50={inf_res.latency_p50_ms:.1f}ms"
            )

            for variant, rep_d in [("raw", raw_rep), ("guarded", grd_rep)]:
                flat_csv_rows.append({
                    "model_key": m_key,
                    "model_label": m["label"],
                    "suite": suite_name,
                    "variant": variant,
                    **rep_d,
                    **suite_entry["hardware"],
                })

        # 3. Evaluate RQ3 Context Window & Style Density Ablation on key models
        if m_key in ("nom_base", "bartpho_lazykb", "vit5_lazykb", "byt5_lazykb", "qwen25_lazykb"):
            print(f"  -> Running RQ3 Context Triplets (900 inferences) for {m_key}...")
            rq3_summary[m_key] = evaluate_rq3_context_triplets(
                m_path, m["arch"], rq3_rows, extra_vocab=extra_vocab
            )
            print(
                f"     RQ3 Span Acc: Isolated={rq3_summary[m_key]['isolated_2word']['overall_span_exact_acc']:.2f}% "
                f"-> Local={rq3_summary[m_key]['local_window_pm2']['overall_span_exact_acc']:.2f}% "
                f"-> Full={rq3_summary[m_key]['full_sentence_raw']['overall_span_exact_acc']:.2f}%"
            )

        # Save incremental checkpoints after each model
        (results_dir / "main_benchmark_results.json").write_text(
            json.dumps(all_benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pd.DataFrame(flat_csv_rows).to_csv(results_dir / "main_benchmark_results.csv", index=False, encoding="utf-8-sig")
        (results_dir / "qualitative_cases.json").write_text(
            json.dumps(qualitative_outputs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (results_dir / "rq3_context_ablation_results.json").write_text(
            json.dumps(rq3_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("\n[ALL EVALUATIONS COMPLETE]")


if __name__ == "__main__":
    main()
