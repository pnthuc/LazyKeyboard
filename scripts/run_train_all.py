"""Sequentially fine-tunes all 5 experimental SLM configurations for RQ1, RQ2, and RQ3."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lazykeyboard.trainer import TrainJobConfig, train_and_export_model


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    models_dir = root / "models"

    only_filter = sys.argv[1] if len(sys.argv) > 1 else None

    jobs = [
        TrainJobConfig(
            run_name="bartpho_lazykb",
            base_model_id="vinai/bartpho-syllable-base",
            arch_type="seq2seq",
            train_jsonl=data_dir / "train_realistic.jsonl",
            val_jsonl=data_dir / "val_realistic.jsonl",
            output_dir=models_dir / "bartpho_lazykb",
            num_epochs=2.0,
            learning_rate=4e-4,
            per_device_batch_size=8,
            grad_accum_steps=4,
            max_seq_len=112,
            use_grad_checkpointing=True,
            max_train_samples=5000,
            max_val_samples=500,
        ),
        TrainJobConfig(
            run_name="vit5_naive_vsec",
            base_model_id="VietAI/vit5-base",
            arch_type="seq2seq",
            train_jsonl=data_dir / "train_naive_vsec.jsonl",
            val_jsonl=data_dir / "val_naive_vsec.jsonl",
            output_dir=models_dir / "vit5_naive_vsec",
            num_epochs=2.0,
            learning_rate=5e-4,
            per_device_batch_size=8,
            grad_accum_steps=4,
            max_seq_len=112,
            use_grad_checkpointing=True,
            max_train_samples=5000,
            max_val_samples=500,
        ),
        TrainJobConfig(
            run_name="vit5_lazykb",
            base_model_id="VietAI/vit5-base",
            arch_type="seq2seq",
            train_jsonl=data_dir / "train_realistic.jsonl",
            val_jsonl=data_dir / "val_realistic.jsonl",
            output_dir=models_dir / "vit5_lazykb",
            num_epochs=2.0,
            learning_rate=5e-4,
            per_device_batch_size=8,
            grad_accum_steps=4,
            max_seq_len=112,
            use_grad_checkpointing=True,
            max_train_samples=5000,
            max_val_samples=500,
        ),
        TrainJobConfig(
            run_name="byt5_lazykb",
            base_model_id="google/byt5-small",
            arch_type="seq2seq",
            train_jsonl=data_dir / "train_realistic.jsonl",
            val_jsonl=data_dir / "val_realistic.jsonl",
            output_dir=models_dir / "byt5_lazykb",
            num_epochs=2.0,
            learning_rate=6e-4,
            per_device_batch_size=4,
            grad_accum_steps=8,
            max_seq_len=256,
            use_grad_checkpointing=True,
            max_train_samples=5000,
            max_val_samples=500,
        ),
        TrainJobConfig(
            run_name="qwen25_lazykb",
            base_model_id="Qwen/Qwen2.5-0.5B-Instruct",
            arch_type="causal",
            train_jsonl=data_dir / "train_realistic.jsonl",
            val_jsonl=data_dir / "val_realistic.jsonl",
            output_dir=models_dir / "qwen25_lazykb",
            num_epochs=2.0,
            learning_rate=2.5e-4,
            per_device_batch_size=4,
            grad_accum_steps=8,
            max_seq_len=192,
            use_grad_checkpointing=True,
            max_train_samples=5000,
            max_val_samples=500,
        ),
    ]

    all_stats = []
    for job in jobs:
        if only_filter and only_filter not in job.run_name:
            continue
        merged_cfg = job.output_dir / "merged" / "config.json"
        stats_file = job.output_dir / "training_stats.json"
        if merged_cfg.exists() and stats_file.exists():
            print(f"[SKIP] {job.run_name} already trained at {merged_cfg}")
            all_stats.append(json.loads(stats_file.read_text(encoding="utf-8")))
            continue
        st = train_and_export_model(job)
        all_stats.append(st)

    summary_path = root / "results" / "all_training_stats.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved training summary to {summary_path}")


if __name__ == "__main__":
    main()
