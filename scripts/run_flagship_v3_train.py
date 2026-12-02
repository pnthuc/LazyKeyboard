"""Trains the Flagship LazyKeyboard-v3 Models (24,000 Authentic Multi-Register & Contrastive Pairs,
High-Rank LoRA r=64, Continual Selective Orthographic Adaptation).
"""

from __future__ import annotations

import json
from pathlib import Path

from lazykeyboard.trainer import TrainJobConfig, train_and_export_model


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    models_dir = root / "models"

    jobs = [
        TrainJobConfig(
            run_name="lazykb_flagship_small_v3",
            base_model_id="nrl-ai/vn-spell-correction-small",
            arch_type="seq2seq",
            train_jsonl=data_dir / "train_v3.jsonl",
            val_jsonl=data_dir / "val_v3.jsonl",
            output_dir=models_dir / "lazykb_flagship_small_v3",
            num_epochs=2,
            learning_rate=2.5e-4,
            per_device_batch_size=8,
            grad_accum_steps=4,
            lora_r=64,
            lora_alpha=128,
            max_seq_len=112,
            use_grad_checkpointing=True,
            max_train_samples=24000,
            max_val_samples=1000,
            seed=2027,
        ),
        TrainJobConfig(
            run_name="lazykb_flagship_base_v3",
            base_model_id="nrl-ai/vn-spell-correction-base",
            arch_type="seq2seq",
            train_jsonl=data_dir / "train_v3.jsonl",
            val_jsonl=data_dir / "val_v3.jsonl",
            output_dir=models_dir / "lazykb_flagship_base_v3",
            num_epochs=2,
            learning_rate=3e-4,
            per_device_batch_size=8,
            grad_accum_steps=4,
            lora_r=64,
            lora_alpha=128,
            max_seq_len=112,
            use_grad_checkpointing=True,
            max_train_samples=24000,
            max_val_samples=1000,
            seed=2027,
        ),
    ]

    stats_out = []
    for job in jobs:
        merged_cfg = job.output_dir / "merged" / "config.json"
        stats_file = job.output_dir / "training_stats.json"
        if merged_cfg.exists() and stats_file.exists():
            print(f"[SKIP] {job.run_name} already exists at {merged_cfg}")
            stats_out.append(json.loads(stats_file.read_text(encoding="utf-8")))
            continue
        st = train_and_export_model(job)
        stats_out.append(st)

    out_path = root / "results" / "flagship_v3_training_stats.json"
    out_path.write_text(json.dumps(stats_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Flagship v3 training stats to {out_path}")


if __name__ == "__main__":
    main()
