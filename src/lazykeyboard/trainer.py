"""Ultra-Clean Native PyTorch BF16 + All-Linear LoRA Fine-Tuning Engine for 4GB VRAM GPUs.

Avoids HuggingFace Trainer/Accelerate VRAM buffer bloat that triggers Windows WDDM
shared-memory PCIe paging when <2.1 GB dedicated VRAM is free.
Supports:
- Subword Seq2Seq: `vinai/bartpho-syllable-base`, `VietAI/vit5-base`
- Byte-level Seq2Seq: `google/byt5-small`
- Causal Decoder-only SLM: `Qwen/Qwen2.5-0.5B-Instruct`
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from lazykeyboard.inference import format_causal_prompt


def load_jsonl_rows(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_target_linear_names(model: torch.nn.Module) -> List[str]:
    excluded = {"lm_head", "shared", "embed_tokens", "wte"}
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            leaf = name.split(".")[-1]
            if leaf not in excluded:
                names.add(leaf)
    return sorted(names)


@dataclass
class TrainJobConfig:
    run_name: str
    base_model_id: str
    arch_type: str  # "seq2seq" or "causal"
    train_jsonl: Path
    val_jsonl: Path
    output_dir: Path
    num_epochs: int = 2
    learning_rate: float = 4e-4
    per_device_batch_size: int = 8
    grad_accum_steps: int = 4
    lora_r: int = 32
    lora_alpha: int = 64
    max_seq_len: int = 112
    use_grad_checkpointing: bool = True
    max_train_samples: int = 5000
    max_val_samples: int = 500
    seed: int = 42


def _prepare_causal_batch(
    rows: List[Dict],
    tokenizer,
    max_seq_len: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    pad_id = tokenizer.pad_token_id
    seqs, masks, lbls = [], [], []
    for r in rows:
        prompt_str = tokenizer.apply_chat_template(
            format_causal_prompt(r["noisy"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        full_msgs = format_causal_prompt(r["noisy"]) + [{"role": "assistant", "content": r["clean"]}]
        full_str = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=max_seq_len)["input_ids"]
        m_len = min(len(p_ids), len(f_ids))
        seqs.append(f_ids)
        masks.append([1] * len(f_ids))
        lbls.append([-100] * m_len + f_ids[m_len:])

    max_l = max(len(s) for s in seqs)
    if max_l % 8 != 0:
        max_l += 8 - (max_l % 8)

    p_seqs = [s + [pad_id] * (max_l - len(s)) for s in seqs]
    p_masks = [m + [0] * (max_l - len(m)) for m in masks]
    p_lbls = [l + [-100] * (max_l - len(l)) for l in lbls]
    return {
        "input_ids": torch.tensor(p_seqs, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(p_masks, dtype=torch.long, device=device),
        "labels": torch.tensor(p_lbls, dtype=torch.long, device=device),
    }


def _prepare_seq2seq_batch(
    rows: List[Dict],
    tokenizer,
    max_seq_len: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    enc = tokenizer(
        [r["noisy"] for r in rows],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_len,
    )
    tgt = tokenizer(
        text_target=[r["clean"] for r in rows],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_len,
    )["input_ids"]
    tgt[tgt == tokenizer.pad_token_id] = -100
    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "labels": tgt.to(device),
    }


@torch.no_grad()
def _evaluate_loss(
    model: torch.nn.Module,
    val_rows: List[Dict],
    tokenizer,
    cfg: TrainJobConfig,
    device: torch.device,
    use_bf16: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    bs = cfg.per_device_batch_size
    for i in range(0, len(val_rows), bs):
        chunk = val_rows[i : i + bs]
        batch = (
            _prepare_seq2seq_batch(chunk, tokenizer, cfg.max_seq_len, device)
            if cfg.arch_type == "seq2seq"
            else _prepare_causal_batch(chunk, tokenizer, cfg.max_seq_len, device)
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(**batch).loss
        if not math.isnan(float(loss)):
            total_loss += float(loss)
            total_batches += 1
    model.train()
    return total_loss / max(1, total_batches)


def train_and_export_model(cfg: TrainJobConfig) -> Dict:
    """Fine-tunes a Seq2Seq or Causal SLM in pure PyTorch BF16+LoRA and exports standalone merged weights."""
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n{'='*72}\n[TRAIN] {cfg.run_name} ({cfg.base_model_id}) | arch={cfg.arch_type} | "
        f"N={cfg.max_train_samples} | epochs={cfg.num_epochs}\n{'='*72}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id)
    if cfg.arch_type == "causal":
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, dtype=dtype).to(device)
        task_type = TaskType.CAUSAL_LM
    else:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model_id, dtype=dtype).to(device)
        if getattr(base_model.config, "decoder_start_token_id", None) is None:
            base_model.config.decoder_start_token_id = (
                tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.pad_token_id
            )
        task_type = TaskType.SEQ_2_SEQ_LM

    base_model.config.use_cache = False
    if cfg.use_grad_checkpointing:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = find_target_linear_names(base_model)
    lora_cfg = LoraConfig(
        task_type=task_type,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params_list)
    print(f"Target modules: {target_modules} | Trainable: {trainable_count/1e6:.2f}M / {total_params/1e6:.2f}M", flush=True)

    train_rows = load_jsonl_rows(cfg.train_jsonl)[: cfg.max_train_samples]
    val_rows = load_jsonl_rows(cfg.val_jsonl)[: cfg.max_val_samples]

    bs = cfg.per_device_batch_size
    accum = cfg.grad_accum_steps
    micro_per_epoch = math.ceil(len(train_rows) / bs)
    opt_steps_per_epoch = math.ceil(micro_per_epoch / accum)
    total_opt_steps = opt_steps_per_epoch * int(cfg.num_epochs)

    optimizer = torch.optim.AdamW(trainable_params_list, lr=cfg.learning_rate, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(10, int(0.06 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )

    best_val_loss = float("inf")
    best_lora_cpu: Dict[str, torch.Tensor] = {}
    eval_history: List[Dict] = []

    t0 = time.perf_counter()
    global_opt_step = 0
    running_loss = 0.0
    running_count = 0

    for epoch in range(1, int(cfg.num_epochs) + 1):
        rng = random.Random(cfg.seed + epoch)
        shuffled = train_rows[:]
        rng.shuffle(shuffled)
        optimizer.zero_grad(set_to_none=True)

        for m_idx in range(micro_per_epoch):
            chunk = shuffled[m_idx * bs : (m_idx + 1) * bs]
            batch = (
                _prepare_seq2seq_batch(chunk, tokenizer, cfg.max_seq_len, device)
                if cfg.arch_type == "seq2seq"
                else _prepare_causal_batch(chunk, tokenizer, cfg.max_seq_len, device)
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                raw_loss = model(**batch).loss
                loss = raw_loss / accum

            loss.backward()
            running_loss += float(raw_loss.detach())
            running_count += 1

            is_step_end = ((m_idx + 1) % accum == 0) or (m_idx + 1 == micro_per_epoch)
            if is_step_end:
                torch.nn.utils.clip_grad_norm_(trainable_params_list, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step % 50 == 0 or global_opt_step == total_opt_steps:
                    elapsed = time.perf_counter() - t0
                    avg_l = running_loss / max(1, running_count)
                    peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
                    print(
                        f"  [Epoch {epoch}/{int(cfg.num_epochs)} | Step {global_opt_step:3d}/{total_opt_steps}] "
                        f"train_loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"peak_VRAM={peak_mb:.0f}MB | elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_count = 0

        val_loss = _evaluate_loss(model, val_rows, tokenizer, cfg, device, use_bf16)
        eval_history.append({"epoch": epoch, "eval_loss": round(val_loss, 4)})
        print(f"  --> Epoch {epoch} Validation Loss: {val_loss:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lora_cpu = {
                k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad
            }

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Restore best validation LoRA weights and merge cleanly into BF16 base model
    if best_lora_cpu:
        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in best_lora_cpu:
                    v.copy_(best_lora_cpu[k].to(v.device, dtype=v.dtype))

    wall_sec = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0

    merged_dir = cfg.output_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model = model.merge_and_unload()
    merged_model.config.use_cache = True
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    stats = {
        "run_name": cfg.run_name,
        "base_model_id": cfg.base_model_id,
        "arch_type": cfg.arch_type,
        "merged_model_path": str(merged_dir),
        "num_epochs": int(cfg.num_epochs),
        "num_train_samples": len(train_rows),
        "train_wall_time_sec": round(wall_sec, 2),
        "train_peak_vram_mb": round(peak_vram_mb, 1),
        "total_params_m": round((total_params - trainable_count) / 1e6, 2),
        "trainable_lora_params_m": round(trainable_count / 1e6, 2),
        "best_eval_loss": round(best_val_loss, 4),
        "eval_history": eval_history,
    }
    (cfg.output_dir / "training_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    del merged_model, model, base_model, optimizer, best_lora_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[DONE] {cfg.run_name} finished in {wall_sec:.1f}s | Peak VRAM: {peak_vram_mb:.1f} MB | Best Val Loss: {best_val_loss:.4f}",
        flush=True,
    )
    return stats
