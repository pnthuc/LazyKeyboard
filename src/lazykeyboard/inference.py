"""Unified Batched Inference & Hardware Latency/VRAM Profiler for Seq2Seq and Causal SLMs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from lazykeyboard.guardrail import apply_selective_guardrail

CAUSAL_SYSTEM_PROMPT = (
    "Bạn là công cụ sửa lỗi gõ tiếng Việt theo ngữ cảnh hội thoại. "
    "Chỉ sửa các từ bị lỗi đánh máy/Telex/dấu thanh, giữ nguyên từ viết tắt (như t, ko, đc), "
    "teencode, tên riêng và từ tiếng Anh. Chỉ trả về câu đã sửa, không giải thích."
)


def format_causal_prompt(noisy_text: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": CAUSAL_SYSTEM_PROMPT},
        {"role": "user", "content": noisy_text},
    ]


@dataclass
class InferenceBenchmarkResult:
    predictions: List[str]
    guarded_predictions: List[str]
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    throughput_sent_per_sec: float
    peak_vram_mb: float
    num_parameters_m: float


def run_model_inference(
    model_path_or_id: str,
    sources: List[str],
    arch_type: str = "seq2seq",  # "seq2seq" or "causal"
    task_prefix: str = "",
    batch_size: int = 16,
    measure_single_sentence_latency: bool = True,
    latency_sample_count: int = 50,
    extra_protected_vocab: Optional[Set[str]] = None,
) -> InferenceBenchmarkResult:
    """Runs batched generation and single-sentence background-daemon latency profiling on GPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
    if arch_type == "causal":
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_path_or_id, dtype=dtype).to(device).eval()
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path_or_id, dtype=dtype).to(device).eval()
        # Ensure MBart/BARTpho has valid decoder_start_token_id
        if getattr(model.config, "decoder_start_token_id", None) is None:
            model.config.decoder_start_token_id = (
                tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.pad_token_id
            )

    num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    is_byt5 = "byt5" in model_path_or_id.lower() or model.config.vocab_size == 384

    # 1. Single-sentence interactive latency profiling (simulates real-time LazyKeyboard daemon!)
    single_latencies_ms: List[float] = []
    if measure_single_sentence_latency and sources:
        probe_sents = sources[: min(latency_sample_count, len(sources))]
        # Warmup 3 steps
        for w_s in probe_sents[:3]:
            _ = _generate_batch(model, tokenizer, [w_s], arch_type, task_prefix, is_byt5, device)
        if device.type == "cuda":
            torch.cuda.synchronize()

        for s in probe_sents:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = _generate_batch(model, tokenizer, [s], arch_type, task_prefix, is_byt5, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Full batched evaluation across `sources`
    predictions: List[str] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_batch_start = time.perf_counter()

    eff_bs = max(1, batch_size // 2) if (is_byt5 or arch_type == "causal") else batch_size
    for start in range(0, len(sources), eff_bs):
        chunk = sources[start : start + eff_bs]
        preds = _generate_batch(model, tokenizer, chunk, arch_type, task_prefix, is_byt5, device)
        predictions.extend(preds)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_batch_sec = max(1e-6, time.perf_counter() - t_batch_start)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    )

    guarded = [
        apply_selective_guardrail(src, pred, extra_protected_vocab=extra_protected_vocab)
        for src, pred in zip(sources, predictions)
    ]

    if single_latencies_ms:
        lat_mean = float(np.mean(single_latencies_ms))
        lat_p50 = float(np.percentile(single_latencies_ms, 50))
        lat_p95 = float(np.percentile(single_latencies_ms, 95))
    else:
        lat_mean = (total_batch_sec * 1000.0) / max(1, len(sources))
        lat_p50 = lat_mean
        lat_p95 = lat_mean

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return InferenceBenchmarkResult(
        predictions=predictions,
        guarded_predictions=guarded,
        latency_mean_ms=round(lat_mean, 2),
        latency_p50_ms=round(lat_p50, 2),
        latency_p95_ms=round(lat_p95, 2),
        throughput_sent_per_sec=round(len(sources) / total_batch_sec, 2),
        peak_vram_mb=round(peak_vram_mb, 1),
        num_parameters_m=round(num_params_m, 1),
    )


@torch.inference_mode()
def _generate_batch(
    model,
    tokenizer,
    batch_texts: List[str],
    arch_type: str,
    task_prefix: str,
    is_byt5: bool,
    device: torch.device,
) -> List[str]:
    if arch_type == "causal":
        prompts = [
            tokenizer.apply_chat_template(
                format_causal_prompt(t), tokenize=False, add_generation_prompt=True
            )
            for t in batch_texts
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        max_new = min(128, max(24, int(max(len(t.split()) for t in batch_texts) * 2.4)))
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        input_len = enc["input_ids"].shape[1]
        gen_ids = out[:, input_len:]
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return [d.strip().splitlines()[0].strip() if d.strip() else "" for d in decoded]
    else:
        prefixed = [f"{task_prefix}{t}" for t in batch_texts]
        max_in = 320 if is_byt5 else 160
        enc = tokenizer(prefixed, return_tensors="pt", padding=True, truncation=True, max_length=max_in).to(device)
        # Adaptive max_new_tokens prevents wasted decoding loops
        if is_byt5:
            max_char_len = max((len(t.encode("utf-8")) for t in batch_texts), default=64)
            max_new = min(340, max(48, int(max_char_len * 1.45) + 16))
        else:
            max_in_toks = enc["input_ids"].shape[1]
            max_new = min(160, max(24, int(max_in_toks * 1.35) + 10))

        gen_kwargs = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "max_new_tokens": max_new,
            "num_beams": 1,
            "do_sample": False,
        }
        out = model.generate(**gen_kwargs)
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        return [d.strip() for d in decoded]
