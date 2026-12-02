"""Command-line & Interactive Predictor for LazyKeyboard Selective Vietnamese Typo Correction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from lazykeyboard.guardrail import apply_selective_guardrail
from lazykeyboard.inference import _generate_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="LazyKeyboard Contextual Selective Vietnamese Typo Corrector")
    parser.add_argument(
        "--model",
        type=str,
        default="models/lazykb_flagship_base_v3/merged",
        help="Path or HuggingFace ID of fine-tuned LazyKeyboard model",
    )
    parser.add_argument("--arch", choices=["seq2seq", "causal"], default="seq2seq")
    parser.add_argument("--no-guardrail", action="store_true", help="Disable post-decoding selective guardrail")
    parser.add_argument("text", nargs="*", help="Noisy Vietnamese sentence to correct (omit for interactive mode)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent.parent
    vocab_file = root / "data" / "processed" / "extra_protected_vocab.json"
    extra_vocab = set(json.loads(vocab_file.read_text(encoding="utf-8"))) if vocab_file.exists() else set()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    model_id = args.model
    if model_id == "models/lazykb_flagship_base_v3/merged" and not (root / model_id).exists() and not Path(model_id).exists():
        print(
            "[LazyKeyboard] Chưa có trọng số cục bộ Flagship-v3; tạm dùng mô hình nền 'nrl-ai/vn-spell-correction-base' "
            "+ KeystrokePlausibilityGuard (chạy scripts/run_flagship_v3_train.py để huấn luyện bản Flagship-v3).",
            file=sys.stderr,
        )
        model_id = "nrl-ai/vn-spell-correction-base"

    tok_kwargs = {"fix_mistral_regex": True} if "qwen" in model_id.lower() else {}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    if args.arch == "causal":
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        if getattr(model.config, "decoder_start_token_id", None) is None:
            model.config.decoder_start_token_id = (
                tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.pad_token_id
            )

    is_byt5 = "byt5" in model_id.lower() or model.config.vocab_size == 384

    def correct_one(inp: str) -> str:
        pred = _generate_batch(model, tokenizer, [inp], args.arch, "", is_byt5, device)[0]
        if not args.no_guardrail:
            pred = apply_selective_guardrail(inp, pred, extra_protected_vocab=extra_vocab)
        return pred

    if args.text:
        joined = " ".join(args.text)
        print(correct_one(joined))
        return

    print("LazyKeyboard Interactive Mode (nhập 'q' để thoát):")
    for line in sys.stdin:
        s = line.strip()
        if s.lower() in ("q", "quit", "exit"):
            break
        if not s:
            continue
        print("=>", correct_one(s))


if __name__ == "__main__":
    main()
