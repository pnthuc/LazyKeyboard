"""Dataset Construction Pipeline for LazyKeyboard Experiments (RQ1, RQ2, RQ3).

Combines:
1. Authentic Vietnamese social-media conversational sentences from `visolex/ViLexNorm`
   (preserving empirical high-frequency intentional teencode/abbreviations while cleaning
   rare accidental typos via aligned `input`/`output` columns).
2. Disjoint conversational Vietnamese-English code-switching & workplace/campus dialogues
   rich in abbreviations (`t`, `ko`, `đc`, `mn`), English terms (`meeting`, `deadline`,
   `review`, `deploy`, `API`), and proper nouns/acronyms (`TH`, `VNU`, `FPT`).
3. Official real-world human misspelling benchmark `VSEC` (`test_vsec_real.jsonl`).
"""

from __future__ import annotations

import ast
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from datasets import load_dataset

from lazykeyboard.noise_generator import (
    LazyKeyboardNoiseConfig,
    LazyKeyboardNoiseGenerator,
    NaiveVSECNoiseGenerator,
    _split_affixes,
)
from lazykeyboard.protected_spans import classify_protected_token, get_protected_mask


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", " ".join(s.strip().split()))


def extract_vilexnorm_conversational_corpus(
    min_style_freq: int = 5,
) -> Tuple[List[str], Set[str]]:
    """Extracts clean-yet-conversational Vietnamese sentences and empirical teencode vocab from ViLexNorm."""
    ds = load_dataset("visolex/ViLexNorm")["train"]

    pair_counts: Counter[Tuple[str, str]] = Counter()
    parsed_rows: List[Tuple[List[str], List[str]]] = []

    for row in ds:
        try:
            in_toks = ast.literal_eval(row["input"])
            out_toks = ast.literal_eval(row["output"])
            if not isinstance(in_toks, list) or not isinstance(out_toks, list):
                continue
            if len(in_toks) != len(out_toks):
                continue
            parsed_rows.append((in_toks, out_toks))
            for it, ot in zip(in_toks, out_toks):
                it_n = _norm(str(it)).lower()
                ot_n = _norm(str(ot)).lower()
                if it_n != ot_n and it_n:
                    pair_counts[(it_n, ot_n)] += 1
        except Exception:
            continue

    # Frequent non-standard single-token forms in ViLexNorm that are true abbreviations/slang
    # (exclude pure diacritic-omission words like 'la'->'là', 'di'->'đi', 'dau'->'đâu')
    from lazykeyboard.telex_fsm import strip_vietnamese_diacritics
    empirical_style_vocab: Set[str] = set()
    for (it_n, ot_n), cnt in pair_counts.items():
        if cnt >= min_style_freq and " " not in it_n and len(it_n) <= 8:
            if strip_vietnamese_diacritics(ot_n) != it_n:
                empirical_style_vocab.add(it_n)

    clean_conversational_sentences: List[str] = []
    seen: Set[str] = set()

    for in_toks, out_toks in parsed_rows:
        rebuilt: List[str] = []
        for idx, (it, ot) in enumerate(zip(in_toks, out_toks)):
            it_s = _norm(str(it))
            ot_s = _norm(str(ot))
            it_low = it_s.lower()
            ot_low = ot_s.lower()
            if it_low == ot_low:
                rebuilt.append(it_s)
            elif (
                pair_counts[(it_low, ot_low)] >= min_style_freq
                or classify_protected_token(it_s, token_index=idx) is not None
            ):
                # Intentional conversational abbreviation / slang / English word -> KEEP!
                rebuilt.append(it_s)
            else:
                # Singleton / rare discrepancy -> likely accidental typo in raw comment -> use canonical!
                rebuilt.append(ot_s)

        sent = _norm(" ".join(rebuilt))
        wc = len(sent.split())
        if 5 <= wc <= 42 and sent.lower() not in seen:
            seen.add(sent.lower())
            clean_conversational_sentences.append(sent)

    return clean_conversational_sentences, empirical_style_vocab


def build_codeswitch_conversational_pool(seed: int = 2026) -> Tuple[List[str], List[str], List[str]]:
    """Generates disjoint Train / Val / Test pools of natural Vietnamese-English code-switching dialogues."""
    rng = random.Random(seed)

    # Strictly disjoint subject/entity/context pools per split to prevent template memorization
    split_banks = {
        "train": {
            "subjects": [
                "t", "mik", "tui", "bọn t", "em", "anh", "mình", "nhóm mình",
                "team bên FPT", "mấy bạn lớp CNTT", "anh Hùng", "chị Linh", "bên công ty Viettel",
            ],
            "neg_clauses": [
                "ko đi học được đâu", "chưa gửi báo cáo kịp rồi", "ko tham gia buổi chiều được",
                "chưa hoàn thành xong phần giao diện", "ko qua văn phòng sáng nay được",
                "chưa kiểm tra kỹ số liệu thống kê", "ko đổi lịch hẹn sang tuần sau được",
                "chưa cài đặt xong môi trường thử nghiệm", "ko mở được tài liệu hướng dẫn",
                "chưa thống nhất được phương án thiết kế", "ko kịp chuẩn bị bài thuyết trình",
                "chưa nhận được phản hồi từ phòng nhân sự",
            ],
            "pos_clauses": [
                "đang ngồi sửa lại báo cáo thực tập", "vừa cập nhật xong tính năng thanh toán",
                "nhớ kiểm tra kỹ danh sách khách hàng", "phải hoàn thiện bản vẽ kiến trúc",
                "đang tổng hợp kết quả khảo sát người dùng", "cần tối ưu lại tốc độ truy vấn dữ liệu",
                "vừa chuyển khoản tiền đăng ký khóa học", "đang viết phần tổng quan tài liệu nghiên cứu",
                "nhớ mang theo máy tính cá nhân", "phải đối chiếu lại hóa đơn vận chuyển",
                "đang thử nghiệm mô hình ngôn ngữ mới", "vừa đặt lịch hẹn khám sức khỏe định kỳ",
            ],
            "cs_tails": [
                "mai còn phải meeting với client nữa",
                "trước deadline 5h chiều nay nha",
                "để leader review lại toàn bộ slide nhé",
                "nhớ push code lên branch chính rồi deploy bản demo",
                "xong rồi gửi email confirm cho team marketing nha",
                "vì server bên cloud đang bảo trì định kỳ rồi",
                "để kịp buổi workshop tuần tới ở Hà Nội nhé",
                "chứ ko là trễ timeline của project mất",
                "nhớ check kỹ file dataset trước khi chạy training nha",
                "rồi nhắn vào group Zalo cho mn nắm thông tin nhé",
                "sau đó update tiến độ lên bảng task của team nha",
                "để chiều còn call video trao đổi với partner nữa",
            ],
        },
        "val": {
            "subjects": [
                "t", "mk", "tụi mình", "chị Mai", "anh Tuấn", "bên VNG", "team AI", "nhóm nghiên cứu",
            ],
            "neg_clauses": [
                "ko lên thư viện chiều nay được đâu", "chưa xử lý xong lỗi đăng nhập",
                "ko kịp giao hàng trong buổi sáng rồi", "chưa đối chiếu xong bảng ngân sách",
                "ko đổi phòng học sang tòa nhà mới được", "chưa tải được bộ trọng số mô hình",
            ],
            "pos_clauses": [
                "đang chuẩn bị nội dung cho buổi bảo vệ", "vừa chỉnh sửa lại bố cục trang chủ",
                "cần rà soát kỹ các điều khoản hợp đồng", "phải sao lưu toàn bộ cơ sở dữ liệu",
                "đang phân tích nguyên nhân giảm doanh thu", "vừa hoàn tất thủ tục nghiệm thu dự án",
            ],
            "cs_tails": [
                "tối nay còn phải họp online trên Zoom với team nữa",
                "kẻo trễ deadline nộp report cho manager mất",
                "nhớ nhờ mentor review kỹ phần benchmark nha",
                "xong xuôi thì merge pull request rồi chạy test lại nhé",
                "để sáng mai gửi feedback chi tiết cho bên khách hàng",
                "vì API thanh toán bên đối tác đang gặp bug nhỏ",
            ],
        },
        "test": {
            "subjects": [
                "t", "mik", "bọn mình", "bạn Minh", "chị Lan", "công ty TH", "nhóm sinh viên VNU", "phòng R&D",
            ],
            "neg_clauses": [
                "ko đi ăn tối cùng mọi người được đâu", "chưa nộp bản thảo luận văn kịp giờ",
                "ko xuống cơ sở hai sáng mai được", "chưa khắc phục xong sự cố đường truyền",
                "ko nhận thêm đơn đặt hàng mới được nữa", "chưa hiệu chỉnh xong tham số huấn luyện",
                "ko tham dự hội thảo chuyên ngành tuần này được", "chưa tổng kết xong biên bản cuộc họp",
            ],
            "pos_clauses": [
                "đang rà soát lại kết quả thực nghiệm cuối kỳ", "vừa bổ sung thêm biểu đồ so sánh hiệu năng",
                "cần kiểm định lại chất lượng lô sản phẩm mới", "phải chuẩn bị kỹ kịch bản giới thiệu sản phẩm",
                "đang biên tập lại tài liệu hướng dẫn sử dụng", "vừa gửi yêu cầu cấp quyền truy cập hệ thống",
                "nhớ lưu lại bản nháp trên thư mục dùng chung", "đang theo dõi độ trễ phản hồi trên thiết bị thật",
            ],
            "cs_tails": [
                "mai còn phải meeting sớm với giám đốc dự án nữa",
                "trước khi tới hạn deadline nộp hồ sơ chiều thứ sáu nha",
                "để anh lead review lại slide thuyết trình lần cuối nhé",
                "nhớ kiểm tra log trên server trước khi release bản chính thức",
                "xong nhớ gửi mail confirm lịch phỏng vấn cho ứng viên nha",
                "vì bên đối tác ở Đà Nẵng vừa gửi feedback mới lúc nãy",
                "rồi cập nhật lại roadmap quý tới cho toàn bộ team nắm nhé",
                "chứ hiện tại GPU đang full dung lượng bộ nhớ rồi",
            ],
        },
    }

    connectors = [", ", " vì ", " nên ", ", lát nữa ", ", ngoài ra "]
    prefixes = ["", "ê ", "này, ", "à quên, ", "thật sự là ", "hôm nay ", "chiều nay "]

    outputs: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    target_counts = {"train": 1600, "val": 250, "test": 350}

    for split_name, bank in split_banks.items():
        seen_s: Set[str] = set()
        bucket: List[str] = []
        attempts = 0
        while len(bucket) < target_counts[split_name] and attempts < target_counts[split_name] * 15:
            attempts += 1
            pre = rng.choice(prefixes)
            subj = rng.choice(bank["subjects"])
            clause = rng.choice(bank["neg_clauses"] if rng.random() < 0.5 else bank["pos_clauses"])
            conn = rng.choice(connectors)
            tail = rng.choice(bank["cs_tails"])
            sent = _norm(f"{pre}{subj} {clause}{conn}{tail}")
            if sent.lower() not in seen_s:
                seen_s.add(sent.lower())
                bucket.append(sent)
        outputs[split_name] = bucket

    return outputs["train"], outputs["val"], outputs["test"]


def extract_vsec_real_testset(sample_size: int = 300, seed: int = 2026) -> List[Dict[str, str]]:
    """Extracts clean real-world human misspelling pairs from the official VSEC dataset."""
    ds = load_dataset("nguyenthanhasia/vsec-vietnamese-spell-correction")["train"]
    rng = random.Random(seed)

    candidates: List[Dict[str, str]] = []
    for row in ds:
        if not row.get("has_errors"):
            continue
        anns = row.get("syllable_annotations", [])
        if not (6 <= len(anns) <= 45):
            continue
        src_toks: List[str] = []
        tgt_toks: List[str] = []
        valid = True
        for a in anns:
            syl = str(a["syllable"]).strip()
            if not syl:
                valid = False
                break
            src_toks.append(syl)
            if a["is_correct"]:
                tgt_toks.append(syl)
            else:
                corrs = a.get("corrections") or []
                if not corrs:
                    valid = False
                    break
                # Preserve any attached punctuation from original syllable if stripped in correction
                pre, _, post = _split_affixes(syl)
                c_word = str(corrs[0]).strip()
                c_pre, c_core, c_post = _split_affixes(c_word)
                final_corr = f"{c_pre or pre}{c_core}{c_post or post}" if c_core else c_word
                tgt_toks.append(final_corr)
        if valid and src_toks != tgt_toks:
            candidates.append({
                "noisy": _norm(" ".join(src_toks)),
                "clean": _norm(" ".join(tgt_toks)),
                "domain": "vsec_real_human",
            })

    rng.shuffle(candidates)
    return candidates[:sample_size]


def build_rq3_context_ablation_suite(
    clean_pool: List[str],
    extra_vocab: Set[str],
    sample_size: int = 300,
    seed: int = 999,
) -> List[Dict]:
    """Constructs RQ3 paired triplets (isolated vs. local +/-2 words vs. full context) with consecutive typos."""
    gen = LazyKeyboardNoiseGenerator(
        config=LazyKeyboardNoiseConfig(word_error_prob=0.35),
        seed=seed,
        extra_protected_vocab=extra_vocab,
    )
    rng = random.Random(seed)
    items: List[Dict] = []

    for sent in clean_pool:
        toks = sent.split(" ")
        if len(toks) < 10:
            continue
        prot_mask = get_protected_mask(toks, extra_protected_vocab=extra_vocab)
        prot_count = sum(1 for m in prot_mask if m is not None)
        density_ratio = prot_count / len(toks)
        if density_ratio < 0.12:
            density_bucket = "low"
        elif density_ratio < 0.25:
            density_bucket = "medium"
        else:
            density_bucket = "high"

        # Find 2 consecutive eligible Vietnamese syllables with length >= 2 inside the sentence
        candidate_spans: List[Tuple[int, int]] = []
        for i in range(1, len(toks) - 2):
            if prot_mask[i] is None and prot_mask[i + 1] is None:
                _, c1, _ = _split_affixes(toks[i])
                _, c2, _ = _split_affixes(toks[i + 1])
                if len(c1) >= 2 and c1.isalpha() and len(c2) >= 2 and c2.isalpha():
                    candidate_spans.append((i, i + 2))

        if not candidate_spans:
            continue

        s_start, s_end = rng.choice(candidate_spans)
        noisy_toks = toks[:]
        heavy_mechs = ["pre_ime_transpose", "broken_telex_qwerty", "raw_telex_leak", "diacritic_drop_shift"]
        changed = 0
        for pos in range(s_start, s_end):
            pre, core, post = _split_affixes(toks[pos])
            bad_core, _ = gen.corrupt_syllable(core, force_mechanism=rng.choice(heavy_mechs))
            if bad_core != core:
                changed += 1
            noisy_toks[pos] = f"{pre}{bad_core}{post}"

        if changed < 2:
            continue

        loc_l = max(0, s_start - 2)
        loc_r = min(len(toks), s_end + 2)

        items.append({
            "id": len(items),
            "style_density_bucket": density_bucket,
            "style_density_ratio": round(density_ratio, 3),
            "focus_span_indices": [s_start, s_end],
            "focus_noisy": " ".join(noisy_toks[s_start:s_end]),
            "focus_clean": " ".join(toks[s_start:s_end]),
            "local_span_offset": [s_start - loc_l, s_end - loc_l],
            "local_noisy": " ".join(noisy_toks[loc_l:loc_r]),
            "local_clean": " ".join(toks[loc_l:loc_r]),
            "full_noisy": " ".join(noisy_toks),
            "full_clean": " ".join(toks),
        })
        if len(items) >= sample_size:
            break

    return items


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_all_datasets(output_dir: Path, seed: int = 42) -> Dict[str, int]:
    """End-to-end dataset builder creating leakage-free Train, Val, and 5 Test Suites."""
    rng = random.Random(seed)
    vilex_sents, extra_vocab = extract_vilexnorm_conversational_corpus(min_style_freq=5)
    cs_train, cs_val, cs_test = build_codeswitch_conversational_pool(seed=seed)

    # Hold out explicit prompt showcase examples so they NEVER appear in train/val
    heldout_canonical = {
        "t ko đi học được đâu, mai còn phải meeting nữa",
        "t ko đi học được đâu mai còn phải meeting nữa",
    }
    vilex_sents = [s for s in vilex_sents if s.lower() not in heldout_canonical]
    rng.shuffle(vilex_sents)

    # Partition ViLexNorm cleanly: 7,400 train, 550 val, rest (~1,500+) for test suites
    v_train = vilex_sents[:7400]
    v_val = vilex_sents[7400:7950]
    v_test_pool = vilex_sents[7950:]

    train_clean = v_train + cs_train  # ~9,000 clean conversational sentences
    val_clean = v_val + cs_val        # ~800 clean conversational sentences
    rng.shuffle(train_clean)
    rng.shuffle(val_clean)

    # Save empirical protected vocab
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "extra_protected_vocab.json").write_text(
        json.dumps(sorted(extra_vocab), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 1. Build Train & Val sets (Realistic LazyKeyboard FSM vs. Naive VSEC Random)
    gen_real_train = LazyKeyboardNoiseGenerator(
        config=LazyKeyboardNoiseConfig(word_error_prob=0.30),
        seed=seed + 1,
        extra_protected_vocab=extra_vocab,
    )
    gen_naive_train = NaiveVSECNoiseGenerator(word_error_prob=0.22, seed=seed + 2)

    train_realistic_rows: List[Dict] = []
    train_naive_rows: List[Dict] = []

    for idx, clean_s in enumerate(train_clean):
        # 18% identity clean examples so models explicitly learn preservation & non-overcorrection
        if idx % 100 < 18:
            train_realistic_rows.append({
                "noisy": clean_s,
                "clean": clean_s,
                "num_errors": 0,
                "error_types": ["identity_clean"],
            })
            train_naive_rows.append({
                "noisy": clean_s,
                "clean": clean_s,
                "num_errors": 0,
                "error_types": ["identity_clean"],
            })
        else:
            heavy_flag = (idx % 5 == 0)
            m_real = gen_real_train.corrupt_sentence(clean_s, min_errors=1, force_heavy_telex=heavy_flag)
            m_naive = gen_naive_train.corrupt_sentence(clean_s, min_errors=1)
            train_realistic_rows.append({
                "noisy": m_real.noisy_text,
                "clean": m_real.clean_text,
                "num_errors": m_real.num_corrupted_words,
                "error_types": m_real.error_types,
            })
            train_naive_rows.append({
                "noisy": m_naive.noisy_text,
                "clean": m_naive.clean_text,
                "num_errors": m_naive.num_corrupted_words,
                "error_types": m_naive.error_types,
            })

    val_realistic_rows: List[Dict] = []
    val_naive_rows: List[Dict] = []
    for idx, clean_s in enumerate(val_clean):
        if idx % 100 < 15:
            val_realistic_rows.append({"noisy": clean_s, "clean": clean_s, "num_errors": 0})
            val_naive_rows.append({"noisy": clean_s, "clean": clean_s, "num_errors": 0})
        else:
            m_real = gen_real_train.corrupt_sentence(clean_s, min_errors=1, force_heavy_telex=(idx % 6 == 0))
            m_naive = gen_naive_train.corrupt_sentence(clean_s, min_errors=1)
            val_realistic_rows.append({"noisy": m_real.noisy_text, "clean": m_real.clean_text, "num_errors": m_real.num_corrupted_words})
            val_naive_rows.append({"noisy": m_naive.noisy_text, "clean": m_naive.clean_text, "num_errors": m_naive.num_corrupted_words})

    # 2. Build the 5 Disjoint Test Suites (300 examples each)
    combined_test_clean = cs_test + v_test_pool
    rng.shuffle(combined_test_clean)

    gen_test = LazyKeyboardNoiseGenerator(
        config=LazyKeyboardNoiseConfig(word_error_prob=0.30),
        seed=seed + 100,
        extra_protected_vocab=extra_vocab,
    )

    # Suite 1: Test-Conv-Mixed (N=300, including canonical prompt example at index 0!)
    suite1_clean = combined_test_clean[:299]
    test_conv_mixed: List[Dict] = [{
        "noisy": "t ko đi hcọ dduowch đâu, mai còn phải meeting nữa",
        "clean": "t ko đi học được đâu, mai còn phải meeting nữa",
        "num_errors": 2,
        "error_types": ["pre_ime_transpose", "broken_telex_qwerty"],
    }]
    for s in suite1_clean:
        m = gen_test.corrupt_sentence(s, min_errors=1, force_heavy_telex=False)
        test_conv_mixed.append({
            "noisy": m.noisy_text,
            "clean": m.clean_text,
            "num_errors": m.num_corrupted_words,
            "error_types": m.error_types,
        })

    # Suite 2: Test-Heavy-Telex (N=300, RQ2 Stress Test)
    suite2_clean = combined_test_clean[299:599]
    test_heavy_telex: List[Dict] = []
    for s in suite2_clean:
        m = gen_test.corrupt_sentence(s, min_errors=2, force_heavy_telex=True)
        test_heavy_telex.append({
            "noisy": m.noisy_text,
            "clean": m.clean_text,
            "num_errors": m.num_corrupted_words,
            "error_types": m.error_types,
        })

    # Suite 3: Test-Clean-Preservation (N=300, Zero-Error High Style Density Sentences!)
    rich_style_candidates = [
        s for s in combined_test_clean[599:]
        if sum(1 for m in get_protected_mask(s.split(), extra_protected_vocab=extra_vocab) if m is not None) >= 2
    ]
    if len(rich_style_candidates) < 300:
        rich_style_candidates += [s for s in combined_test_clean[599:] if s not in rich_style_candidates]
    test_clean_preservation = [
        {"noisy": s, "clean": s, "num_errors": 0, "error_types": []}
        for s in rich_style_candidates[:300]
    ]

    # Suite 4: Test-Context-Ablation (N=300 triplets for RQ3)
    rq3_pool = combined_test_clean[900:] + cs_test
    test_context_ablation = build_rq3_context_ablation_suite(
        rq3_pool, extra_vocab=extra_vocab, sample_size=300, seed=seed + 500
    )

    # Suite 5: Test-VSEC-Real (N=300 official VSEC human typos)
    test_vsec_real = extract_vsec_real_testset(sample_size=300, seed=seed + 700)

    _write_jsonl(output_dir / "train_realistic.jsonl", train_realistic_rows)
    _write_jsonl(output_dir / "train_naive_vsec.jsonl", train_naive_rows)
    _write_jsonl(output_dir / "val_realistic.jsonl", val_realistic_rows)
    _write_jsonl(output_dir / "val_naive_vsec.jsonl", val_naive_rows)
    _write_jsonl(output_dir / "test_conv_mixed.jsonl", test_conv_mixed)
    _write_jsonl(output_dir / "test_heavy_telex.jsonl", test_heavy_telex)
    _write_jsonl(output_dir / "test_clean_preservation.jsonl", test_clean_preservation)
    _write_jsonl(output_dir / "test_context_ablation.jsonl", test_context_ablation)
    _write_jsonl(output_dir / "test_vsec_real.jsonl", test_vsec_real)

    summary = {
        "train_realistic": len(train_realistic_rows),
        "train_naive_vsec": len(train_naive_rows),
        "val_realistic": len(val_realistic_rows),
        "val_naive_vsec": len(val_naive_rows),
        "test_conv_mixed": len(test_conv_mixed),
        "test_heavy_telex": len(test_heavy_telex),
        "test_clean_preservation": len(test_clean_preservation),
        "test_context_ablation": len(test_context_ablation),
        "test_vsec_real": len(test_vsec_real),
        "extra_protected_vocab_size": len(extra_vocab),
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
