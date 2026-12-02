"""Phase 2 Dataset Builder: Clean Conversational Target Corpus + 8-Phenomenon Benchmark (`v2`).

Fixes Phase 1's two data bottlenecks:
1. Excludes pure diacritic-stripped words ('la', 'di', 'dau', 'co') from being mistaken as
   intentional teencode in ViLexNorm targets, ensuring 100% properly accented Vietnamese targets
   alongside genuine abbreviations ('ko', 'dc', 'hc', 'bth', 'mik', 'vs', 'j').
2. Includes short 2-4 word chat utterances, clause-level lazy unaccented typing, delayed/expressive
   Telex keys ('daud', 'mafff', 'con`'), and Reverse-IME English corruption ('mêting' -> 'meeting').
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

from lazykeyboard.dataset_builder import build_codeswitch_conversational_pool
from lazykeyboard.noise_generator_v2 import LazyKeyboardNoiseGeneratorV2
from lazykeyboard.protected_spans import classify_protected_token
from lazykeyboard.telex_fsm import strip_vietnamese_diacritics


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", " ".join(s.strip().split()))


def extract_clean_vilexnorm_v2(min_style_freq: int = 5) -> Tuple[List[str], Set[str]]:
    """Extracts conversational sentences (2..42 words) where ONLY true shorthand is kept,
    while all unaccented Vietnamese words ('la'->'là', 'chao'->'chào', 'dau'->'đâu') are restored!
    """
    ds = load_dataset("visolex/ViLexNorm")["train"]
    pair_counts: Counter[Tuple[str, str]] = Counter()
    parsed_rows: List[Tuple[List[str], List[str]]] = []

    for row in ds:
        try:
            in_toks = ast.literal_eval(row["input"])
            out_toks = ast.literal_eval(row["output"])
            if isinstance(in_toks, list) and isinstance(out_toks, list) and len(in_toks) == len(out_toks):
                parsed_rows.append((in_toks, out_toks))
                for it, ot in zip(in_toks, out_toks):
                    it_n = _norm(str(it)).lower()
                    ot_n = _norm(str(ot)).lower()
                    if it_n != ot_n and it_n:
                        pair_counts[(it_n, ot_n)] += 1
        except Exception:
            continue

    true_style_vocab: Set[str] = set()
    for (it_n, ot_n), cnt in pair_counts.items():
        if cnt >= min_style_freq and " " not in it_n and len(it_n) <= 8:
            # Crucial v2 filter: if `it_n` is merely `ot_n` without Vietnamese diacritics,
            # it is lazy unaccented Vietnamese, NOT an intentional abbreviation!
            if strip_vietnamese_diacritics(ot_n) != it_n:
                true_style_vocab.add(it_n)

    sentences: List[str] = []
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
            elif strip_vietnamese_diacritics(ot_low) == it_low:
                # Always restore missing diacritics in ground-truth target Y!
                rebuilt.append(ot_s)
            elif it_low in true_style_vocab or classify_protected_token(it_s, token_index=idx) is not None:
                rebuilt.append(it_s)
            else:
                rebuilt.append(ot_s)

        sent = _norm(" ".join(rebuilt))
        wc = len(sent.split())
        if 2 <= wc <= 42 and sent.lower() not in seen:
            seen.add(sent.lower())
            sentences.append(sent)

    return sentences, true_style_vocab


def build_short_and_bidirectional_chat_pools(seed: int = 2026) -> Tuple[List[str], List[str], List[str]]:
    """Generates disjoint Train / Val / Test short utterances (2-6 words) & Reverse-IME English dialogues."""
    rng = random.Random(seed)

    # Disjoint greetings, short chats, and English code-switching rich in Telex-vulnerable words
    train_short = [
        "chào buổi sáng mn nha", "cảm ơn b nhiều nhé", "t đang trên đường tới",
        "ăn trưa chưa m ơi", "đi uống cafe ko m", "tối nay rảnh ko b",
        "đợi t tầm 5p nha", "gửi lại link giúp t", "nhớ check mail sớm nhé",
        "ok chốt lịch vậy đi", "hôm nay trời mưa to quá", "về tới nhà an toàn nhé",
        "ngủ ngon nha mn ơi", "bài tập này khó thật sự", "chúc mừng sinh nhật b nha",
        "lâu lắm mới gặp lại m", "chiều nay đi tập gym ko", "m đang làm cái j đó",
        "sao nay im ắng thế nhỉ", "t mới gửi feedback trên group",
        "nhớ kiểm tra kỹ folder tài liệu trước buổi meeting sáng mai",
        "t tìm trên google thấy công cụ này hỗ trợ review code rất nhanh",
        "anh leader vừa giao thêm task mới trên bảng quản lý dự án",
        "nhớ chạy test kỹ toàn bộ tính năng trước khi đẩy lên server nha",
        "chiều nay bọn t có lịch call trên zoom để chốt slide báo cáo",
        "wao giao diện mới nhìn mượt và đẹp hơn hẳn bản cũ luôn",
        "t ko vào được link tài liệu vì chưa được cấp quyền truy cập",
        "đi làm cả ngày mệt rã rời chỉ muốn về ngủ sớm thôi",
    ]
    # Expand compositionally for train without overlapping user's live interactive test strings
    openers_tr = ["ê", "này", "à", "thật ra", "hôm nay", "sáng mai", "tối qua", "lát nữa"]
    pronouns_tr = ["t", "m", "mik", "bọn t", "tui", "anh", "chị", "nhóm mình"]
    verbs_tr = [
        "chưa xem xong phần tài liệu", "đang sửa lại bản thiết kế", "vừa gửi lại bản báo cáo",
        "ko mở được thư mục chia sẻ", "phải kiểm tra lại kết quả chạy thử", "đang đợi phản hồi từ khách hàng",
        "chưa thấy thông báo lịch học bù", "cần cập nhật lại danh sách thành viên",
        "ko tham gia buổi thảo luận được", "vừa tải xong bộ dữ liệu huấn luyện",
    ]
    en_clauses_tr = [
        "trước giờ meeting với khách hàng", "để kịp gửi feedback cho leader",
        "sau khi review lại toàn bộ code", "trong folder dự án trên google drive",
        "để hoàn thành task đúng hạn deadline", "trước khi chạy bản test trên server",
        "rồi gửi thông báo lên phòng họp zoom", "wao nhìn kết quả cải thiện rõ rệt luôn",
    ]

    comp_train: List[str] = list(train_short)
    seen = {s.lower() for s in comp_train}
    for _ in range(1800):
        if rng.random() < 0.35:
            # Short 3-6 word chat
            p = rng.choice(pronouns_tr)
            short_tail = rng.choice([
                "đang ở đâu vậy", "ăn tối chưa đó", "đi học bài đi mà",
                "gửi file báo cáo chưa", "nhớ kiểm tra tin nhắn nha",
                "chốt phương án này nhé", "sao chưa thấy trả lời j",
                "hôm nay bận họp cả ngày", "làm ơn giúp t xíu",
                "thấy kết quả ổn hơn bth", "chưa hiểu câu hỏi lắm",
            ])
            cand = _norm(f"{p} {short_tail}")
        else:
            op = rng.choice(openers_tr)
            p = rng.choice(pronouns_tr)
            v = rng.choice(verbs_tr)
            ec = rng.choice(en_clauses_tr)
            cand = _norm(f"{op} {p} {v} {ec}")
        if cand.lower() not in seen:
            seen.add(cand.lower())
            comp_train.append(cand)

    val_pool = [
        _norm(f"{rng.choice(['hiện tại', 'chiều mai', 'này'])} {rng.choice(['t', 'mik', 'team mình'])} "
              f"{rng.choice(['đang hoàn thiện báo cáo', 'chưa nhận được lịch hẹn', 'cần đối chiếu lại số liệu'])} "
              f"{rng.choice(['trước buổi meeting tuần tới', 'để gửi feedback cho manager', 'trong folder chung trên server'])}")
        for _ in range(200)
    ]
    val_pool = list(dict.fromkeys(val_pool))

    test_pool = [
        "chào buổi tối cả nhà nhé",
        "m đang làm bài tập ở đâu vậy",
        "sao nay ko thấy nhắn lại j hết",
        "nhìn giao diện mới xịn hơn bth hẳn",
        "t ko đi họp chiều nay được đâu",
        "nhớ đi ngủ sớm đi mà",
        "wao tốc độ phản hồi nhanh thật đấy",
        "mai còn phải meeting sớm rồi gửi feedback cho team nữa",
        "nhớ kiểm tra kỹ folder báo cáo trước khi anh leader vào review nhé",
        "t mới tìm trên google cách sửa lỗi kết nối server lúc chạy test rồi",
        "bạn Minh vừa nhận thêm task tối ưu mô hình trên nhánh chính",
        "tối nay cả nhóm lên zoom thảo luận lại phần slide bảo vệ đồ án nha",
    ]
    # Expand disjoint test pool to 160 sentences
    for subj in ["t", "mik", "bọn mình", "chị Lan", "nhóm VNU", "công ty TH"]:
        for act in [
            "chưa kiểm tra xong kết quả thực nghiệm",
            "ko qua thư viện chiều thứ sáu được đâu",
            "đang tổng hợp lại toàn bộ số liệu khảo sát",
            "vừa cập nhật lại hướng dẫn cài đặt phần mềm",
            "phải rà soát kỹ từng mục trong biên bản",
        ]:
            for tail in [
                "trước khi vào buổi meeting tổng kết quý",
                "để gửi bản feedback chi tiết cho bên đối tác",
                "nhớ lưu vào đúng folder lưu trữ trên google cloud",
                "chờ anh trưởng nhóm review xong toàn bộ task này",
                "xong rồi chạy lại bộ test tự động trên server nhé",
            ]:
                s = _norm(f"{subj} {act}, {tail}")
                if s not in test_pool:
                    test_pool.append(s)

    return comp_train, val_pool, test_pool[:180]


def build_v2_datasets(output_dir: Path, seed: int = 2026) -> Dict[str, int]:
    """Builds leakage-free `train_v2.jsonl`, `val_v2.jsonl`, and 8-phenomenon `test_realworld_v2.jsonl`."""
    rng = random.Random(seed)
    vilex_clean, true_style_vocab = extract_clean_vilexnorm_v2(min_style_freq=5)
    cs_train_v1, cs_val_v1, _ = build_codeswitch_conversational_pool(seed=42)
    short_train, short_val, short_test = build_short_and_bidirectional_chat_pools(seed=seed)

    # Strictly hold out all Phase 1 test sentences AND user's interactive test probes
    existing_test_clean: Set[str] = {
        "t ko đi học được đâu, mai còn phải meeting nữa",
        "xin chào",
        "m là ai",
        "sao chả thấy thay đổi j",
        "có j hot hơn bth à",
        "đi học đi mà",
        "mai còn phải meeting",
    }
    for fname in ("test_conv_mixed.jsonl", "test_heavy_telex.jsonl", "test_clean_preservation.jsonl"):
        fpath = output_dir / fname
        if fpath.exists():
            with fpath.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        existing_test_clean.add(json.loads(line)["clean"].lower())

    vilex_filtered = [s for s in vilex_clean if s.lower() not in existing_test_clean]
    rng.shuffle(vilex_filtered)

    v2_vilex_train = vilex_filtered[:5200]
    v2_vilex_val = vilex_filtered[5200:5550]
    v2_vilex_test = vilex_filtered[5550:5800]

    train_clean_pool = v2_vilex_train + cs_train_v1[:1000] + short_train  # ~8,000 diverse sentences
    val_clean_pool = v2_vilex_val + cs_val_v1[:100] + short_val[:150]     # ~600 sentences
    rng.shuffle(train_clean_pool)
    rng.shuffle(val_clean_pool)
    train_clean_pool = train_clean_pool[:7500]
    val_clean_pool = val_clean_pool[:600]

    gen_train = LazyKeyboardNoiseGeneratorV2(
        seed=seed + 10,
        extra_protected_vocab=true_style_vocab,
        word_error_prob=0.33,
        reverse_ime_english_prob=0.50,
        lazy_unaccented_sentence_prob=0.25,
    )

    train_v2_rows: List[Dict] = []
    for idx, clean_s in enumerate(train_clean_pool):
        if idx % 100 < 16:
            meta = gen_train.corrupt_sentence_v2(clean_s, force_regime="clean_identity")
        else:
            meta = gen_train.corrupt_sentence_v2(clean_s, min_errors=1)
        train_v2_rows.append({
            "noisy": meta.noisy_text,
            "clean": meta.clean_text,
            "regime": meta.regime,
            "num_errors": len(meta.annotations),
        })

    val_v2_rows: List[Dict] = []
    for idx, clean_s in enumerate(val_clean_pool):
        if idx % 100 < 15:
            meta = gen_train.corrupt_sentence_v2(clean_s, force_regime="clean_identity")
        else:
            meta = gen_train.corrupt_sentence_v2(clean_s, min_errors=1)
        val_v2_rows.append({
            "noisy": meta.noisy_text,
            "clean": meta.clean_text,
            "regime": meta.regime,
            "num_errors": len(meta.annotations),
        })

    # Build 400-sentence Stratified 8-Phenomenon RealWorld-v2 Benchmark (`test_realworld_v2.jsonl`)
    gen_test = LazyKeyboardNoiseGeneratorV2(
        seed=seed + 99,
        extra_protected_vocab=true_style_vocab,
        word_error_prob=0.36,
        reverse_ime_english_prob=0.65,
        lazy_unaccented_sentence_prob=0.30,
    )
    test_candidates = short_test + v2_vilex_test
    rng.shuffle(test_candidates)

    test_v2_rows: List[Dict] = []
    phenom_counter: Counter[str] = Counter()
    for idx, clean_s in enumerate(test_candidates[:400]):
        forced = "lazy_unaccented" if idx % 4 == 0 else "mixed_bidirectional"
        meta = gen_test.corrupt_sentence_v2(clean_s, force_regime=forced, min_errors=1)
        anns_json = [
            {
                "token_idx": a.token_idx,
                "noisy_token": a.noisy_token,
                "clean_token": a.clean_token,
                "phenomenon": a.phenomenon,
            }
            for a in meta.annotations
        ]
        for a in meta.annotations:
            phenom_counter[a.phenomenon] += 1
        test_v2_rows.append({
            "noisy": meta.noisy_text,
            "clean": meta.clean_text,
            "regime": meta.regime,
            "annotations": anns_json,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("train_v2.jsonl", train_v2_rows),
        ("val_v2.jsonl", val_v2_rows),
        ("test_realworld_v2.jsonl", test_v2_rows),
    ]:
        with (output_dir / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_v2 = {
        "train_v2": len(train_v2_rows),
        "val_v2": len(val_v2_rows),
        "test_realworld_v2": len(test_v2_rows),
        "test_v2_phenomenon_counts": dict(phenom_counter),
    }
    (output_dir / "dataset_v2_summary.json").write_text(
        json.dumps(summary_v2, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary_v2
