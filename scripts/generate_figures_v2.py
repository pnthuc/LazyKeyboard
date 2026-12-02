"""Generates Phase 2 Publication Figures (300 DPI) for RQ4 (Continual Adaptation),
8-Phenomenon Error Breakdown, and RQ5 (Real-Time Multi-Backend Inference Optimization).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _configure_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", font="Segoe UI", rc={"axes.edgecolor": "#334155", "grid.alpha": 0.35})


def plot_fig6_rq4_continual_and_pareto(v2_res: dict, bench_v2: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)

    # Panel A: Grouped bar CF vs SPR on RealWorld-v2 (Complete Ablation Ladder!)
    order = [
        ("nom_base", "Nôm-Base\n(Gốc 459K)"),
        ("vit5_lazykb", "ViT5-Cold\n(v1, 5K)"),
        ("vit5_cold_v2", "ViT5-Cold\n(v2, 6K)"),
        ("qwen25_lazykb", "Qwen2.5\n(494M)"),
        ("nom_base_lazykb_v2", "Continual-v2\n(226M, 6K)"),
        ("lazykb_flagship_small_v3", "Flagship-v3\n(132M, Ours)"),
        ("lazykb_flagship_base_v3", "Flagship-v3\n(226M, Ours)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in v2_res]
    x = np.arange(len(present))
    w = 0.36

    cf_vals = [v2_res[k]["guarded"]["CF"] for k, _ in present]
    spr_vals = [v2_res[k]["guarded"]["SPR"] for k, _ in present]

    b1 = ax1.bar(x - w / 2, cf_vals, w, label="Correction F1 - CF (%) ↑", color="#2563eb")
    b2 = ax1.bar(x + w / 2, spr_vals, w, label="Style Preservation - SPR (%) ↑", color="#10b981")

    for b in list(b1) + list(b2):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.9,
            f"{b.get_height():.1f}",
            ha="center",
            fontsize=7.6,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Điểm số (%) ↑")
    ax1.set_title("(a) Hiệu quả Thích nghi Liên tục trên Test-RealWorld-v2 (RQ4)", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.8)

    # Panel B: Updated Pareto Frontier (Latency P50 ms vs RealWorld-v2 CF %)
    palette = {
        "nom_small": "#94a3b8",
        "nom_base": "#475569",
        "vit5_lazykb": "#059669",
        "byt5_lazykb": "#dc2626",
        "qwen25_lazykb": "#7c3aed",
        "vit5_cold_v2": "#14b8a6",
        "nom_base_lazykb_v2": "#fb923c",
        "lazykb_flagship_small_v3": "#f59e0b",
        "lazykb_flagship_base_v3": "#e11d48",
    }
    short_lbl = {
        "nom_small": "Nôm-Small",
        "nom_base": "Nôm-Base",
        "vit5_lazykb": "ViT5-Cold (v1)",
        "byt5_lazykb": "ByT5 (v1)",
        "qwen25_lazykb": "Qwen2.5-0.5B",
        "vit5_cold_v2": "ViT5-Cold (v2)",
        "nom_base_lazykb_v2": "Continual-v2 (6K)",
        "lazykb_flagship_small_v3": "Flagship-v3-Small (Ours)",
        "lazykb_flagship_base_v3": "Flagship-v3-Base (Ours)",
    }

    pts = []
    for k in short_lbl:
        if k in v2_res and k in bench_v2:
            hw = bench_v2[k]["suites"]["test_conv_mixed"]["hardware"]
            lat = hw["latency_p50_ms"]
            vram = hw["peak_vram_mb"]
            cf = v2_res[k]["guarded"]["CF"]
            pts.append((k, lat, cf, vram))

    for k, lat, cf, vram in pts:
        is_star = k in ("lazykb_flagship_small_v3", "lazykb_flagship_base_v3")
        ax2.scatter(
            lat,
            cf,
            s=max(120, vram * 0.28) if not is_star else max(180, vram * 0.35),
            color=palette[k],
            marker="*" if is_star else "o",
            edgecolors="black",
            linewidth=1.2,
            alpha=0.92,
            label=f"{short_lbl[k]} ({vram:.0f} MB)",
        )
        dx = -125 if lat > 3000 else 8
        dy = -12 if k in ("vit5_lazykb", "nom_small") else 6
        ax2.annotate(
            short_lbl[k],
            (lat, cf),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
        )

    ax2.set_xlim(0, 5100)
    max_cf = max((p[2] for p in pts), default=65)
    ax2.set_ylim(5, min(100, max_cf + 12))
    ax2.set_xlabel("Độ trễ suy luận đơn câu P50 (ms / câu) ↓")
    ax2.set_ylabel("Correction F1 (%) trên Test-RealWorld-v2 ↑")
    ax2.set_title("(b) Phá vỡ giới hạn Pareto Chất lượng – Tốc độ (RQ4)", fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, title="Mô hình (VRAM)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_rq4_continual_adaptation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_phenomenon_heatmap(v2_res: dict, out_dir: Path) -> None:
    models = [
        ("nom_base", "Nôm-Base (Gốc 459K)"),
        ("vit5_lazykb", "ViT5-Cold (LazyKB-v1, 5K)"),
        ("qwen25_lazykb", "Qwen2.5-0.5B (494M)"),
        ("vit5_cold_v2", "ViT5-Cold (LazyKB-v2, 6K)"),
        ("nom_base_lazykb_v2", "Continual-v2-Base (226M, 6K)"),
        ("lazykb_flagship_small_v3", "Flagship-v3-Small (132M, Ours)"),
        ("lazykb_flagship_base_v3", "Flagship-v3-Base (226M, Ours)"),
    ]
    present = [(k, lbl) for k, lbl in models if k in v2_res]

    phenom_cols = [
        ("1_PreIME_Swap", "Đảo phím\n(hcọ)"),
        ("2_Broken_Telex_QWERTY", "Vỡ Telex+QWERTY\n(dduowch)"),
        ("3_Raw_Telex_VNI", "Telex/VNI thô\n(chuaw, ho5c)"),
        ("4_Delayed_Modifier", "Trễ phím/VIQR\n(daud, lam`)"),
        ("5_Expressive_Repeat", "Kéo dài phím\n(mafff)"),
        ("6_Reverse_IME_English", "Telex trên tiếng Anh\n(mêting, fêdback)"),
        ("7_Lazy_Unaccented", "Gõ lười mất dấu\n(xin chao)"),
        ("8_QWERTY_Char_Slip", "Trượt/Thiếu phím\n(đock, đốối)"),
    ]

    mat = np.zeros((len(present), len(phenom_cols)))
    for r_i, (m_k, _) in enumerate(present):
        for c_i, (p_k, _) in enumerate(phenom_cols):
            mat[r_i, c_i] = v2_res[m_k]["phenomena_raw"][p_k]["recall_pct"]

    fig, ax = plt.subplots(figsize=(13.2, 5.4), dpi=300)
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=[c[1] for c in phenom_cols],
        yticklabels=[m[1] for m in present],
        cbar_kws={"label": "Tỷ lệ khôi phục đúng - Recall (%)"},
        linewidths=0.8,
        ax=ax,
    )
    ax.set_title("Phân rã Tỷ lệ Khôi phục (Recall %) theo 8 Hiện tượng Nhiễu Gõ phím Thực tế", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig7_phenomenon_recall_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig8_rq5_deployment_optimization(rq5_data: dict, out_dir: Path) -> None:
    if not rq5_data:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=300)

    backends = [
        ("CPU_FP32", "CPU Laptop\n(FP32)"),
        ("CPU_INT8_Dynamic", "CPU Laptop\n(INT8 Quantized)"),
        ("GPU_BF16_Tight_SDPA", "GPU RTX 2050\n(BF16 + SDPA)"),
        ("GPU_BF16_Daemon_With_Gate", "GPU Daemon\n(+ Pre-Screen Gate)"),
    ]
    models = [
        ("lazykb_flagship_small_v3", "Flagship-v3-Small (132M)", "#2563eb"),
        ("lazykb_flagship_base_v3", "Flagship-v3-Base (226M)", "#059669"),
    ]

    x = np.arange(len(backends))
    w = 0.34

    for idx, (m_k, m_lbl, col) in enumerate(models):
        if m_k not in rq5_data:
            continue
        p50s = [rq5_data[m_k][b_k]["p50_ms"] for b_k, _ in backends]
        mems = [rq5_data[m_k][b_k]["memory_mb"] for b_k, _ in backends]

        bars1 = ax1.bar(x + (idx - 0.5) * w, p50s, w, label=m_lbl, color=col)
        for b in bars1:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")

        bars2 = ax2.bar(x + (idx - 0.5) * w, mems, w, label=m_lbl, color=col)
        for b in bars2:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"{b.get_height():.0f} MB", ha="center", fontsize=8, fontweight="bold")

    ax1.axhline(100.0, linestyle="--", color="#dc2626", linewidth=1.3, label="Ngưỡng phản hồi tức thời (100 ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([b[1] for b in backends], fontweight="bold")
    ax1.set_ylabel("Độ trễ trung vị P50 (ms / câu) ↓")
    ax1.set_title("(a) Tối ưu hóa Độ trễ Suy luận Đa Nền tảng (RQ5)", fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([b[1] for b in backends], fontweight="bold")
    ax2.set_ylabel("Dung lượng Bộ nhớ Mô hình (RAM / VRAM MB) ↓")
    ax2.set_title("(b) Mức Chiếm dụng Bộ nhớ Khi Chạy Ngầm (RQ5)", fontweight="bold")
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig8_rq5_realtime_optimization.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    v2_res = json.loads((res_dir / "realworld_v2_results.json").read_text(encoding="utf-8"))
    bench_v2 = json.loads((res_dir / "main_benchmark_results_v2.json").read_text(encoding="utf-8"))
    plot_fig6_rq4_continual_and_pareto(v2_res, bench_v2, fig_dir)
    plot_fig7_phenomenon_heatmap(v2_res, fig_dir)
    print("Generated fig6 and fig7")

    rq5_path = res_dir / "rq5_deployment_optimization.json"
    if rq5_path.exists():
        rq5 = json.loads(rq5_path.read_text(encoding="utf-8"))
        plot_fig8_rq5_deployment_optimization(rq5, fig_dir)
        print("Generated fig8_rq5_realtime_optimization.png")


if __name__ == "__main__":
    main()
