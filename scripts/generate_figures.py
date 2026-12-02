"""Generates publication-quality figures (300 DPI) for RQ1, RQ2, and RQ3 from experimental JSON logs."""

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


def plot_fig1_tokenizer_fragmentation(frag_data: dict, out_dir: Path) -> None:
    models = ["BARTpho-syllable", "ViT5-base", "Qwen2.5-0.5B", "ByT5-small"]
    regimes = [
        ("1_clean", "Văn bản chuẩn\n(Clean)"),
        ("2_diacritic_drop", "Mất/Sai dấu\n(Diacritic Drop)"),
        ("3_pre_ime_swap_qwerty", "Đảo phím/QWERTY\n(hcọ, phảu)"),
        ("4_heavy_telex_deformity", "Vỡ Telex nặng\n(dduowch, nguwowif)"),
    ]
    colors = ["#2563eb", "#0ea5e9", "#f59e0b", "#dc2626"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    x = np.arange(len(models))
    width = 0.19
    for idx, (r_key, r_lbl) in enumerate(regimes):
        vals = [frag_data["models"][m][r_key]["fertility_tokens_per_word"] for m in models]
        bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=r_lbl, color=colors[idx], edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.07, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontweight="bold")
    ax1.set_ylabel("Số Token trung bình / Từ (Subword Fertility)")
    ax1.set_title("(a) Độ phân mảnh Token tuyệt đối theo mức nhiễu", fontweight="bold", pad=10)
    ax1.set_ylim(0, 6.2)
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel B: Relative sequence inflation vs clean
    r_labels_short = ["Clean", "Mất dấu", "Đảo phím/QWERTY", "Vỡ Telex nặng"]
    palette_m = {"BARTpho-syllable": "#1d4ed8", "ViT5-base": "#059669", "Qwen2.5-0.5B": "#d97706", "ByT5-small": "#dc2626"}
    markers_m = {"BARTpho-syllable": "o", "ViT5-base": "s", "Qwen2.5-0.5B": "^", "ByT5-small": "D"}

    for m in models:
        infl = [frag_data["models"][m][rk]["relative_inflation_vs_clean"] for rk, _ in regimes]
        ax2.plot(r_labels_short, infl, marker=markers_m[m], linewidth=2.4, markersize=7, label=m, color=palette_m[m])
        ax2.text(3.04, infl[-1], f"{infl[-1]:.2f}x", color=palette_m[m], fontweight="bold", va="center", fontsize=8.5)

    ax2.axhline(1.0, linestyle="--", color="#64748b", linewidth=1.0)
    ax2.set_ylabel("Hệ số phình chuỗi Token so với câu gốc (x lần)")
    ax2.set_title("(b) Tỷ lệ bùng nổ Subword (Tokenizer Fragmentation)", fontweight="bold", pad=10)
    ax2.set_xlim(-0.2, 3.45)
    ax2.set_ylim(0.7, 2.3)
    ax2.legend(frameon=True, fontsize=9, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_tokenizer_fragmentation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_rq1_noise_ablation(bench: dict, out_dir: Path) -> None:
    keys = ["nom_base", "vit5_naive_vsec", "vit5_lazykb"]
    labels = [
        "Nôm-Base\n(ViT5 Wiki+OCR)",
        "ViT5-base\n(Nhiễu ngẫu nhiên VSEC)",
        "ViT5-base\n(Nhiễu LazyKB Telex/QWERTY)",
    ]
    present = [(k, l) for k, l in zip(keys, labels) if k in bench]
    if len(present) < 2:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), dpi=300)
    palette = ["#64748b", "#f59e0b", "#10b981"]

    # Panel 1: Correction F1 on Mixed vs Heavy Telex
    suites_cf = [("test_conv_mixed", "Hội thoại thực tế"), ("test_heavy_telex", "Nhiễu Telex nặng")]
    x = np.arange(len(suites_cf))
    w = 0.24
    for i, (k, lbl) in enumerate(present):
        vals = [bench[k]["suites"][s]["raw"]["CF"] for s, _ in suites_cf]
        bars = axes[0].bar(x + (i - 1) * w, vals, w, label=lbl.replace("\n", " "), color=palette[i])
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([l for _, l in suites_cf], fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Correction F1 - CF (%) ↑")
    axes[0].set_title("(a) Chất lượng sửa lỗi (CF ↑)", fontweight="bold")

    # Panel 2: Style Preservation Rate (SPR)
    suites_spr = [("test_conv_mixed", "Hội thoại pha trộn"), ("test_clean_preservation", "Câu sạch giàu Teencode")]
    x2 = np.arange(len(suites_spr))
    for i, (k, lbl) in enumerate(present):
        vals = [bench[k]["suites"][s]["raw"]["SPR"] for s, _ in suites_spr]
        bars = axes[1].bar(x2 + (i - 1) * w, vals, w, color=palette[i])
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([l for _, l in suites_spr], fontweight="bold")
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Style Preservation Rate - SPR (%) ↑")
    axes[1].set_title("(b) Bảo toàn viết tắt & tiếng Anh (SPR ↑)", fontweight="bold")

    # Panel 3: Over-Correction Rate (OCR) — lower is better
    for i, (k, lbl) in enumerate(present):
        vals = [bench[k]["suites"][s]["raw"]["OCR"] for s, _ in suites_spr]
        bars = axes[2].bar(x2 + (i - 1) * w, vals, w, color=palette[i])
        for b in bars:
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels([l for _, l in suites_spr], fontweight="bold")
    max_ocr = max(bench[k]["suites"][s]["raw"]["OCR"] for k, _ in present for s, _ in suites_spr)
    axes[2].set_ylim(0, max(12.0, max_ocr * 1.25))
    axes[2].set_ylabel("Over-Correction Rate - OCR (%) ↓")
    axes[2].set_title("(c) Tỷ lệ sửa lố từ đúng (OCR ↓)", fontweight="bold")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.05), fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_rq1_noise_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_rq2_pareto(bench: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=300)
    color_map = {
        "nom_small": "#94a3b8",
        "nom_base": "#475569",
        "vit5_naive_vsec": "#f59e0b",
        "bartpho_lazykb": "#2563eb",
        "vit5_lazykb": "#059669",
        "byt5_lazykb": "#dc2626",
        "qwen25_lazykb": "#7c3aed",
    }
    short_names = {
        "nom_small": "Nôm-Small",
        "nom_base": "Nôm-Base",
        "vit5_naive_vsec": "ViT5 (Naive-VSEC)",
        "bartpho_lazykb": "BARTpho (LazyKB)",
        "vit5_lazykb": "ViT5 (LazyKB)",
        "byt5_lazykb": "ByT5 (LazyKB)",
        "qwen25_lazykb": "Qwen2.5-0.5B (LazyKB)",
    }
    offsets_a = {
        "nom_small": (-62, 6),
        "nom_base": (8, 5),
        "vit5_naive_vsec": (8, 4),
        "bartpho_lazykb": (8, 4),
        "vit5_lazykb": (10, -11),
        "byt5_lazykb": (10, -6),
        "qwen25_lazykb": (-125, -16),
    }
    offsets_b = {
        "nom_small": (8, 4),
        "nom_base": (-68, 6),
        "vit5_naive_vsec": (10, -10),
        "bartpho_lazykb": (-15, 10),
        "vit5_lazykb": (8, 5),
        "byt5_lazykb": (10, -4),
        "qwen25_lazykb": (-125, -16),
    }

    for k, item in bench.items():
        if "test_conv_mixed" not in item["suites"]:
            continue
        hw = item["suites"]["test_conv_mixed"]["hardware"]
        lat = hw["latency_p50_ms"]
        vram = hw["peak_vram_mb"]
        cf_conv = item["suites"]["test_conv_mixed"]["raw"]["CF"]
        cf_heavy = item["suites"]["test_heavy_telex"]["raw"]["CF"]

        size = max(100, vram * 0.25)
        c = color_map.get(k, "#334155")
        lbl = f"{short_names.get(k, k)} ({vram:.0f} MB VRAM)"

        ax1.scatter(lat, cf_conv, s=size, color=c, alpha=0.88, edgecolors="black", linewidth=1.1, label=lbl)
        ax1.annotate(short_names.get(k, k), (lat, cf_conv), xytext=offsets_a.get(k, (6, 5)), textcoords="offset points", fontsize=8.5, fontweight="bold")

        ax2.scatter(lat, cf_heavy, s=size, color=c, alpha=0.88, edgecolors="black", linewidth=1.1)
        ax2.annotate(short_names.get(k, k), (lat, cf_heavy), xytext=offsets_b.get(k, (6, 5)), textcoords="offset points", fontsize=8.5, fontweight="bold")

    ax1.set_xlim(0, 5100)
    ax1.set_ylim(12, 56)
    ax1.set_xlabel("Độ trễ suy luận đơn câu trung vị P50 (ms / câu) ↓")
    ax1.set_ylabel("Correction F1 (%) trên Test-Conv-Mixed ↑")
    ax1.set_title("(a) Cân bằng Chất lượng – Tốc độ (Hội thoại thực tế)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8, title="Mô hình (Inference VRAM)", frameon=True)

    ax2.set_xlim(0, 5100)
    ax2.set_ylim(5, 49)
    ax2.set_xlabel("Độ trễ suy luận đơn câu trung vị P50 (ms / câu) ↓")
    ax2.set_ylabel("Correction F1 (%) trên Test-Heavy-Telex ↑")
    ax2.set_title("(b) Cân bằng Chất lượng – Tốc độ (Nhiễu Telex biến dạng nặng)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_rq2_pareto_quality_latency.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_rq3_context_and_guardrail(rq3: dict, bench: dict, out_dir: Path) -> None:
    if not rq3:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)

    order = [k for k in ["bartpho_lazykb", "vit5_lazykb", "byt5_lazykb", "qwen25_lazykb", "nom_base"] if k in rq3]
    names = {
        "bartpho_lazykb": "BARTpho (LazyKB)",
        "vit5_lazykb": "ViT5 (LazyKB)",
        "byt5_lazykb": "ByT5 (LazyKB)",
        "qwen25_lazykb": "Qwen2.5-0.5B (LazyKB)",
        "nom_base": "Nôm-Base",
    }
    colors = {
        "bartpho_lazykb": "#2563eb",
        "vit5_lazykb": "#059669",
        "byt5_lazykb": "#dc2626",
        "qwen25_lazykb": "#7c3aed",
        "nom_base": "#64748b",
    }

    ctx_labels = ["Cô lập 2 từ lỗi\n(0 ngữ cảnh)", "Cửa sổ cục bộ\n(±2 từ kề)", "Toàn câu hội thoại\n(Full Context)"]
    v_shifts = {"qwen25_lazykb": 1.4, "nom_base": -2.2, "vit5_lazykb": 1.2, "byt5_lazykb": 1.2, "bartpho_lazykb": -1.8}
    for k in order:
        y = [
            rq3[k]["isolated_2word"]["overall_span_exact_acc"],
            rq3[k]["local_window_pm2"]["overall_span_exact_acc"],
            rq3[k]["full_sentence_raw"]["overall_span_exact_acc"],
        ]
        ax1.plot(ctx_labels, y, marker="o", linewidth=2.4, markersize=7, label=names[k], color=colors[k])
        for xi, yi in enumerate(y):
            ax1.text(xi, max(0.3, yi + v_shifts.get(k, 1.0)), f"{yi:.1f}%", ha="center", fontsize=8, color=colors[k], fontweight="bold")

    ax1.set_ylabel("Độ chính xác khôi phục cụm 2 từ lỗi liên tiếp (%) ↑")
    ax1.set_title("(a) Tác động của Độ rộng Ngữ cảnh (RQ3)", fontweight="bold")
    ax1.set_ylim(-2, 36)
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel B: SPR Raw vs Guarded on Clean Preservation Suite
    g_keys = [k for k in ["nom_base", "bartpho_lazykb", "vit5_lazykb", "byt5_lazykb", "qwen25_lazykb"] if k in bench]
    x = np.arange(len(g_keys))
    w = 0.34
    raw_spr = [bench[k]["suites"]["test_clean_preservation"]["raw"]["SPR"] for k in g_keys]
    grd_spr = [bench[k]["suites"]["test_clean_preservation"]["guarded"]["SPR"] for k in g_keys]

    b1 = ax2.bar(x - w / 2, raw_spr, w, label="Raw SLM Output", color="#f97316")
    b2 = ax2.bar(x + w / 2, grd_spr, w, label="+ Selective Guardrail", color="#059669")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([names[k].replace(" (LazyKB)", "\n(LazyKB)") for k in g_keys], fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Style Preservation Rate - SPR (%) ↑")
    ax2.set_title("(b) Hiệu quả Bảo toàn Thực thể & Chống Sửa lố", fontweight="bold")
    ax2.legend(frameon=True, fontsize=9, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_rq3_context_and_guardrail.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_cross_suite_heatmap(bench: dict, out_dir: Path) -> None:
    keys = [k for k in ["nom_small", "nom_base", "vit5_naive_vsec", "bartpho_lazykb", "vit5_lazykb", "byt5_lazykb", "qwen25_lazykb"] if k in bench]
    row_labels = [bench[k]["label"] for k in keys]
    col_specs = [
        ("test_conv_mixed", "CF", "Conv-Mixed\nCF (%)"),
        ("test_conv_mixed", "SPR", "Conv-Mixed\nSPR (%)"),
        ("test_heavy_telex", "CF", "Heavy-Telex\nCF (%)"),
        ("test_clean_preservation", "ExactMatch", "Clean-Chat\nExact (%)"),
        ("test_vsec_real", "CF", "VSEC-Real\nCF (%)"),
    ]
    mat = np.zeros((len(keys), len(col_specs)))
    for r_i, k in enumerate(keys):
        for c_i, (s_name, m_name, _) in enumerate(col_specs):
            mat[r_i, c_i] = bench[k]["suites"][s_name]["guarded"][m_name]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=[c[2] for c in col_specs],
        yticklabels=row_labels,
        cbar_kws={"label": "Điểm số (%)"},
        linewidths=0.8,
        ax=ax,
    )
    ax.set_title("Ma trận Tổng hợp Hiệu năng trên 4 Bộ Kiểm thử (Guarded SLM)", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_cross_suite_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    frag = json.loads((res_dir / "tokenizer_fragmentation.json").read_text(encoding="utf-8"))
    plot_fig1_tokenizer_fragmentation(frag, fig_dir)
    print("Generated fig1_tokenizer_fragmentation.png")

    bench_path = res_dir / "main_benchmark_results.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        plot_fig2_rq1_noise_ablation(bench, fig_dir)
        plot_fig3_rq2_pareto(bench, fig_dir)
        plot_fig5_cross_suite_heatmap(bench, fig_dir)
        print("Generated fig2, fig3, fig5")

        rq3_path = res_dir / "rq3_context_ablation_results.json"
        if rq3_path.exists():
            rq3 = json.loads(rq3_path.read_text(encoding="utf-8"))
            plot_fig4_rq3_context_and_guardrail(rq3, bench, fig_dir)
            print("Generated fig4_rq3_context_and_guardrail.png")


if __name__ == "__main__":
    main()
