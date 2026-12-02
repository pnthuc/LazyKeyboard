# LazyKeyboard: Thích nghi Liên tục Có Chọn lọc & Kiểm chứng Không gian Phím gõ cho Sửa lỗi Tiếng Việt Hội thoại

Dự án nghiên cứu và thực nghiệm hoàn chỉnh về **Chuẩn hóa chọn lọc & Khôi phục văn bản tiếng Việt hội thoại nhiễu** (*Selective Contextual Vietnamese Typo Correction*) trên Mô hình Ngôn ngữ Nhỏ (SLM), đạt **`Correction F1 = 83.35%`** và **`Style Preservation Rate = 99.29%`** với dung lượng chỉ **`269–458 MB VRAM`** (`145–250 MB RAM` ở chế độ `CPU INT8`).

![Đột phá thích nghi liên tục RQ4 và đường biên Pareto Chất lượng – Độ trễ mới](results/figures/fig6_rq4_continual_adaptation.png)

## Đóng góp Khoa học Trọng tâm

1. **Kênh Nhiễu Ô-tô-mát Phím gõ Song hướng 8 Hiện tượng ([telex_fsm.py](src/lazykeyboard/telex_fsm.py), [noise_generator_v2.py](src/lazykeyboard/noise_generator_v2.py) — RQ1):**
   - Mô phỏng từ nguyên lý phím gõ cả hai chiều Việt $\leftrightarrow$ Anh: đảo phím tiền-IME (`hcọ`), vỡ Telex + trượt phím Euclid QWERTY (`dduowch`), Telex/VNI thô (`chuaw`, `ho5c`), trễ phím tự do/VIQR (`daud`, `lam\``), kéo dài phím cảm thán (`mafff`), gõ lười mất dấu cả câu (`xin chao`), trượt/thiếu ký tự (`xn xhao`), và **nhiễu ngược chiều bộ gõ trên từ tiếng Anh** (`meeting` $\rightarrow$ `mêting`, `feedback` $\rightarrow$ `fêdback`, `google` $\rightarrow$ `gôgle`, `review` $\rightarrow$ `rêviư`, `wao` $\rightarrow$ `ưao`).
2. **Thích nghi Liên tục Có Chọn lọc Đa miền Quy mô Lớn ([dataset_builder_v3.py](src/lazykeyboard/dataset_builder_v3.py) — RQ4):**
   - Khai thác 3 kho ngữ liệu người thật (*ViLexNorm*, *UIT-VSFC*, *ViCTSD*) kết hợp **Cặp tối thiểu tương phản** (`đi hc ko` $\rightarrow$ giữ nguyên vs. `đi hco ko` $\rightarrow$ `đi học ko`), tạo tập huấn luyện `24.000` mẫu hoàn toàn tách biệt với 5 bộ kiểm thử.
   - Mô hình chủ lực **`LazyKB-Flagship-v3-Base (226M, LoRA r=64)`** vượt `Qwen2.5-0.5B` **`+38.91%` điểm CF** ($p < 0.0001$) trên `Test-RealWorld-v2` và đạt **`75.99%` CF** trên tập lỗi người thật `Test-VSEC-Real` (không bị quên thảm khốc).
3. **Hậu kiểm Phẫu thuật trong Không gian Phím gõ ([keystroke_guard.py](src/lazykeyboard/keystroke_guard.py) — RQ3/RQ5):**
   - Kiểm chứng từng từ dự đoán bằng độ tương đồng Damerau-Levenshtein trọng số QWERTY trong không gian phím Telex/VNI kết hợp song ánh khôi phục từ tiếng Anh bị dính Telex, kéo tỷ lệ ảo giác về **`0.00%–0.25%`**.

![Phân rã tỷ lệ khôi phục (Recall %) theo 8 hiện tượng nhiễu gõ phím thực tế](results/figures/fig7_phenomenon_recall_breakdown.png)

---

## Cài đặt & Tái lập Thực nghiệm

> **Lưu ý:** Để tuân thủ giới hạn dung lượng của GitHub, các tệp trọng số `.safetensors` (`~4.48 GB`) đã được loại trừ trong `.gitignore` (chỉ giữ lại nhật ký hội tụ `models/*/training_stats.json`). Bạn có thể huấn luyện lại mô hình chủ lực bằng `scripts/run_flagship_v3_train.py` hoặc chạy thử trực tiếp với trọng số nền tảng Hugging Face (`nrl-ai/vn-spell-correction-base`).

```powershell
# 0. Khởi tạo môi trường ảo với uv
uv sync

# 1. Huấn luyện lại bộ đôi mô hình chủ lực Flagship-v3 (132M & 226M) nếu chưa có trọng số cục bộ
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts\run_flagship_v3_train.py

# 2. Chạy thử trực tiếp mô hình chủ lực ở chế độ tương tác
.\.venv\Scripts\python.exe -m lazykeyboard.cli

# Hoặc truyền câu cần sửa trực tiếp trên dòng lệnh:
.\.venv\Scripts\python.exe -m lazykeyboard.cli 'mai con` phair mêting'
# => mai còn phải meeting

.\.venv\Scripts\python.exe -m lazykeyboard.cli "t ko đi hcọ dduowch đâu, mai còn phải meeting nữa"
# => t ko đi học được đâu, mai còn phải meeting nữa

# 3. Chạy toàn bộ bộ kiểm thử đơn vị (20/20 tests)
.\.venv\Scripts\pytest.exe -v

# 4. Tái lập đánh giá toàn diện, kiểm định Bootstrap (B=1000) & xuất 8 biểu đồ 300 DPI
.\.venv\Scripts\python.exe scripts\evaluate_phase2_and_optimize.py
.\.venv\Scripts\python.exe scripts\generate_figures.py
.\.venv\Scripts\python.exe scripts\generate_figures_v2.py
```

---

## Tài liệu & Kết quả Chính

- Đề cương nghiên cứu: [docs/DE_CUONG_NGHIEN_CUU.md](docs/DE_CUONG_NGHIEN_CUU.md)
- Báo cáo khoa học đầy đủ: [docs/BAO_CAO_NGHIEN_CUU.md](docs/BAO_CAO_NGHIEN_CUU.md)
- Bảng số liệu tổng hợp các cấu hình mô hình: [results/main_benchmark_results_v2.csv](results/main_benchmark_results_v2.csv) & [results/realworld_v2_results.json](results/realworld_v2_results.json)
- Kiểm định ý nghĩa thống kê Bootstrap: [results/bootstrap_significance_tests.json](results/bootstrap_significance_tests.json)
- Đánh giá triển khai đa nền tảng (`CPU INT8` / `GPU BF16`): [results/rq5_deployment_optimization.json](results/rq5_deployment_optimization.json)
- Bộ 8 biểu đồ xuất bản (300 DPI): [results/figures/](results/figures/)
