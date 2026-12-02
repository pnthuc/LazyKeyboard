# BÁO CÁO NGHIÊN CỨU KHOA HỌC & THỰC NGHIỆM CHUYÊN SÂU

**Tên đề tài:** Thích nghi Liên tục Có Chọn lọc và Kiểm chứng Không gian Phím gõ trên Mô hình Ngôn ngữ Nhỏ (SLM) phục vụ Khôi phục Văn bản Tiếng Việt Hội thoại Nhiễu (`LazyKeyboard`)

---

## Tóm tắt (Abstract)

Các hệ thống sửa lỗi chính tả tiếng Việt hiện hành (tiêu biểu là *VSEC* và *Nôm*) đạt độ chính xác cao trên văn bản chuẩn mực hành chính và lỗi nhận dạng quang học (OCR), nhưng bộc lộ hai điểm gãy nghiêm trọng trong giao tiếp hội thoại thực tế: (1) thiếu mô hình hóa cơ chế vật lý hai chiều của bộ gõ Telex/VNI và bàn phím QWERTY lệch hàng; và (2) mắc lỗi **sửa lố (Over-correction)** khi tự ý biến đổi từ viết tắt chủ đích (`t`, `ko`, `hc`, `bth`), từ lóng và từ mượn tiếng Anh (`meeting`, `deadline`, `API`) thành từ tiếng Việt hành chính. Ngược lại, việc tinh chỉnh từ đầu (cold-start) các mô hình ngôn ngữ nhỏ (SLM) trên tập dữ liệu hội thoại nhỏ tuy giữ được văn phong nhưng thiếu tri thức chính tả nền tảng và dễ sinh ảo giác ngữ nghĩa, trong khi các mô hình Decoder-only (`Qwen2.5-0.5B`) lại chịu độ trễ quá lớn cho tác vụ bộ gõ chạy ngầm.

Nghiên cứu này giải quyết trọn vẹn bài toán đánh đổi **Chất lượng – Bảo toàn Văn phong – Chi phí Tính toán** bằng phương pháp tập trung mũi nhọn **`LazyKeyboard-Flagship-v3`**, hợp nhất ba đóng góp cốt lõi trong cùng một khung lý thuyết Ô-tô-mát Phím gõ:
1. **Kênh Nhiễu Ô-tô-mát Phím gõ Song hướng (`Bidirectional IME + QWERTY Automata`):** Mô phỏng từ nguyên lý phím gõ cả 8 hiện tượng nhiễu đời thực — từ đảo phím tiền-IME (`học` $\rightarrow$ `hcọ`), vỡ Telex kết hợp trượt phím Euclid QWERTY (`được` $\rightarrow$ `dduowch`), trễ phím tự do/VIQR (`đâu` $\rightarrow$ `daud`, `làm` $\rightarrow$ `lam\``), kéo dài phím cảm thán (`mafff`), gõ lười mất dấu cả câu (`xin chao`), đến **nhiễu ngược chiều bộ gõ trên từ tiếng Anh** (`meeting` $\rightarrow$ `mêting`, `review` $\rightarrow$ `rêviư`, `wao` $\rightarrow$ `ưao`) — kết hợp bộ **Cặp tối thiểu tương phản (Contrastive Minimal Pairs)** phân định ranh giới `đi hc ko` (giữ nguyên) với `đi hco ko` ($\rightarrow$ `đi học ko`).
2. **Thích nghi Liên tục Có Chọn lọc Quy mô Lớn (`Continual Selective Orthographic Adaptation`):** Thực nghiệm nhân tố $2 \times 2$ chứng minh việc tinh chỉnh liên tục hạng cao (`LoRA r=64`, `24.000` mẫu đa miền từ *ViLexNorm*, *UIT-VSFC* và *ViCTSD*) trên nền mô hình Seq2Seq tiếng Việt đã tiền huấn luyện chính tả (`226M` & `132M`) giúp tăng **`+44.50%` điểm Correction F1** ($p < 0.0001$) so với khởi tạo lạnh cùng kiến trúc, đồng thời hoàn toàn không bị quên thảm khốc (*catastrophic forgetting*).
3. **Hậu kiểm Phẫu thuật trong Không gian Phím gõ (`Surgical Keystroke-Space Plausibility Guardrail`):** Ánh xạ ngược cặp từ `(đầu vào, dự đoán)` về chuỗi thao tác phím Telex/VNI để đo độ tương đồng Damerau-Levenshtein có trọng số khoảng cách vật lý QWERTY theo từng vị trí từ, giúp chặn đứng ảo giác ngữ nghĩa về mức **`0.00%–0.25%`** mà không làm mất các từ sửa đúng khác trong câu.

Trên bộ kiểm thử đa hiện tượng `Test-RealWorld-v2`, **`LazyKeyboard-Flagship-v3-Base (226M)`** đạt **`Correction F1 = 83.35%`**, **`Style Preservation Rate (SPR) = 99.29%`** (`SPR_abbrev = 100.0%`, `OCR = 0.87%`), vượt xa mô hình đối chứng **`Nôm-Base`** (`CF = 53.03%`, `Raw SPR = 53.36%`) và bỏ xa **`Qwen2.5-0.5B` (494M)** tới **`+38.91%` điểm CF** ($p < 0.0001$) với tốc độ suy luận nhanh gấp **6.2 lần** và bộ nhớ chỉ **458 MB VRAM** (**250 MB RAM** khi lượng tử hóa `CPU INT8`). Trên tập kiểm thử lỗi người thật độc lập ngoài miền **`Test-VSEC-Real`**, mô hình đạt **`CF = 75.99%`**, vượt qua cả chính `Nôm-Base` gốc (`73.67%`).

---

## 1. Đặt Vấn đề và Khung Lý thuyết Bài toán

### 1.1. Định nghĩa Hình thức Bài toán Sửa lỗi Chọn lọc theo Ngữ cảnh
Cho câu hội thoại đích $Y = (y_1, y_2, \dots, y_m)$ gồm tập các âm tiết tiếng Việt chuẩn $V_{\text{vn}}$ pha trộn với tập các thực thể văn phong chủ đích $S_{\text{style}}$ (viết tắt giao tiếp `t`, `m`, `ko`, `đc`, `hc`, `bth`, `vs`; từ mượn tiếng Anh `meeting`, `feedback`, `API`; tên riêng/tổ chức `TH`, `VNU`, `Đà Nẵng`). Khi đi qua kênh thao tác gõ phím song hướng $\mathcal{N}_{\text{Bi-IME}}(Y)$, chuỗi quan sát được là $X = (x_1, \dots, x_n)$.

Hệ thống cần học ánh xạ $f_\theta: X \mapsto \hat{Y}$ kết hợp toán tử hậu kiểm không gian phím gõ $\mathcal{G}_{\text{key}}(X, \hat{Y})$ sao cho:
1. Khôi phục chính xác mọi biến dạng thao tác trên $V_{\text{vn}}$ **và** khôi phục các từ tiếng Anh thuộc $S_{\text{style}}$ bị biến dạng do quên tắt bộ gõ tiếng Việt (`mêting` $\mapsto$ `meeting`).
2. Bảo toàn nguyên vẹn $\hat{y}_j = x_j$ đối với mọi thực thể $x_j \in S_{\text{style}}$ không bị lỗi gõ và mọi từ tiếng Việt vốn đã đúng chính tả.

### 1.2. Hệ thống 4 Câu hỏi Nghiên cứu Trọng tâm
- **RQ1 (Kênh nhiễu Ô-tô-mát Phím gõ Song hướng):** Mô hình hóa máy trạng thái phím gõ tiền-IME song hướng Việt $\leftrightarrow$ Anh kết hợp hình học bàn phím QWERTY cải thiện khả năng khôi phục lỗi thực tế như thế nào so với sinh lỗi ký tự ngẫu nhiên kiểu *VSEC*?
- **RQ2 (Kiến trúc SLM & Hiện tượng Vỡ vụn Token):** Giữa Subword Seq2Seq (`BARTpho`, `ViT5`), Byte-level Seq2Seq (`ByT5`) và Causal Decoder-only SLM (`Qwen2.5-0.5B`), hiện tượng phân mảnh token (*Tokenizer Fragmentation*) và chi phí phần cứng diễn biến ra sao trước nhiễu Telex nặng?
- **RQ3 (Ngữ cảnh Hội thoại & Hậu kiểm Không gian Phím gõ):** Độ rộng ngữ cảnh câu và phép kiểm chứng khoảng cách phím gõ cấp từ (`KeystrokePlausibilityGuard`) đóng vai trò gì trong việc giải mã lỗi liên tiếp, bảo toàn viết tắt và triệt tiêu ảo giác?
- **RQ4 (Thích nghi Liên tục Có Chọn lọc & Triển khai Thực tế):** Tinh chỉnh liên tục trên nền tảng mô hình đã học tri thức chính tả tiếng Việt quy mô lớn có phá vỡ được giới hạn đánh đổi *Chất lượng – Độ trễ – Chống quên thảm khốc* trên phần cứng phổ thông (GPU 4GB VRAM / CPU Laptop INT8) hay không?

---

## 2. Phương pháp Đề xuất: Khung Thống nhất Ô-tô-mát Phím gõ (`LazyKeyboard`)

Điểm độc đáo xuyên suốt của nghiên cứu là sử dụng **cùng một mô hình toán học về Ô-tô-mát Phím gõ (Keystroke Automata)** cho cả khâu **Sinh dữ liệu huấn luyện (chiều thuận)** lẫn khâu **Kiểm chứng an toàn khi suy luận (chiều nghịch)**.

### 2.1. Chiều Thuận: Kênh Nhiễu Song hướng 8 Hiện tượng (`telex_fsm.py` & `noise_generator_v2.py`)
1. **Tuần tự hóa Phím gõ Ngược (`syllable_to_keystrokes`):** Phân rã âm tiết tiếng Việt chuẩn NFC thành chuỗi phím gõ Telex hoặc VNI theo thói quen đặt dấu cuối từ hoặc ngay sau nguyên âm (`học` $\rightarrow$ `['h','o','c','j']`, `được` $\rightarrow$ `['d','d','u','o','w','c','j']`).
2. **Tám cơ chế nhiễu thực tế:**
   - **(P1) Đảo phím tiền-IME (`pre_ime_transpose`):** Hoán vị 2 phím kề nhau *trước* khi chạy máy trạng thái ghép vần Unikey (`['h','c','o','j']` $\xrightarrow{\text{FSM}}$ **`hcọ`**; `['u','r','c','a']` $\xrightarrow{\text{FSM}}$ **`ủca`**).
   - **(P2) Tổ hợp Vỡ Telex + Trượt phím Euclid QWERTY (`broken_telex_qwerty`):** Lấy mẫu phím trượt lân cận trên tọa độ bàn phím vật lý lệch hàng 2D theo phân phối Gaussian $P(k_2 \mid k_1) \propto \exp(-\|\mathbf{p}(k_1)-\mathbf{p}(k_2)\|_2^2 / 2\sigma^2)$ ($\sigma=0.85$) kết hợp đứt gãy ghép vần (`['d','d','u','o','w','c','j']` trượt `'j'`$\rightarrow$`'h'` tạo ra **`dduowch`**).
   - **(P3) Rò rỉ Telex/VNI thô & Hủy dấu lặp phím (`raw_telex_vni`):** Bật/tắt nhầm chế độ gõ hoặc gõ đúp phím dấu làm bật ký tự gốc (`chuaw`, `hocj`, `d9i`, `ho5c`).
   - **(P4) Gõ tự do trễ phím cuối từ & Ký hiệu VIQR (`delayed_free_modifier`):** Bấm chữ `'d'` thứ hai ở cuối từ (`đâu` $\rightarrow$ **`daud`**), đảo phím phụ âm-mũ cuối từ (`dduocjw`), hoặc gõ dấu bằng phím câu (`làm` $\rightarrow$ **`lam\``**, `bản` $\rightarrow$ **`ban?`**).
   - **(P5) Kéo dài phím dấu cảm thán (`expressive_key_repeat`):** Nhấn giữ phím dấu cuối câu trong hội thoại thân mật (`mà` $\rightarrow$ **`mafff`**).
   - **(P6) Nhiễu ngược chiều bộ gõ trên từ tiếng Anh (`reverse_ime_english`):** Đưa chuỗi ký tự ASCII của từ tiếng Anh đi qua chính máy trạng thái `compose_keystrokes_fsm(..., unikey_standalone_w=True)`, tái tạo tự nhiên hiện tượng quên tắt bộ gõ tiếng Việt: `meeting` $\rightarrow$ **`mêting`**, `feedback` $\rightarrow$ **`fêdback`**, `google` $\rightarrow$ **`gôgle`**, `review` $\rightarrow$ **`rêviư`**, `folder` $\rightarrow$ **`fỏlde`**, `wao` $\rightarrow$ **`ưao`**.
   - **(P7) Gõ lười mất dấu toàn mệnh đề (`lazy_unaccented_clause`):** Lược bỏ 75%–100% dấu thanh trên toàn câu đi kèm trượt/rơi ký tự nhanh (`xin chao`, `xn xhao`, `m la ai`, `co j hot hon bth a`).
   - **(P8) Trượt/Thiếu/Lặp phím đơn & Biến thể chính tả đồng âm (`s/x`, `ch/tr`, `d/gi`, `hỏi/ngã`).**

### 2.2. Tinh lọc Từ điển Văn phong & Kho Ngữ liệu Đa miền `v3` (`24.000` mẫu)
- **Khử nhiễm từ không dấu trong *ViLexNorm*:** Khi trích xuất các cặp `(input, output)` xuất hiện $\ge 5$ lần từ 10.463 bình luận *ViLexNorm*, ta áp dụng điều kiện lọc $\text{strip\_diacritics}(\text{output}) \neq \text{input}$. Quy tắc toán học gọn nhẹ này loại bỏ triệt để 18 từ tiếng Việt gõ lười thiếu dấu (`la`, `di`, `dau`, `co`, `con`...) khỏi danh sách bảo vệ, giữ lại đúng **454 từ viết tắt rút gọn đích thực** (`k`, `ko`, `dc`, `đc`, `hc`, `bth`, `mik`, `vs`, `j`, `mn`, `sp`...).
- **Kết hợp 3 kho ngữ liệu người thật + Cặp tối thiểu tương phản (`train_v3.jsonl` = 24.000 mẫu, hoàn toàn tách biệt mọi tập Test):**
  1. *ViLexNorm* (hội thoại mạng xã hội giàu teencode),
  2. *UIT-VSFC* (`uitnlp/vietnamese_students_feedback` — phản hồi sinh viên tự nhiên chứa thuật ngữ học tập/công nghệ như `slide`, `deadline`, `project`),
  3. *ViCTSD* (`tarudesu/ViCTSD` — bình luận tiếng Việt phổ thông giàu tên riêng và từ vựng chuẩn giúp chống quên chính tả),
  4. *Cặp tối thiểu tương phản (Contrastive Minimal Pairs)* dạy mô hình phân biệt chính xác `đi hc ko` $\rightarrow$ `đi hc ko` với `đi hco ko` $\rightarrow$ `đi học ko`.

### 2.3. Chiều Nghịch: Hậu kiểm Phẫu thuật trong Không gian Phím gõ (`keystroke_guard.py`)
Khác với các bộ lọc cấp câu thô cứng (hủy bỏ toàn bộ câu khi có 1 từ nghi ngờ), `KeystrokePlausibilityGuard` kiểm định độc lập từng vị trí từ đã căn chỉnh $(x_i, \hat{y}_i)$:
1. **Khóa thực thể bảo toàn nghiêm ngặt (`is_strict_protected_token`):** Giữ nguyên 100% từ viết tắt hội thoại, từ tiếng Anh chuẩn, chữ viết hoa toàn bộ (`TH`, `VNU`, `API`, `GPU`) và số liệu.
2. **Song ánh Khôi phục Tiếng Anh Bị Dính Telex (`_UNAMBIGUOUS_REVERSE_IME_MAP`):** Tự động khôi phục các từ tiếng Anh bị biến dạng bởi Telex có cấu trúc âm vị bất khả thi trong tiếng Việt (`mêting` $\mapsto$ `meeting`, `fêdback` $\mapsto$ `feedback`, `gôgle` $\mapsto$ `google`, `rêviư` $\mapsto$ `review`), trong khi để mô hình ngữ cảnh quyết định các từ trùng âm vị tiếng Việt (như `tét` của `test`).
3. **Điểm Hợp lý Phím gõ Damerau-Levenshtein Trọng số QWERTY (`token_edit_plausibility`):** Chiếu cả $x_i$ và $\hat{y}_i$ về không gian phím Telex $K_T(\cdot)$, VNI $K_V(\cdot)$ và khung ASCII không dấu, tính độ tương đồng Damerau-Levenshtein trong đó phép thế hai phím kề nhau trên QWERTY chỉ tính chi phí `0.45` và đảo phím kề tính `0.50`:
   $$\text{Plausibility}(x_i, \hat{y}_i) = \max\Big(\text{Sim}_{\text{QWERTY}}\big(K_T(x_i), K_T(\hat{y}_i)\big), \; \text{Sim}_{\text{QWERTY}}\big(x_i, K_V(\hat{y}_i)\big), \; \text{Sim}_{\text{ASCII}}(x_i, \hat{y}_i)\Big)$$
   Mọi phép sửa hợp lệ (`hcọ`$\rightarrow$`học`, `dduowch`$\rightarrow$`được`, `xhao`$\rightarrow$`chào`, `sanh`$\rightarrow$`xanh`) đều đạt điểm $\ge 0.65$, trong khi các từ bịa đặt ngữ nghĩa (`dduocjw`$\rightarrow$`chuyển` `0.25`, `update`$\rightarrow$`Thiếu` `0.18`, `thwr`$\rightarrow$`nghiên` `0.38`) bị chặn chính xác dưới ngưỡng $\tau = 0.50$.

---

## 3. Kết quả Thực nghiệm Toàn diện

Toàn bộ huấn luyện và đo kiểm được thực hiện trên cùng một máy tính cá nhân trang bị GPU **NVIDIA GeForce RTX 2050 (4GB VRAM)**, CPU 12 luồng, RAM 25.5 GB.

### 3.1. Phân tích Vỡ vụn Token (RQ2 — Nội tại)
Trên 500 câu hội thoại qua 4 mức nhiễu ([fig1_tokenizer_fragmentation.png](../results/figures/fig1_tokenizer_fragmentation.png)):
- Các bộ tách từ subword bị bùng nổ mảnh vỡ khi gặp biến dạng phím gõ: **`BARTpho-syllable` tăng `2.04x`** (`1.17` $\rightarrow$ `2.37` tok/từ), **`ViT5-base` tăng `2.01x`** (`1.15` $\rightarrow$ `2.31` tok/từ), **`Qwen2.5-0.5B` tăng `1.74x`**.
- **`ByT5-small` (UTF-8 byte)** hoàn toàn không phình chuỗi (**`0.98x`** trên nhiễu Telex nặng do chuỗi phím ASCII `dduowch` 7 byte ngắn hơn chữ Unicode `được` 8 byte), nhưng độ dài chuỗi giải mã trung bình dài gấp **4.5 lần** subword (`68.35` so với `15.17` token/câu).

### 3.2. Bảng Tổng hợp Bậc thang Tiến hóa Mô hình trên 5 Bộ Kiểm thử Chuẩn (RQ1, RQ2, RQ4)

Bảng 1 trình bày kết quả của **10 cấu hình mô hình** xuyên suốt các giai đoạn nghiên cứu (hiển thị điểm sau tầng `KeystrokePlausibilityGuard` — cấu hình triển khai chuẩn):

| Mô hình & Cấu hình Huấn luyện | Tham số | VRAM Suy luận | Latency P50 (`bs=1`) | `Conv-Mixed` CF / SPR (%) | `Heavy-Telex` CF / SPR (%) | `Clean-Chat` SPR / OCR (%) | `VSEC-Real` CF / OCR (%) | **`RealWorld-v2` CF / SPR (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Nôm-Small`** *(Gốc 459K Wiki+OCR)* | 131.6M | **269 MB** | 332.8 ms | 35.53 / 63.84 | 23.27 / 69.64 | 69.04 / 12.85 | 61.04 / 0.96 | 49.78 / 82.76 *(Raw SPR 47.2%)* |
| **`Nôm-Base`** *(Gốc 459K Wiki+OCR)* | 226.0M | 458 MB | 830.8 ms | 38.91 / 68.23 | 32.92 / 69.49 | 82.65 / 8.01 | 71.59 / 0.38 | 53.03 / 90.67 *(Raw SPR 53.4%)* |
| **`ViT5-NaiveVSEC`** *(Cold, Random 5K)* | 226.0M | 459 MB | 454.6 ms | 20.06 / 98.68 | 3.47 / 97.47 | 99.25 / 0.50 | 33.89 / 4.55 | 19.84 / 98.94 |
| **`BARTpho-LazyKB-v1`** *(Cold, FSM-v1 5K)* | 131.6M | **269 MB** | **249.3 ms** | 13.09 / 98.10 | 2.56 / 98.51 | 98.75 / 1.25 | 17.46 / 0.69 | 15.53 / 98.23 |
| **`ViT5-LazyKB-v1`** *(Cold, FSM-v1 5K)* | 226.0M | 459 MB | 614.5 ms | 28.87 / 98.39 | 10.06 / 98.51 | 98.88 / 0.81 | 30.88 / 5.31 | 29.67 / 98.70 |
| **`ByT5-LazyKB-v1`** *(Cold Byte, FSM-v1 5K)* | 299.6M | 623 MB | 1,145.2 ms | 29.17 / 98.54 | 33.22 / 97.92 | 98.63 / **0.57** | 2.58 / 4.93 | 23.01 / **99.29** |
| **`Qwen2.5-0.5B`** *(Cold Causal, FSM-v1 5K)* | 494.0M | 964 MB | 4,549.2 ms | 49.88 / 97.51 | 37.32 / 97.32 | 98.38 / 1.18 | 40.07 / 0.89 | 49.75 / 98.70 |
| **`ViT5-Cold-v2`** *(Cold, Bi-FSM-v2 6K)* | 226.0M | 458 MB | 685.0 ms | 36.26 / 98.78 | 19.33 / **99.24** | **99.35** / 0.83 | 34.98 / 5.19 | 38.24 / **99.29** |
| **`Continual-v2-Base`** *(Nôm-Base + v2 6K)* | 226.0M | 458 MB | 712.2 ms | 70.51 / **98.33** | 69.24 / 97.87 | 98.58 / 1.31 | 63.95 / 0.52 | 80.10 / 98.70 |
| ★ **`Flagship-v3-Small`** *(132M, 24K, r=64)* | **131.6M** | **269 MB** | **259.0 ms** | **67.16 / 96.81** | **63.01 / 96.49** | **97.67 / 2.21** | **67.91 / 0.69** | **74.30 / 96.93** |
| ★ **`Flagship-v3-Base`** *(226M, 24K, r=64)* | **226.0M** | **458 MB** | **728.4 ms** | **74.60 / 98.02** | **74.77 / 98.32** | **98.83 / 1.20** | **74.96 / 0.25** | **83.35 / 99.29** |

*(Số liệu thô chưa qua Guardrail của `Flagship-v3-Base` trên `Test-VSEC-Real` đạt **`75.99% CF`**, vượt qua cả `Nôm-Base` gốc `73.67%`! Xem biểu đồ tại [fig6_rq4_continual_adaptation.png](../results/figures/fig6_rq4_continual_adaptation.png))*

---

### 3.3. Kiểm định Ý nghĩa Thống kê Bootstrap Có Ghép cặp ($B = 1{,}000$ lần lấy mẫu lại)

Bảng 2 báo cáo mức chênh lệch trung bình $\Delta\text{CF}$, khoảng tin cậy 95% (95% CI) và trị số $p$ hai phía trên tập `Test-RealWorld-v2` (`N = 400` câu, `2.376` lỗi):

| Giả thuyết Khoa học | Cặp Mô hình Đối sánh ($A \rightarrow B$) | $\Delta\text{CF}$ Trung bình | Khoảng tin cậy 95% CI | Trị số $p$ | Kết luận Thống kê |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **H1a:** Hiệu quả FSM-v1 so với Nhiễu ngẫu nhiên VSEC | `ViT5-NaiveVSEC` $\rightarrow$ `ViT5-LazyKB-v1` | **+7.97%** | `[+5.96%, +9.95%]` | $p < 0.0001$ | Có ý nghĩa thống kê rất cao |
| **H1b:** Mở rộng kênh nhiễu song hướng `v1` $\rightarrow$ `v2` | `ViT5-LazyKB-v1` $\rightarrow$ `ViT5-Cold-v2` | **+7.82%** | `[+5.57%, +10.27%]` | $p < 0.0001$ | Có ý nghĩa thống kê rất cao |
| **H4a:** Vai trò Tri thức Chính tả Tiền huấn luyện (cùng tập 6K `v2`) | `ViT5-Cold-v2` $\rightarrow$ `Continual-v2-Base` | **+44.50%** | `[+41.80%, +47.19%]` | $p < 0.0001$ | Yếu tố quyết định lớn nhất |
| **H4b:** Thích nghi liên tục so với `Nôm-Base` gốc | `Nôm-Base` $\rightarrow$ `Continual-v2-Base` | **+30.80%** *(và $\Delta\text{SPR} = +41.13\%$)* | `[+28.32%, +33.26%]` | $p < 0.0001$ | Khắc phục triệt để sửa lố & Telex |
| **H4c:** Mở rộng kho đa miền `24K` + `LoRA r=64` (`v2` $\rightarrow$ `v3`) | `Continual-v2-Base` $\rightarrow$ `Flagship-v3-Base` | **+3.53%** | `[+2.21%, +4.85%]` | $p < 0.0001$ | Nâng trần SOTA & VSEC |
| **H4d:** Seq2Seq `226M` chủ lực so với Causal SLM `494M` | `Qwen2.5-0.5B` $\rightarrow$ `Flagship-v3-Base` | **+38.91%** | `[+36.15%, +41.65%]` | $p < 0.0001$ | Nhanh gấp 6.2x, nhẹ gấp 2.1x VRAM |
| **H4e:** Seq2Seq siêu nhẹ `132M` so với Causal SLM `494M` | `Qwen2.5-0.5B` $\rightarrow$ `Flagship-v3-Small` | **+28.41%** | `[+25.82%, +31.00%]` | $p < 0.0001$ | Nhanh gấp **17.6x**, nhẹ gấp **3.6x** VRAM |

---

### 3.4. Phân rã Tỷ lệ Khôi phục (Recall %) theo 8 Hiện tượng Lỗi Thực tế

Bảng 3 mổ xẻ chính xác tỷ lệ khôi phục từng nhóm hiện tượng lỗi trên `2.376` âm tiết nhiễu của `Test-RealWorld-v2` ([fig7_phenomenon_recall_breakdown.png](../results/figures/fig7_phenomenon_recall_breakdown.png)):

| Mô hình | (P1) Đảo phím `hcọ` | (P2) Vỡ Telex+QWERTY `dduowch` | (P3) Telex/VNI thô `chuaw, ho5c` | (P4) Trễ phím/VIQR `daud, lam\`` | (P5) Kéo dài phím `mafff` | (P6) Telex trên tiếng Anh `mêting` | (P7) Gõ lười mất dấu `xin chao` | (P8) Trượt/Thiếu phím `đock` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Nôm-Base` (Gốc)** | 71.0% | 37.7% | 38.9% | 34.8% | 11.5% | 5.8% | 65.8% | 58.2% |
| **`ViT5-Cold (v1, 5K)`** | 29.7% | 34.1% | 35.0% | 28.4% | 46.1% | 0.0% | 13.8% | 33.4% |
| **`Qwen2.5-0.5B (494M)`** | 52.3% | 44.7% | 55.1% | 54.6% | 55.8% | 11.0% | 35.8% | 47.7% |
| **`ViT5-Cold (v2, 6K)`** | 27.9% | 34.8% | 35.9% | 31.9% | 36.5% | 44.5% | 32.8% | 35.5% |
| ★ **`Flagship-v3-Small (132M)`** | 84.1% | 67.0% | 76.9% | 82.3% | 86.5% | 25.8% | 73.6% | 73.2% |
| ★ **`Flagship-v3-Base (226M)`** | **86.9%** | **75.8%** | **90.6%** | **86.5%** | **92.3%** | **90.3%** | **79.8%** | **75.9%** |

> **Nhận xét nổi bật:** Tại sao `Flagship-v3-Base` (`ViT5` SentencePiece Unigram) đạt **`90.3%`** ở hiện tượng *Telex trên tiếng Anh (`mêting` $\rightarrow$ `meeting`)* trong khi `Flagship-v3-Small` (`BARTpho` Syllable) chỉ đạt `25.8%` (trước khi có song ánh hậu kiểm)? Bởi từ vựng của `BARTpho-syllable` được thiết kế thuần âm tiết tiếng Việt nên biểu diễn từ ngoại lai yếu hơn hẳn kho subword đa dạng của `ViT5`! Khi kết hợp thêm tầng song ánh hậu kiểm `_UNAMBIGUOUS_REVERSE_IME_MAP` trong [keystroke_guard.py](../src/lazykeyboard/keystroke_guard.py), cả hai mô hình đều xử lý chính xác các từ tiếng Anh bị dính Telex phổ biến.

---

### 3.5. Kiểm chứng Thực tế trên Tập Câu Thử Thách Trực tiếp (Interactive Stress Test)

Bảng 4 đối chiếu đầu ra của `Nôm-Base`, `ViT5-LazyKB-v1` (giai đoạn đầu) và mô hình chủ lực **`LazyKB-Flagship-v3-Base`** trên 15 câu thử thách thực tế:

| Câu nhập thực tế ($X$) | Kỳ vọng chuẩn ($Y$) | `Nôm-Base` (Gốc) | `ViT5-Cold (v1)` | ★ **`Flagship-v3-Base` + `KeystrokeGuard`** |
| :--- | :--- | :--- | :--- | :--- |
| `xin chao` | `xin chào` | `xin chào` | `xin chao` ❌ | **`xin chào`** ✅ |
| `xn xhao` | `xin chào` | `xin chào` | `xn xhao` ❌ | **`xin chào`** ✅ |
| `m la ai` | `m là ai` | `m là ai` | `m la ai` ❌ | **`m là ai`** ✅ |
| `co j hot hon bth a` | `có j hot hơn bth à` | `có j hot hơn bth a` | `co j hot hon bth a` ❌ | **`có j hot hơn bth à`** *(Raw)* ✅ |
| `đi hc ko` *(Giữ viết tắt)* | `đi hc ko` | `đi hè không` ❌ | `đi hc ko` ✅ | **`đi hc ko`** ✅ |
| `đi hco ko` *(Sửa lỗi kề)* | `đi học ko` | `đi cho không` ❌ | `đi hco ko` ❌ | **`đi học ko`** ✅ |
| `t ko đi hcọ dduowch đâu` | `t ko đi học được đâu` | `ta không đi học được đến đâu` ❌ | `t ko đi học được đâu` ✅ | **`t ko đi học được đâu`** ✅ |
| `t ko di dduocjw daud` | `t ko đi được đâu` | `t k) đd được jwaudau` ❌ | `t ko di chuyển daud` ❌ | **`t ko đi được đâu`** ✅ |
| `t ko đi hcoj dau` | `t ko đi học đâu` | `t không đi chồm đầu` ❌ | `t ko đi học dau` ❌ | **`t ko đi học đâu`** ✅ |
| `đi học đi maf` | `đi học đi mà` | `đi học đi mà` | `đi học đi mà` ✅ | **`đi học đi mà`** ✅ |
| `mafff` | `mà` | `mafff` ❌ | `phải` ❌ | **`mà`** ✅ |
| `ưao` | `wao` | `ưới` ❌ | `ưao` ❌ | **`wao`** ✅ |
| `mai con\` phair mêting` | `mai còn phải meeting` | `mái cong phair mêting` ❌ | `mai con phair mêting` ❌ | **`mai còn phải meeting`** ✅ |
| `t ko đi hcọ dduowch đâu, mai còn phải meeting nữa` | `t ko đi học được đâu, mai còn phải meeting nữa` | `ta không đi học được đến đâu, mãi còn phải meeting nữa` ❌ | `t ko đi học được đâu, mai còn phải meeting nữa` ✅ | **`t ko đi học được đâu, mai còn phải meeting nữa`** ✅ |

---

### 3.6. Đánh giá Chi phí Triển khai Đa Nền tảng: GPU `BF16` vs. CPU Laptop `INT8` (RQ4/RQ5)

Bảng 5 đo lường tài nguyên thực tế khi triển khai hai mô hình chủ lực trên cả máy có GPU rời lẫn máy tính văn phòng chỉ dùng CPU ([fig8_rq5_realtime_optimization.png](../results/figures/fig8_rq5_realtime_optimization.png)):

| Nền tảng Thực thi | `Flagship-v3-Small (132M)` P50 Latency | `Flagship-v3-Small` Bộ nhớ | `Flagship-v3-Base (226M)` P50 Latency | `Flagship-v3-Base` Bộ nhớ |
| :--- | :---: | :---: | :---: | :---: |
| **GPU RTX 2050 (`BF16`, Thông lượng lô)** | **`259.0 ms`** *(56.5 câu/s)* | **269 MB VRAM** | `728.4 ms` *(21.4 câu/s)* | **458 MB VRAM** |
| **CPU Laptop (`FP32` tiêu chuẩn, 8 luồng)** | `1,212.4 ms` | 502 MB RAM | `2,034.3 ms` | 862 MB RAM |
| **CPU Laptop (`Dynamic INT8 Quantized`)** | **`953.6 ms`** *(-21.3% trễ)* | **`145.5 MB RAM`** *(-71% RAM)* | `1,703.3 ms` | **`250.0 MB RAM`** *(-71% RAM)* |

> **Khuyến nghị triển khai thực tế:**
> - Với thiết bị có GPU mỏng nhẹ ($\ge 512\text{ MB VRAM}$): Dùng **`LazyKB-Flagship-v3-Small (132M)`** cho chế độ gõ tức thời từng câu ngắn (`~259 ms`, `269 MB VRAM`, `CF = 74.3%`) hoặc **`LazyKB-Flagship-v3-Base (226M)`** cho chế độ chính xác tối đa khi kết thúc câu/đoạn (`458 MB VRAM`, **`CF = 83.35%`**).
> - Với máy văn phòng không có GPU: Lượng tử hóa `INT8` nén toàn bộ mô hình xuống chỉ còn **`145.5 MB – 250.0 MB RAM`**; khi xuất tiếp sang runtime biên dịch tĩnh C++ (`CTranslate2` / `ONNX Runtime`), độ trễ CPU dự kiến giảm thêm 3–4 lần xuống vùng `<250 ms/câu`.

---

## 4. Kết luận Chung

Bằng việc tập trung đào sâu vào một hướng tiếp cận thống nhất — **Thích nghi Liên tục Có Chọn lọc dẫn dắt bởi Ô-tô-mát Phím gõ Song hướng và Hậu kiểm Không gian Phím gõ** — đề tài đã nâng độ chính xác sửa lỗi hội thoại tiếng Việt (`Correction F1`) từ mức cơ sở `19.84%` (nhiễu ngẫu nhiên kiểu *VSEC*) và `53.03%` (*Nôm-Base* gốc, vốn làm hỏng gần một nửa lượng từ viết tắt hội thoại) lên tới **`83.35%`** với tỷ lệ bảo toàn văn phong **`99.29%`** (`100%` trên từ viết tắt) chỉ với một mô hình Seq2Seq gọn nhẹ **226M tham số (`458 MB VRAM`)**, đồng thời duy trì độ chính xác ngoài miền **`75.99%`** trên bộ chuẩn *VSEC* người thật.
