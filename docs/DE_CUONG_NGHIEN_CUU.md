# ĐỀ CƯƠNG NGHIÊN CỨU KHOA HỌC (PHIÊN BẢN HOÀN CHỈNH)

**Tên đề tài:** Nghiên cứu và Tinh chỉnh Mô hình Ngôn ngữ Nhỏ (Small Language Models - SLM) phục vụ Chuẩn hóa Chọn lọc và Khôi phục Văn bản Tiếng Việt Nhiễu theo Ngữ cảnh Hội thoại (`LazyKeyboard`)

---

## 1. Mục tiêu và Định vị Đóng góp Khoa học

Đề tài giải quyết bài toán **Sửa lỗi gõ tiếng Việt chọn lọc theo ngữ cảnh hội thoại (Selective Contextual Typo Correction)** trên các Mô hình Ngôn ngữ Nhỏ (SLM, $130\text{M}–500\text{M}$ tham số). Thay vì ép toàn bộ câu về văn phong hành chính như các hệ thống sửa chính tả truyền thống (*VSEC*, *Nôm*) hay bộ chuẩn hóa từ vựng mạng xã hội (*ViLexNorm*), hệ thống hướng tới mục tiêu kép:
1. **Khôi phục chính xác 8 nhóm lỗi thao tác thực tế:** Đảo phím tiền-IME (`hcọ`), vỡ tổ hợp Telex + trượt phím vật lý QWERTY (`dduowch`), rò rỉ Telex/VNI thô (`chuaw`, `ho5c`), trễ phím tự do/VIQR (`daud`, `lam\``), kéo dài phím cảm thán (`mafff`), gõ lười mất dấu cả câu (`xin chao`), trượt/thiếu ký tự (`xn xhao`), và **nhiễu ngược chiều bộ gõ trên từ tiếng Anh** (`meeting` $\rightarrow$ `mêting`, `review` $\rightarrow$ `rêviư`, `wao` $\rightarrow$ `ưao`).
2. **Bảo toàn tuyệt đối phong cách cá nhân (`SPR > 98%`):** Giữ nguyên từ viết tắt chủ đích (`t`, `ko`, `đc`, `hc`, `bth`, `vs`...), từ tiếng Anh xen kẽ và tên riêng/tổ chức (`TH`, `VNU`, `API`), đồng thời triệt tiêu hiện tượng ảo giác ngữ nghĩa (`Hallucination Rate -> 0%`).

---

## 2. Hệ thống Câu hỏi Nghiên cứu và Giả thuyết

1. **Câu hỏi 1 (RQ1 — Kênh nhiễu Ô-tô-mát Phím gõ Song hướng):** Xây dựng thuật toán sinh dữ liệu nhiễu dựa trên máy trạng thái hữu hạn (FSM) của bộ gõ Telex/VNI hai chiều Việt $\leftrightarrow$ Anh kết hợp ma trận khoảng cách Euclid bàn phím QWERTY lệch hàng và cặp tối thiểu tương phản (*Contrastive Minimal Pairs*) cải thiện độ chính xác sửa lỗi thực tế như thế nào so với sinh lỗi ký tự ngẫu nhiên chuẩn *VSEC*?
2. **Câu hỏi 2 (RQ2 — Kiến trúc SLM & Hiện tượng Vỡ vụn Token):** Hiện tượng phân mảnh subword (*Tokenizer Fragmentation*) tác động ra sao tới các nhánh kiến trúc Byte-level (`ByT5`), Subword Seq2Seq tiếng Việt (`BARTpho`, `ViT5`) và Causal Decoder-only SLM (`Qwen2.5-0.5B`) dưới ràng buộc độ trễ suy luận và bộ nhớ VRAM?
3. **Câu hỏi 3 (RQ3 — Ngữ cảnh Hội thoại & Kiểm chứng Không gian Phím gõ):** Độ rộng ngữ cảnh liền kề và bộ hậu kiểm phẫu thuật cấp từ trong không gian phím gõ (`KeystrokePlausibilityGuard`) đóng góp như thế nào vào khả năng khử nhập nhằng lỗi liên tiếp, bảo vệ từ viết tắt và loại bỏ ảo giác?
4. **Câu hỏi 4 (RQ4 — Thích nghi Liên tục Có Chọn lọc & Triển khai Thực tế):** Tinh chỉnh liên tục hạng cao (`LoRA r=64`) trên checkpoint đã có tri thức chính tả tiếng Việt quy mô lớn có vượt qua được giới hạn đánh đổi *Chất lượng – Tốc độ – Chống quên thảm khốc (Catastrophic Forgetting)* trên cả GPU 4GB VRAM và CPU Laptop `INT8` hay không?

---

## 3. Tóm tắt Quy trình Thực nghiệm Đã Hoàn thành

- **Dữ liệu:** Khai thác và lọc sạch 3 kho ngữ liệu tiếng Việt thực tế (*ViLexNorm*, *UIT-VSFC*, *ViCTSD*) tạo thành kho huấn luyện đa miền `train_v3.jsonl` (`24.000` mẫu, tách biệt hoàn toàn với 5 bộ kiểm thử `1.900` câu gồm `Test-Conv-Mixed`, `Test-Heavy-Telex`, `Test-Clean-Preservation`, `Test-VSEC-Real`, `Test-RealWorld-v2` và bộ `900` mẫu `RQ3-Context-Triplets`).
- **Thực nghiệm 10 cấu hình mô hình & Kiểm định Bootstrap (`B = 1.000`):** Chứng minh mô hình chủ lực **`LazyKeyboard-Flagship-v3-Base (226M)`** đạt **`CF = 83.35%`**, **`SPR = 99.29%`** trên `Test-RealWorld-v2` và **`CF = 75.99%`** trên `Test-VSEC-Real` ($p < 0.0001$), vượt xa cả `Nôm-Base` lẫn `Qwen2.5-0.5B`.
