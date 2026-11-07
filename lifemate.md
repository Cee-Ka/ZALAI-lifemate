# Chiến Lược Toàn Diện Chinh Phục Bảng Đấu LifeMate – Zalo AI Challenge 2026

Tài liệu này cung cấp lộ trình nghiên cứu, thiết kế kiến trúc pipeline, lựa chọn mô hình, chiến lược huấn luyện (Fine-tuning) và tối ưu hóa điểm số cho bảng đấu **[LifeMate – Agentic AI That Turns Your Voice Into Action](https://challenge.zalo.ai/portal/lifemate)** thuộc khuôn khổ cuộc thi **[Zalo AI Challenge 2026](https://challenge.zalo.ai/)**.

## 1. Giải Phẫu Luật Chơi Và Điểm Nghẽn Chấm Điểm Tạo Lợi Thế Cạnh Tranh

Để tối ưu hóa điểm số, mọi quyết định thiết kế hệ thống phải bám sát cơ chế chấm điểm thực thi trạng thái (`state_hash`) và F1-Score của [LifeMate Portal](https://challenge.zalo.ai/portal/lifemate).

| Ràng buộc & Tiêu chí | Quy định chi tiết từ BTC | Hệ quả kỹ thuật & Trọng tâm cần xử lý |
| :--- | :--- | :--- |
| **Giới hạn tham số** | Tổng tham số toàn hệ thống **< 6B**; riêng LLM **< 5B**; Context tối đa **16.384 tokens** ([LifeMate Portal](https://challenge.zalo.ai/portal/lifemate)). | Không thể dùng LLM 7B+. Phải chia ngân sách: ~1.5B cho ASR và ~3B–4B cho Agent SLM. |
| **Điều kiện cần (`state_hash`)** | `state_hash` sau khi thực thi phải khớp 100% với nhãn chuẩn; nếu lệch sẽ bị **0 điểm** ngay lập tức ([LifeMate Portal](https://challenge.zalo.ai/portal/lifemate)). | Một lệnh gọi tool thừa làm biến đổi trạng thái (state-mutating) hoặc thiếu 1 bước cập nhật sẽ phá hỏng toàn bộ điểm của mẫu đó. |
| **Điều kiện đủ (Tool-Call F1)** | Khớp tên hàm (`name`), khớp chính xác tham số non-fuzzy, và đạt **Token-F1 > 0.6** (lowercase, chuẩn hóa Unicode NFC) với tham số chuỗi văn bản ([LifeMate Portal](https://challenge.zalo.ai/portal/lifemate)). | Cần chuẩn hóa văn bản tiếng Việt (NFC), chuẩn hóa số/giờ (ITN) và đối chiếu thực thể (Entity Grounding) với ngữ cảnh trước khi gọi hàm. |
| **Xử lý ngoại lệ** | Gọi `sys.ask_missing_info` khi thiếu thông tin bắt buộc; trả về `[]` khi yêu cầu nằm ngoài phạm vi công cụ ([LifeMate Portal](https://challenge.zalo.ai/portal/lifemate)). | Cần bộ phân loại (Router/Classifier) hoặc huấn luyện mẫu phủ định (Negative/Missing-info samples) để tránh gọi tool bừa bãi. |
| **Môi trường & Phần cứng** | Chạy offline 100% trên **1x NVIDIA A30 (24GB VRAM)**, 16-core Xeon Gold, 64GB RAM; giới hạn **30 giây/mẫu**; giải mã đơn định (`temperature = 0`) ([LifeMate Portal](https://challenge.zalo.ai/portal/lifemate)). | Bắt buộc dùng engine suy luận tốc độ cao như `vLLM` và đặt cơ chế ngắt an toàn (Timeout Guard) ở mốc 24–25 giây/mẫu. |

## 2. Nghiên Cứu Dữ Liệu Và Môi Trường Giả Lập Trước Khi Huấn Luyện

Trước khi viết code huấn luyện mô hình, bạn cần dành 1–2 ngày đầu tiên để khám phá dữ liệu (EDA) và phân tích bộ công cụ `zaic_tools` trong Development Kit:

* **Phân tích phân phối âm thanh và phương ngữ:** Bộ dữ liệu của [Zalo AI Challenge 2026](https://zalo.me/vi/blog/zalo-ai-challenge-2026-khoi-tranh-voi-hai-bai-toan-ve-ai-tac-nhan) bao gồm cả giọng đọc tổng hợp (TTS) và giọng người thật từ 3 miền Bắc – Trung – Nam, kèm theo các thuật ngữ tiếng Anh thông dụng (code-switching như tên app, thiết bị smart home, email). Cần kiểm tra tỷ lệ lỗi từ (WER) của model ASR gốc trên từng nhóm giọng để biết nhóm nào hay bị nhận diện sai tên riêng, địa chỉ hoặc con số.
* **Lập bản đồ danh mục công cụ (`train_tools_catalog.json` và `zaic_tools`):**
  * Phân loại rõ nhóm hàm **chỉ đọc (Read-only / Getter)** như `smart_home.get_status`, `banking.get_balance`, `contacts.search` và nhóm hàm **làm thay đổi trạng thái (State-mutating / Setter)** như `smart_home.climate_set`, `ride.book`, `banking.transfer`.
  * Hiểu rõ quy tắc: `state_hash` chỉ phụ thuộc vào trạng thái cuối cùng của môi trường, nhưng điểm F1 lại tính cả số lượng hàm gọi khớp ($M$) và phạt các hàm gọi thừa/sai schema ($U$). Do đó, không được gọi tràn lan các hàm `get_*` không cần thiết nếu không nằm trong luồng chuẩn của tập `train.jsonl`.
* **Phân tích các chuỗi phụ thuộc nhiều bước (Multi-step Dependencies):** Rà soát các mẫu trong `train.jsonl` mà đầu ra của bước 1 là đầu vào bắt buộc của bước 2 (ví dụ: phải tìm địa chỉ hoặc ID thiết bị qua bước tra cứu trước, sau đó mới truyền `device_id` hoặc địa chỉ cụ thể vào hàm thực thi).
* **Thống kê các mẫu `sys.ask_missing_info` và Out-of-scope (`[]`):** Kiểm tra tần suất xuất hiện và các dấu hiệu đặc trưng khi người dùng nói thiếu tham số (ví dụ: *"Đặt xe cho tôi"* nhưng không nói điểm đến, hoặc *"Chuyển tiền cho Hùng"* nhưng không nói số tiền) để thiết kế dữ liệu huấn luyện cân bằng.

## 3. Lựa Chọn Hệ Sinh Thái Mô Hình Tối Ưu Trong Ngân Sách Dưới 6B

Với trần **< 6B cho toàn hệ thống** và **< 5B cho LLM** trên GPU NVIDIA A30 (24GB VRAM), cấu hình kết hợp giữa dòng **PhoWhisper** và **Qwen 3B/4B** là lựa chọn cân bằng nhất giữa độ chính xác và tốc độ suy luận (tham khảo kiến trúc thực nghiệm từ [Neeze/lifemate-zac2026 Baseline](https://huggingface.co/Neeze/lifemate-zac2026)):

| Thành phần Pipeline | Mô hình khuyến nghị | Số tham số | Lý do lựa chọn & Vai trò |
| :--- | :--- | :--- | :--- |
| **1. Nhận dạng giọng nói (ASR)** | `vinai/PhoWhisper-large` (hoặc `PhoWhisper-medium`) | **1.55B** (hoặc 0.77B) | Mô hình ASR mạnh nhất cho tiếng Việt đa vùng miền hiện nay. Fine-tune trên tập train giúp xử lý tốt từ vựng miền trong cuộc thi. |
| **2. Chuẩn hóa văn bản (ITN)** | Rule-based + Regex tiếng Việt (0 tham số) | **0B** | Chuyển đổi cách nói giờ giấc, tiền tệ, số điện thoại, địa chỉ từ dạng chữ sang dạng số chuẩn mà không tốn ngân sách tham số. |
| **3. Truy xuất ví dụ (Few-shot)** | TF-IDF ký tự / BM25 (0 tham số) | **0B** | Tìm 2–3 ví dụ tương đồng nhất từ `train.jsonl` đưa vào prompt mà không cần tốn tham số cho Embedding model riêng. |
| **4. Tác nhân suy luận (Agent SLM)** | `Qwen/Qwen3-4B-Instruct` hoặc `Qwen/Qwen2.5-3B-Instruct` (+ LoRA) | **3.09B – 4.02B** | Khả năng tuân thủ JSON Schema, suy luận đa bước (ReAct / Tool Calling) và hiểu tiếng Việt tốt nhất trong phân khúc dưới 5B. |
| **Tổng cộng toàn hệ thống** | **PhoWhisper-large + Qwen-4B/3B** | **4.64B – 5.57B** | **An toàn tuyệt đối dưới trần 6.0B** (và LLM dưới 5.0B), chạy mượt mà trên 24GB VRAM của GPU A30. |

## 4. Thiết Kế Kiến Trúc Pipeline 5 Tầng Chống Gãy Chuỗi

Thay vì nối trực tiếp đầu ra của ASR vào LLM, hãy thiết kế một pipeline 5 tầng có lớp đệm chuẩn hóa và lớp bảo vệ (Guard Layer):

1. **Tầng 1 – Audio Preprocessing & ASR:**
   * Chuẩn hóa tần số lấy mẫu (16kHz), cắt khoảng lặng thừa ở hai đầu (VAD nhẹ) để giảm thời gian chạy ASR và tránh ảo giác lặp từ của Whisper.
   * Chạy `PhoWhisper-large` đã fine-tune với `beam_size=1` hoặc `beam_size=2` để tối ưu tốc độ.
2. **Tầng 2 – Inverse Text Normalization (ITN) & Unicode NFC:**
   * **Bắt buộc chuẩn hóa Unicode NFC:** Đảm bảo toàn bộ chuỗi tiếng Việt đầu ra từ ASR và đầu vào tool call đều được đưa về chuẩn `unicodedata.normalize('NFC', text)` để khớp với bộ chấm Token-F1 của BTC.
   * **Chuẩn hóa thực thể số học tiếng Việt:** Chuyển *"hai mươi sáu độ"* $\rightarrow$ `26`, *"bảy giờ rưỡi tối mai"* $\rightarrow$ định dạng ISO/giờ chuẩn dựa trên `User Context` (timestamp hiện tại), *"năm trăm nghìn"* $\rightarrow$ `500000`.
3. **Tầng 3 – Dynamic Context & Few-Shot Builder:**
   * **Lọc danh mục Tool (Tool Pruning) hoặc Che tên App (Domain Masking):** Chỉ đưa vào prompt các schema liên quan hoặc sắp xếp thứ tự schema cố định để tận dụng Prefix Caching của `vLLM`.
   * **Truy xuất Few-Shot động:** Dùng TF-IDF cấp độ ký tự (char n-gram từ 2 đến 5) để chống nhiễu chính tả ASR, lấy ra 2 mẫu câu trong tập `train.jsonl` có cấu trúc yêu cầu gần nhất làm ví dụ minh họa trong prompt.
4. **Tầng 4 – Multi-Turn Agentic Loop (vLLM):**
   * Chạy vòng lặp Agent (tối đa 5–8 bước): `SLM sinh Tool Call` $\rightarrow$ `Guard kiểm tra` $\rightarrow$ `Thực thi qua zaic_tools` $\rightarrow$ `Nhận kết quả trả về (Observation)` $\rightarrow$ `SLM quyết định bước tiếp theo hoặc kết thúc`.
   * Giải mã hoàn toàn đơn định: `temperature = 0.0`, cố định `seed`.
5. **Tầng 5 – Schema & Execution Guard Layer:**
   * Trước khi gọi `env.call(name, arguments)`, kiểm tra qua `env.validate(name, arguments)`.
   * Nếu SLM sinh sai kiểu dữ liệu (ví dụ `"26"` dạng chuỗi thay vì `26` dạng số nguyên), Guard tự động ép kiểu (type coercion) theo JSON Schema của tool đó.
   * Tự động đối chiếu các tham số dạng enum hoặc tên thiết bị/địa chỉ với danh sách có sẵn trong `User Context` và kết quả của bước `get_*` trước đó (Fuzzy matching) để sửa lỗi chính tả nhỏ do ASR gây ra.

## 5. Chiến Lược Huấn Luyện (Training Strategy) Để Đạt Điểm Tối Đa

Điểm khác biệt giữa đội Top 2 và các đội còn lại nằm ở cách **huấn luyện SLM thích nghi với lỗi của ASR** và **chống học vẹt tên công cụ**.

### Giai đoạn 1: Fine-tune mô hình ASR (`PhoWhisper-large`)
* **Mục tiêu:** Giảm tối đa lỗi nhận diện tên riêng (tên người trong danh bạ, tên đường phố Việt Nam), tên thiết bị thông minh và các từ khóa tiếng Anh pha trộn.
* **Cách thực hiện:**
  * Fine-tune toàn bộ hoặc LoRA trên toàn bộ cặp `(audio, transcript)` của tập `train`.
  * Áp dụng **SpecAugment** (mask tần số và thời gian) vừa phải để mô hình bền vững hơn với nhiễu nền trong tập Private Test.
  * Sử dụng kỹ thuật **Out-of-Fold (OOF) Predictions**: Chia tập train thành 5 folds, dùng model train trên 4 folds để chạy ra transcript thực tế cho fold thứ 5. Nhờ đó bạn thu được bộ "noisy transcripts" mang đúng phân phối lỗi thực tế của ASR để đem đi dạy cho SLM.

### Giai đoạn 2: Huấn luyện SFT + LoRA cho Agent SLM (`Qwen-3B/4B`)
* **Kỹ thuật 1 – Huấn luyện với nhiễu ASR (ASR-Noise Injection - Rất quan trọng):**
  * Nếu chỉ train SLM trên câu văn bản sạch (Gold transcript), khi chạy thực tế gặp câu ASR bị sai 1–2 âm tiết, SLM sẽ bị lúng túng.
  * Hãy trộn **30% – 40% mẫu huấn luyện sử dụng đầu ra thực tế từ ASR (OOF noisy transcripts)** hoặc giả lập lỗi đồng âm tiếng Việt (l/n, ch/tr, s/x, d/gi/r, hỏi/ngã) để SLM học cách tự suy luận đúng tool và tham số ngay cả khi câu chữ đầu vào bị méo.
* **Kỹ thuật 2 – Che tên ứng dụng / Thay đổi tên Tool (Tool Name Masking & Augmentation):**
  * Trong tập Private Test, BTC có thể thêm ứng dụng mới hoặc đổi tên một số hàm.
  * Khi train LoRA, áp dụng xác suất **30% – 50% ẩn hoặc hoán đổi tiền tố tên app** để ép mô hình phải đọc hiểu phần `description` và `parameters` trong JSON Schema thay vì chỉ học vẹt tên hàm trong tập train (kinh nghiệm đã được kiểm chứng hiệu quả trong [Neeze/lifemate-zac2026 Baseline](https://huggingface.co/Neeze/lifemate-zac2026)).
* **Kỹ thuật 3 – Huấn luyện theo quỹ đạo đầy đủ (Full-Trajectory Multi-Turn SFT):**
  * Format dữ liệu huấn luyện theo đúng chuẩn ChatML multi-turn: `System (Tools + Context)` $\rightarrow$ `User (ITN Transcript)` $\rightarrow$ `Assistant (Tool Call 1)` $\rightarrow$ `Tool (Output 1)` $\rightarrow$ `Assistant (Tool Call 2)` $\rightarrow$ ... $\rightarrow$ `Assistant (EOS)`.
  * Chỉ tính hàm mất mát (Loss masking) trên các lượt trả lời của `Assistant` để mô hình tập trung tối đa vào việc sinh cấu trúc JSON gọi hàm chính xác.
* **Kỹ thuật 4 – Tăng cường dữ liệu cho nhóm `ask_missing_info` và `[]`:**
  * Tự tổng hợp thêm (Data Synthesis) trước khi thi các mẫu câu bị lược bỏ đi 1 tham số bắt buộc (tạo nhãn `sys.ask_missing_info`) và các câu giao tiếp phiếm/yêu cầu ứng dụng không tồn tại (tạo nhãn `[]`).
  * Cấu hình siêu tham số LoRA gợi ý: `r = 16` hoặc `32`, `lora_alpha = 32`, target toàn bộ các linear layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), train trong `2 – 3 epochs` với `learning_rate = 1e-4` đến `2e-4`, cosine scheduler.

## 6. Chiến Lược Quản Trị Rủi Ro, Phần Cứng Và Lộ Trình Về Đích

Để đảm bảo bài nộp vận hành trơn tru trên máy chấm NVIDIA A30 của BTC và không mất điểm đáng tiếc ở vòng Private Test (20/11 – 23/11/2026):

1. **Thiết lập "Hạn chót an toàn" (25-Second Timeout Guard):**
   * Luật thi đấu giới hạn tối đa **30 giây/mẫu** ([LifeMate Portal](https://challenge.zalo.ai/portal/lifemate)). Nếu một mẫu bị treo quá 30s hoặc gây lỗi crash, bạn có nguy cơ hỏng cả luồng chấm.
   * Hãy đặt bộ đếm thời gian cứng (Hard Timeout) ở mức **24 – 25 giây** cho mỗi mẫu: nếu quá thời gian này mà vòng lặp Agent chưa xong, lập tức ngắt vòng lặp LLM, thu thập các `tool_calls` đã thực thi thành công trên `ToolEnv`, lấy `env.get_state_hash()` hiện tại và ghi ra file kết quả.
2. **Tuân thủ tuyệt đối quy tắc "Đúng 1 `ToolEnv` mỗi mẫu":**
   * Tuyệt đối không khởi tạo môi trường phụ để chạy thử (trial-and-error) hay đọc trực tiếp file trong `<split>_environment/`. Mọi lệnh `env.call()` đã thực thi trên môi trường của mẫu nào phải được ghi nhận đầy đủ vào danh sách `tool_calls` nộp lên của mẫu đó để khớp `state_hash` khi BTC replay.
3. **Chiến thuật phân bổ 5 lượt nộp bài mỗi ngày (Public Leaderboard):**
   * Xây dựng một tập **Local Validation (khoảng 200 mẫu)** phân tầng (stratified) đầy đủ các loại ý định, số bước gọi hàm, vùng miền giọng nói và các mẫu `[]` / `ask_missing_info`.
   * Chỉ nộp lên Public Leaderboard khi điểm số trên tập Local Validation tăng rõ rệt, tránh overfitting vào tập Public Test thông qua việc căn chỉnh luật cứng quá mức.
4. **Kế hoạch hành động theo mốc thời gian (Từ 03/11 đến 23/11/2026):**
   * **Giai đoạn 1 (03/11 – 06/11):** Hoàn thành EDA, dựng xong pipeline end-to-end (ASR + ITN + vLLM Agent + Guard) và thiết lập tập Local Validation chuẩn xác 100% với công thức tính điểm của BTC.
   * **Giai đoạn 2 (07/11 – 11/11):** Fine-tune `PhoWhisper-large`, tạo bộ OOF noisy transcripts, xây dựng bộ chuẩn hóa ITN tiếng Việt và bộ sửa lỗi tham số (Fuzzy Argument Matcher).
   * **Giai đoạn 3 (12/11 – 14/11):** Huấn luyện LoRA cho `Qwen-3B/4B` với kỹ thuật trộn nhiễu ASR + che tên app + bổ sung dữ liệu `ask_missing_info`. Tinh chỉnh tốc độ chạy trên GPU 24GB VRAM.
   * **Giai đoạn 4 (15/11 – 16/11):** Đóng gói Docker, kiểm tra chế độ chạy offline (`HF_HUB_OFFLINE=1`), kiểm tra tính tái lập kết quả (`seed` cố định, `temperature=0`) và nộp mã nguồn + trọng số trước hạn chót **23:59 ngày 16/11/2026** ([LifeMate Portal](https://challenge.zalo.ai/portal/lifemate)).
   * **Giai đoạn 5 (20/11 – 23/11):** Tải tập Private Test lúc 09:00 ngày 20/11, chạy trên Docker đã đóng băng, kiểm tra kỹ tính hợp lệ của file `submission.jsonl` (đủ số dòng, không có `null`, khớp định dạng) và nộp kết quả cuối cùng.
