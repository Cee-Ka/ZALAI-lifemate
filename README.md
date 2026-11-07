# LifeMate baseline 0 — bàn giao team

Repository độc lập dành cho baseline0, không chia sẻ Git history với repo nghiên cứu.

| Phép đo | Điểm |
|---|---:|
| Dev cached local NF4 tốt nhất | 39,5861% |
| Dev online T4, đã tái lập | 37,2679% |
| Public test đầu tiên, do người dùng báo | **26,34** |

Cùng Agent checkpoint-89 và ASR PhoWhisper-medium LoRA gốc. Hai mốc dev có điều kiện đo khác nhau. Online có2 logical timeouts và0 crash; chưa nghiệm thu A30.

## Bắt đầu

1. Đọc [hướng dẫn chuyển giao](HANDOFF.md).
2. Xem [report](docs/handoff/delivery-report.md), [kết quả public](docs/handoff/public-result.md) và [runbook](docs/handoff/reproduction.md).
3. Chạy `python scripts/verify_handoff.py` để kiểm các file trong manifest.
4. Chuẩn bị base weights và dữ liệu/SDK chính thức theo HANDOFF.md; source-only Git clone chưa có đủ tài nguyên chạy inference.

Repo và bộ bàn giao được tạo local, chưa commit hoặc push. Source runtime giữ nguyên từ gói đã audit,47 files ban đầu trước khi thêm tài liệu chuyển giao. Các tài nguyên lớn ở artifacts/ được chuyển ngoài Git. Source và model hashes được kiểm bởi HANDOFF_MANIFEST.json.

---

## Runbook baseline gốc

> **Voice-to-Action Multi-turn Agent Pipeline for Zalo AI Challenge 2026**

`LifeMate baseline 0` là mốc kỹ thuật chuẩn hóa đầu tiên của pipeline LifeMate được hoàn thiện, kiểm chứng đối chứng và sẵn sàng bàn giao cho đội ngũ phát triển tiếp nhận. Pipeline kết hợp mô hình nhận dạng giọng nói tiếng Việt (ASR) và mô hình ngôn ngữ nhỏ (SLM) để tự động điều khiển thiết bị, kích hoạt công cụ và cập nhật trạng thái người dùng theo thời gian thực.

---

## 1. Điểm Chuẩn Đã Kiểm Chứng (Verified Benchmarks)

Mọi điểm số được tính toán bằng bộ chấm repo (`src/eval/scorer.py`); sự tương đương độc lập với bộ chấm của BTC chưa được xác lập:
$$\text{Mean Score} = \frac{1}{N} \sum_{i=1}^N \left( \text{Tool-F1}_i \times \mathbb{I}(\text{StateMatch}_i) \right)$$

| Phép đo / Cấu hình thực thi | Mean Score | State Accuracy | Tool-Call F1 | Tool Match | Timeouts (24s) | Phần cứng & Môi trường |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **Online E2E (Tái lập 100%)** | **37.2679%** | **44.50%** (89/200) | **51.99%** | **32.50%** (65/200) | 2 | NVIDIA Tesla T4 (Combined ASR + Agent trên GPU) |
| **Cached Diagnostic (Frozen Cache)** | **37.7679%** | **45.00%** (90/200) | **52.47%** | **33.00%** (66/200) | 0 | NVIDIA Tesla T4 (Agent Dense FP16 Merged) |
| **Best Local Cached Screen** | **39.5861%** | **49.50%** (99/200) | **52.75%** | **33.00%** (66/200) | 0 | Local RTX 3050 (NF4 4-bit Unmerged, Cached ASR) |
| **Gold Final Diagnostic** | **49.3071%** | **58.50%** (117/200) | **63.73%** | **42.00%** (84/200) | 0 | Can thiệp chẩn đoán: chỉ thay transcript lượt cuối bằng gold; history vẫn từ audio |

> [!IMPORTANT]
> - Mốc **39.5861%** là điểm chẩn đoán cache tốt nhất trên môi trường local NF4; mốc **37.2679%** là điểm E2E thực tế trên GPU T4. Đây là hai điều kiện đo khác nhau của cùng Checkpoint-89, không phải điểm Public Test.
> - Cấu hình chuẩn bắt buộc bật `--history-tools` (`history_tools=true`). Khi tắt tùy chọn này, điểm số suy giảm về mức 32.13%.

---

## 2. Kiến Trúc Pipeline & Cấu Hình Thành Phần

```mermaid
flowchart LR
    Audio["Audio (lượt cuối & tối đa 3 lượt lịch sử)"] --> ASR["PhoWhisper-medium + LoRA (FP16)"]
    ASR --> Normalizer["NFC & Chuẩn hóa thực thể số (ITN)"]
    Normalizer --> Agent["Qwen2.5-3B-Instruct + LoRA Checkpoint-89 (FP16 Merged)"]
    Context["User Context, Schemas & History Tool Observations"] --> Agent
    Agent --> Guard["Schema Guard & ID Validation"]
    Guard --> ToolEnv["ToolEnv Execution"]
    ToolEnv --> Output["tool_calls & state_hash"]
```

| Thành phần | Đặc tả kỹ thuật | Giá trị / Định danh |
|---|---|---|
| **ASR Base Model** | VinAI PhoWhisper-medium | `vinai/phowhisper-medium` (~769M tham số) |
| **ASR Adapter** | Fine-tuned LoRA Adapter gốc | `models/phowhisper-medium-lora/best` (SHA: `4f7ccb86...`) |
| **Agent Base Model** | Qwen 2.5 3B Instruct | `Qwen/Qwen2.5-3B-Instruct` (~3.09B tham số) |
| **Agent Adapter** | LoRA Checkpoint-89 (đã screening) | `models/lifemate-lora/` (SHA: `31215767...`) |
| **Tổng tham số** | ASR + Agent pipeline | **~3.86B tham số** (thỏa mãn ràng buộc $<6.0\text{B}$ của ZAC 2026) |
| **Chế độ Runtime** | Dense FP16 In-Memory Merged | `torch.float16`, adapter hợp nhất khi nạp, reuse prefix KV cache |
| **Lập lịch giải mã** | Greedy deterministic | `temperature: 0.0`, `seed: 42`, `max_turns: 6`, `max_new_tokens: 192` |
| **Giới hạn thời gian** | Deadline Guard | `decision_deadline: 24.0s`, `sample_timeout: 24.5s` |
| **Bộ nhớ VRAM (T4)** | Peak Resident Memory | Agent: 8.86 GiB Reserved; E2E (ASR+Agent): 10.08 GiB Reserved |

---

## 3. Cài Đặt & Môi Trường Yêu Cầu

### Yêu cầu tiên quyết:
- **Python**: `>=3.10, <3.13` (khuyến nghị Python 3.11).
- **Trình quản lý gói**: `uv` (hoặc `pip` trong virtualenv).
- **Hạ tầng GPU**: NVIDIA GPU kiến trúc Turing trở lên (Tesla T4 16GB, RTX 3090, RTX 4090, hoặc NVIDIA A30 24GB).
- **Môi trường offline**: Toàn bộ trọng số mô hình được nạp cục bộ (`HF_HUB_OFFLINE=1`).

### Cài đặt môi trường:
```bash
# Tạo môi trường ảo với uv
uv venv .venv --python 3.11
source .venv/bin/activate

# Cài đặt gói và dependencies (chế độ editable)
uv pip install -e ".[ml,eval]"
```

---

## 4. Hướng Dẫn Tái Lập (Quickstart)

### Bước 1: Chuẩn bị môi trường Python & Dependencies
Cài đặt đầy đủ các nhóm phụ thuộc Machine Learning và Evaluation bằng `uv` ở chế độ offline (chỉ chạy `uv sync --offline` thông thường sẽ thiếu torch, transformers, peft):
```bash
uv sync --offline --extra ml --extra eval
```

### Bước 2: Chuẩn bị tài nguyên trọng số và dữ liệu
Kho mã nguồn source-only không chứa các tệp trọng số nhị phân lớn. Cần chuẩn bị các tài nguyên sau theo đúng mã băm trong [docs/handoff/artifact-index.json](docs/handoff/artifact-index.json):

1. **Base Weights**:
   - Đặt base LLM tại `models/qwen2.5-3b-instruct/`
   - Đặt base ASR tại `models/phowhisper-medium/`

2. **LoRA Adapters Package**:
   Giải nén gói adapter chuẩn `lifemate_adapters.tar.gz` từ **thư mục gốc của project**:
   ```bash
   tar -xzvf reports/delegation/checkpoint89-packaging/package/lifemate_adapters.tar.gz -C .
   ```
   *(Lưu ý: các tệp trong archive đã có sẵn tiền tố `models/`, giải nén từ gốc sẽ tạo đúng `models/lifemate-lora/` và `models/phowhisper-medium-lora/best/`, tránh lỗi bị lồng thư mục `models/models/`).*

   Kiểm tra tính toàn vẹn trọng số và cấu hình sau khi giải nén:
   ```bash
   echo "31215767f2c653fea8712f9001f82f681835008078892a27de08defd30f265bc  models/lifemate-lora/adapter_model.safetensors" | sha256sum -c -
   echo "848d8280b7bec3904db3e62e4f56e6727d0e171155edb10d841aa03f41ee6ee2  models/lifemate-lora/adapter_config.json" | sha256sum -c -
   echo "4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b  models/phowhisper-medium-lora/best/adapter_model.safetensors" | sha256sum -c -
   echo "5ef80e544868f7b092e6e6b53446023034ea538c37f546bd7f81db4d8d4a67a9  models/phowhisper-medium-lora/best/adapter_config.json" | sha256sum -c -
   ```

3. **Cấu trúc Dữ liệu & SDK chính thức (`data/`)**:
   Đặt các tệp và thư mục đúng theo cấu trúc:
   - `data/val.jsonl`: Tập validation 200 mẫu.
   - `data/train/train_tools_catalog.json`: Schema công cụ chính thức cho 20 apps.
   - `data/train/zaic_tools/`: Thư viện môi trường ToolEnv chính thức.
   - `data/train/audio/`: Tệp âm thanh `.wav` của tập đánh giá.
   - `data/train/train_environment/`: Thư mục môi trường state chính thức của BTC (tài nguyên opaque, không probe hoặc đọc trực tiếp).

### Bước 3: Chạy đánh giá Online E2E (ASR + Agent đồng trú trên GPU)
```bash
HF_HUB_OFFLINE=1 python scripts/predict.py \
  --split train \
  --input data/val.jsonl \
  --output reports/eval-e2e/predictions.jsonl \
  --trace reports/eval-e2e/trace.jsonl \
  --mode online_e2e \
  --agent-model models/qwen2.5-3b-instruct \
  --adapter models/lifemate-lora \
  --agent-quantization none \
  --asr-model models/phowhisper-medium \
  --asr-adapter models/phowhisper-medium-lora/best \
  --asr-device cuda \
  --merge-adapters \
  --reuse-prefix-cache \
  --history-tools \
  --no-resume
```

### Bước 4: Chấm điểm kết quả
```bash
python scripts/evaluate.py \
  --predictions reports/eval-e2e/predictions.jsonl \
  --ground-truth data/val.jsonl \
  --catalog data/train/train_tools_catalog.json \
  --output reports/eval-e2e/metrics.json
```

---

## 5. Cấu Trúc Thư Mục Gọn Của Baseline 0

```
.
├── AGENTS.md                  # Quy tắc và ràng buộc cuộc thi ZAC 2026
├── README.md                  # Tài liệu nhập môn và hướng dẫn tổng thể (tệp này)
├── pyproject.toml             # Khai báo gói và cấu hình kiểm thử pytest
├── uv.lock                    # Khóa phiên bản dependencies tất định
├── docs/
│   └── handoff/
│       ├── README.md          # Lộ trình đọc tài liệu bàn giao
│       ├── baseline-report.md # Báo cáo chi tiết kỹ thuật, kiến trúc và phân tích sai số
│       ├── reproduction.md    # Sổ tay hướng dẫn tiếp nhận và danh mục trách nhiệm
│       ├── manifest.json      # Bảng kê mã băm (hashes) của các lần chạy lịch sử
│       └── artifact-index.json# Mục lục tài nguyên trọng số, dữ liệu và evidence
├── openspec/                  # Đặc tả quy trình kỹ thuật OpenSpec
│   ├── AGENTS.md
│   ├── config.yaml
│   ├── project.md
│   └── specs/                 # Đặc tả runtime (pipeline, guard, eval)
├── scripts/
│   ├── predict.py             # Script thực thi suy luận (Cached Diagnostic & Online E2E)
│   └── evaluate.py            # Script tính điểm chuẩn hóa State Accuracy & Tool-Call F1
├── src/                       # Mã nguồn cốt lõi của pipeline
│   ├── agent/                 # Agent model wrapper, prompt construction & trace logger
│   ├── asr/                   # PhoWhisper transcriber & tiền xử lý âm thanh
│   ├── eval/                  # Scorer và hàm so khớp tool-calls
│   ├── guard/                 # Schema guard & kiểm tra ID context
│   ├── itn/                   # Inverse Text Normalization & chuẩn hóa ngày giờ
│   └── runtime.py             # Đo lường phần cứng và định danh runtime
└── tests/                     # 13 tệp unit test độc lập kiểm thử inference/eval (95 tests)
```

**Bố cục tài nguyên trọng số & dữ liệu ngoài (chuyển riêng theo `artifact-index.json`):**
```
.
├── data/
│   ├── val.jsonl                      # Tập validation 200 mẫu
│   └── train/
│       ├── train_tools_catalog.json   # Schema công cụ 20 apps
│       ├── zaic_tools/                # ToolEnv SDK chính thức
│       ├── audio/                     # Audio files cho tập đánh giá
│       └── train_environment/         # Opaque official environment states (không đọc trực tiếp)
└── models/
    ├── qwen2.5-3b-instruct/           # Base LLM weights & tokenizer
    ├── phowhisper-medium/             # Base ASR weights & processor
    ├── lifemate-lora/                 # Checkpoint-89 Agent LoRA (giải nén từ package)
    └── phowhisper-medium-lora/best/   # PhoWhisper-medium ASR LoRA (giải nén từ package)
```

---

## 6. Kiểm Thử Cục Bộ (Focused Tests)

Toàn bộ 13 tệp unit test phục vụ suy luận, bảo vệ schema, chuẩn hóa văn bản và kiểm định mã băm có thể được chạy trên CPU:
```bash
uv run pytest
```
*Kết quả kiểm chuẩn: 95/95 bài test vượt qua (100% pass) trong ~14 giây trên CPU.*

---

## 7. Tài Liệu Tham Chiếu

- [Báo Cáo Kỹ Thuật Chi Tiết](docs/handoff/baseline-report.md)
- [Hướng Dẫn Tái Lập & Tiếp Nhận](docs/handoff/reproduction.md)
- [Bảng Kê Hashes Lịch Sử](docs/handoff/manifest.json)
- [Chỉ Mục Tài Nguyên Trọng Số](docs/handoff/artifact-index.json)
