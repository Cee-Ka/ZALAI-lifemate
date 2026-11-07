# Tiếp nhận và tái lập baseline

## Những tài nguyên team cần nhận

1. Repository source, uv.lock, pyproject.toml, openspec/specs/pipeline/spec.md, AGENTS.md và bộ tài liệu này. HEAD gốc được ghi trong manifest; workspace có thay đổi chưa commit nên HEAD một mình không nhận diện toàn bộ source hiện tại.
2. Các đường dẫn `models/`, `data/`, `reports/` trong tài liệu là **tham chiếu artifact ngoài (external artifact references)** được chuyển riêng biệt ngoài Git (out-of-band), không đóng gói trong source archive. Chi tiết danh mục và cách lấy xem tại `docs/handoff/artifact-index.json`.
3. Local base weights: models/qwen2.5-3b-instruct và models/phowhisper-medium, kèm tokenizer/processor/config và manifests. Tham khảo reports/goal-40-45/base-cache-output/base_models_manifest.json cho môi trường lịch sử.
4. Agent checkpoint-89 adapter và adapter_config.json; ASR LoRA gốc + config/processor cần thiết. Gói chuẩn canonical tại `reports/delegation/checkpoint89-packaging/package/lifemate_adapters.tar.gz` được giải nén từ thư mục gốc của project vào `models/lifemate-lora/` và `models/phowhisper-medium-lora/best/` (nguồn gốc huấn luyện lịch sử tại `reports/goal-40-45/jobs/lifemate-goal-train-c18b9aa9-2/local-screen/adapter/`).
5. Bố cục dữ liệu `data/` và SDK chính thức: `data/val.jsonl` (200 mẫu dev); `data/train/train_tools_catalog.json` (schema công cụ 20 apps); `data/train/zaic_tools/` (thư viện môi trường ToolEnv); `data/train/audio/` (tệp âm thanh); `data/train/train_environment/` (trạng thái môi trường cung cấp dưới dạng opaque official resources; tuyệt đối không probe hoặc đọc trực tiếp). Không đưa credentials Kaggle/Hugging Face vào gói bàn giao.
6. Bằng chứng online: predictions.jsonl, trace.jsonl, metrics.json, predictions.run_meta.json, online-audit.json và remote-source/job-config của lifemate-goal-eval-c18b9aa9-1. Manifest có paths và hashes; các file reports/models/data bị Git ignore, cần lưu/chuyển riêng.

Gói này là thông tin: chưa tự upload hoặc sao chép weights nhiều GB cho team. Team phải xác nhận nhận đủ tài nguyên riêng nếu muốn chạy lại.

## Lệnh tái lập cấu hình trên source hiện tại

Cài đặt đầy đủ dependencies ML/eval bằng `uv sync --offline --extra ml --extra eval` trước khi dùng `--no-sync` (chạy `uv sync --offline` thông thường sẽ thiếu torch, transformers, peft cho inference). Package project yêu cầu Python >=3.10,<3.13; Kaggle lịch sử có môi trường riêng nên không coi mọi version Python/Transformers/PEFT đều tương đương. Không cần vLLM cho runtime Transformers này.

Lệnh sau để chạy khi team chủ động nghiệm thu; không phải yêu cầu chạy ngay trong lúc hai job còn hoạt động:

```bash
HF_HUB_OFFLINE=1 UV_CACHE_DIR=/tmp/lifemate-uv-cache uv run --offline --no-sync python scripts/predict.py \
  --split train --input data/val.jsonl \
  --output reports/team-baseline/predictions.jsonl \
  --trace reports/team-baseline/trace.jsonl \
  --mode online_e2e \
  --agent-model models/qwen2.5-3b-instruct \
  --adapter models/lifemate-lora \
  --agent-quantization none \
  --asr-model models/phowhisper-medium \
  --asr-adapter models/phowhisper-medium-lora/best \
  --asr-device cuda --merge-adapters --reuse-prefix-cache --history-tools --no-resume

UV_CACHE_DIR=/tmp/lifemate-uv-cache uv run --offline --no-sync python scripts/evaluate.py \
  --predictions reports/team-baseline/predictions.jsonl \
  --ground-truth data/val.jsonl \
  --catalog data/train/train_tools_catalog.json \
  --output reports/team-baseline/metrics.json
```

Lệnh áp dụng source hiện tại với các cờ explicit; không cam kết cho bit-identical output với source lịch sử. Chọn output directory mới; --no-resume không dùng lên kết quả cần giữ. Local RTX3050 4GB không phù hợp lệnh dense online này; dùng cache + NF4 cho chẩn đoán riêng hoặc GPU đủ VRAM cho E2E.

## Nội dung nghiệm thu triển khai sau bàn giao thông tin

- Người tích hợp: kiểm tra hashes, adapter config, SDK và toàn bộ weights offline; ghi commit/source snapshot thực tế và dependency versions.
- Người phụ trách evaluation: đúng 200 unique IDs, scorer repo, không gold transcript trong input, history_tools bật; lưu trace và config quan sát.
- Người phụ trách hạ tầng: online trên A30, ASR+Agent resident đúng placement, global deadline và count timeout/crash, peak allocated/reserved VRAM.
- Người phụ trách baseline: đối chiếu paired với artifacts lịch sử, ghi quyết định promote bằng báo cáo riêng. Chưa tự điền tên người phụ trách khi team chưa phân công.

Các kết quả test của các phiên triển khai chỉ có hiệu lực với snapshot chúng đã chạy; lượt bàn giao tài liệu này kiểm tra cấu trúc/hashes và không chạy thêm GPU hoặc toàn bộ tests.
