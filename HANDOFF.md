# Hướng dẫn bàn giao baseline 0

## Bộ file này gồm gì?

Source inference/eval,95 unit tests, uv.lock/pyproject, report và runbook. Model Agent là checkpoint-89, ASR là Medium LoRA gốc. Không chứa code thử nghiệm Gipformer/Large hoặc hệ thống điều phối Kaggle.

Trong bộ bàn giao đầy đủ có thêm:

- artifacts/lifemate_adapters.tar.gz: hai adapter đúng baseline, kèm configs.
- artifacts/source-only.tar.gz: gói source ban đầu đã audit, dùng đối chiếu provenance; không phải archive của mọi bổ sung trong repo này.
- artifacts/history_e2e.tar.gz: evidence của phép tái lập dev.

artifacts/ được ignore trong Git vì là tài nguyên nhị phân chuyển riêng. Khi clone repo từ remote sau này, người bàn giao cần gửi thư mục này hoặc gói đầy đủ riêng. Gói đầy đủ được tạo tại reports/delegation/baseline-0-handoff/baseline-0-full-handoff.tar.gz trong workspace nguồn; không cần gửi thư mục .git hoặc lịch sử nghiên cứu.

## Tài nguyên còn cần chuẩn bị

Base weights đầy đủ (bao gồm tokenizer/processor/config):

- models/qwen2.5-3b-instruct/
- models/phowhisper-medium/

Dữ liệu và SDK chính thức, cần nếu chạy lại dev:

```text
data/val.jsonl
data/train/train_tools_catalog.json
data/train/zaic_tools/
data/train/audio/
data/train/train_environment/
```

Không đọc/probe state files để suy luận; ToolEnv truy cập theo API chính thức. Base weights và dataset không có trong repo hoặc gói đầy đủ này, cần chuyển riêng từ chủ dự án hoặc lấy nguồn chính thức. Tham khảo docs/handoff/artifact-index.json và manifests gốc; không thay bằng weights mới nhất tùy ý nếu cần tái lập.

## Giải nén adapter

Chạy từ thư mục gốc project:

```bash
python scripts/verify_handoff.py
tar -xzf artifacts/lifemate_adapters.tar.gz -C .
sha256sum models/lifemate-lora/adapter_model.safetensors
sha256sum models/phowhisper-medium-lora/best/adapter_model.safetensors
```

SHA Agent:31215767f2c653fea8712f9001f82f681835008078892a27de08defd30f265bc.
SHA ASR:4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b.

Không giải nén vào models/ vì archive đã có tiền tố models/. Nếu có model cùng tên sẵn, kiểm tra/giữ bản cũ trước khi giải nén. Đọc README và docs/handoff/reproduction.md để chuẩn bị environment và chạy command explicit. Không đổi adapter về bản cũ mặc định từ dataset Kaggle khác.

## Trạng thái bàn giao

Public score26,34 do người dùng báo, không phải điểm suy ra từ dev. Best cached39,5861% và online37,2679% dùng cùng checkpoint nhưng khác runtime. Joint reserved VRAM10,08GiB là số đo T4; A30 chưa nghiệm thu.95 tests có test stubs, không chứng minh toàn bộ official SDK integration.

Đây là repo Git mới local, chưa có commit hoặc remote. User duyệt và commit sau; thao tác này không tự gửi cho team. Có thể chuyển gói đầy đủ ngay để team đọc và chuẩn bị tài nguyên.
