# Thử train Qwen3.5-4B trên RTX 5060 8GB

Gói này là **thử nghiệm**, chưa được chạy kiểm chứng trên RTX 5060. Mục tiêu: BF16 LoRA rank16, 2 epochs, DeepSpeed ZeRO-3 chuyển model parameters và optimizer sang RAM. Offload không bảo đảm đủ VRAM hoặc tốc độ. Không lấy adapter đầu ra làm baseline chính thức trước khi audit data/prompt và đánh giá. Cả trainer và script tìm record dài nhất dùng QWEN3_CHAT_TEMPLATE; inference dự kiến phải dùng cùng template. Test hiện tại dùng snapshot tokenizer Unsloth, chưa xác nhận official tokenizer.

## Những gì cần chuẩn bị

- Linux, Python 3.11, NVIDIA driver + CUDA toolkit/PyTorch hỗ trợ RTX 5060, compiler C/C++, `nvidia-smi`; RAM tối thiểu 32GB, khuyến nghị 64GB và ổ SSD còn trống khoảng 50GB. DeepSpeed có thể cần biên dịch CUDA/C++ ops.
- Base `Qwen/Qwen3.5-4B` đầy đủ, tokenizer + processor; chưa bao gồm trong gói (nhiều GB). Lấy bản official đúng revision, kiểm tra điều kiện model/data trước ngày BTC quy định. Giữ model local ví dụ `models/Qwen3.5-4B`. Đọc model card trước khi chọn revision: https://huggingface.co/Qwen/Qwen3.5-4B
- `data/sft_train_track1_gold.jsonl` (đã có), gồm 1267 dòng gold-only, SHA256 `f60a14449209420c65ac7a26dab124f423fa3bc1f341b1a9c0bac0dad6a14331`. Loại dev200, heldout69 và excluded9 theo manifest Agy; không chứa noisy OOF. Dữ liệu này chỉ dùng run thử, Qwen3.5 official tokenizer và GPU training chưa nghiệm thu.

Cài môi trường riêng, dùng bản PyTorch CUDA **hỗ trợ Blackwell RTX 5060** theo hướng dẫn chính thức của PyTorch. Sau đó cài một bộ Transformers 5 / PEFT / Accelerate / DeepSpeed tương thích. Chưa có lockfile được nghiệm thu cho 5060: không tự coi cài thành công là tương thích. Ví dụ sau khi đã cài Torch phù hợp:

```bash
python -m venv .venv
source .venv/bin/activate
# Cài torch theo hướng dẫn PyTorch cho máy bạn trước.
python -m pip install 'transformers>=5,<6' accelerate peft deepspeed sentencepiece safetensors numpy
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"
```

Việc này cần mạng khi cài/tải model. Inference chính thức về sau phải offline. Môi trường GPU phải được probe trên chính máy teammate; không dùng VRAM chia sẻ làm bằng chứng GPU đủ bộ nhớ.

## 1. Smoke probe 2 optimizer steps

Từ thư mục gói, chạy một probe riêng trước hai epochs. Probe tạo scheduler 2 steps riêng và **không được resume checkpoint probe** cho run chính.

```bash
export PYTHONPATH=.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python scripts/train_offload.py \
  --model-path models/Qwen3.5-4B \
  --train-jsonl data/sft_train_track1_gold.jsonl \
  --output-dir runs/probe \
  --max-length 8192 --max-steps 2 --save-steps 1 \
  --per-device-batch-size 1 --gradient-accumulation-steps 8 \
  --lora-rank 16 --lora-alpha 32 --learning-rate 5e-5
```

Ghi log từ đầu tới cuối, xác nhận BF16, ZeRO stage 3, `offload_param` và `offload_optimizer` = CPU, loss hữu hạn, LoRA trainable và có checkpoint. Theo dõi `nvidia-smi` và RAM trong khi chạy. Probe này đi theo thứ tự dataset; **chưa chứng minh batch dài nhất fit**. Trước full run, tạo record dài nhất và chạy probe riêng:

```bash
python scripts/find_longest.py --model-path models/Qwen3.5-4B
python scripts/train_offload.py --model-path models/Qwen3.5-4B --train-jsonl runs/longest.jsonl --output-dir runs/probe-longest --max-length 8192 --max-steps 2 --save-steps 1 --gradient-accumulation-steps 8
```

Nếu longest vượt 8192, xác định memory budget và tăng max-length cho cả probe và run chính, tối đa 16384. Không cắt silently prompt/actions để qua OOM; script dừng khi record vượt max-length hoặc không có target.

## 2. Chạy đủ 2 epochs

Chỉ bắt đầu khi hai probes, save/resume và token/target audit pass. Ghi đầy đủ phiên bản package, model revision và hash, GPU, dtype, peak VRAM/RAM, config, ngày giờ. Đặt `--save-steps 50` để phục hồi sau gián đoạn. Runtime ước tính = số optimizer updates còn lại × thời gian/update sau warmup + setup/eval/save; không giả định chạy nhanh hơn Kaggle.

```bash
python scripts/train_offload.py \
  --model-path models/Qwen3.5-4B \
  --train-jsonl data/sft_train_track1_gold.jsonl \
  --output-dir runs/qwen35-bf16-offload \
  --max-length 8192 --epochs 2 --save-steps 50 \
  --per-device-batch-size 1 --gradient-accumulation-steps 8 \
  --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --learning-rate 5e-5 --warmup-ratio 0.05 --seed 42
```

Nếu ngắt, dùng lại **cùng mọi tham số/config**, thêm `--resume-from-checkpoint runs/qwen35-bf16-offload/checkpoint-N` với checkpoint hợp lệ. Phải giữ đầy đủ file DeepSpeed, optimizer, scheduler, RNG và Trainer state; chỉ adapter không đủ exact resume. Hãy kiểm tra resume bằng probe độc lập trước khi tin checkpoint. `save_total_limit=2` sẽ xoá checkpoint cũ: copy bản epoch1 ra nơi an toàn nếu cần so sánh. Giữ checkpoint + log + manifest cho team, không chỉ adapter.

ZeRO-3 có thể lưu checkpoint sharded, không mặc định nạp được bằng `PeftModel.from_pretrained`; export adapter cần được kiểm tra sau train. Thử resume 1 step và nạp adapter vào base riêng, so sánh output trước khi công bố thành công. Xem https://huggingface.co/docs/transformers/main/deepspeed .

## Cần trả lại cho team

- Model revision/hash, hash dataset, script/config đã chạy, GPU/driver/Torch/Transformers/PEFT/DeepSpeed và lệnh chính xác.
- Log probe dài nhất, peak VRAM/RAM, throughput, số records bị loại (phải 0) và loss.
- Checkpoints đầy đủ + adapter export hợp lệ nếu đã kiểm tra, test resume, thời gian/epoch, lỗi OOM nếu gặp.
- Không gửi public data, API tokens, environment state hoặc credentials. Dừng và gửi log nếu lỗi thay vì đổi qua 4-bit, giảm dữ liệu, bỏ loss weighting hoặc đổi model mà không báo.

Phiên bản gói này thay dataset cũ bị sai transcript history bằng candidate gold-only. Với effective batch 8, hai epochs khoảng 318 optimizer steps, tùy cách Trainer xử lý batch cuối.

## Bàn giao kết quả cho team

Sau khi hoàn tất, tạo `results/<run-id>.md` trong folder này, ghi GPU, model revision, phiên bản package, lệnh, seed, dataset SHA, cấu hình, probe VRAM/RAM, thời gian, loss và đường dẫn checkpoint/adapter. File báo cáo có thể commit vào repo sau khi kiểm tra.

`runs/`, `models/`, log và weights được Git ignore: fetch code **không tự tải model hay adapter**. Gửi checkpoint DeepSpeed đầy đủ và adapter qua kênh lưu trữ riêng của team; ghi SHA256 và vị trí tải trong báo cáo. Không commit dữ liệu public, token hoặc credentials. Trước khi train xác nhận script/data hash khớp `manifest.json`.
