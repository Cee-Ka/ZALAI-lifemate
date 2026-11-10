# Chạy baseline → submission.jsonl

Chạy mọi lệnh từ thư mục repo:

```bash
cd /home/ceeka/Documents/Challenges/ZALAI-lifemate
```

**Baseline hiện có:** Gipformer P2 fine-tuned → transcript cache → Agent89 → ToolEnv. Đây là cách tạo file bằng các thành phần đã có kết quả đánh giá. Qwen3.5 đã train/vote3 chưa được bàn giao trong repo; không thay bằng base Qwen3.5 chưa fine-tune.

## 1. Chuẩn bị một lần

Cần có các thư mục sau, ngoài source code:

| Đường dẫn | Nội dung |
|---|---|
| `data/public_test/` | JSONL, audio, catalog, official `zaic_tools` và environment fixtures gốc |
| `reports/p2-gipformer-ft/onnx_exported/` | `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt` của Gipformer P2 |
| `models/qwen2.5-3b-instruct/` | Base Qwen2.5-3B-Instruct + tokenizer đầy đủ |
| `models/agent89/` | Adapter Agent89, gồm config và `adapter_model.safetensors` |

**Hai model Agent đã được bổ sung local và kiểm tra SHA256.** Chi tiết nằm trong `models/agent89-local-manifest.json`. SHA256 weights Agent89 là:

```text
31215767f2c653fea8712f9001f82f681835008078892a27de08defd30f265bc
```

Không dùng nhầm `models/lifemate-lora` cũ. `models/qwen2.5-3b-tokenizer` chỉ là tokenizer test, không phải base model.

Dùng Python 3.11 với môi trường ML đã kiểm chứng có Torch/CUDA, Transformers, PEFT, bitsandbytes, NumPy, soundfile, sherpa-onnx và pytest. Nếu tạo môi trường mới, có thể bắt đầu bằng:

```bash
uv sync --extra ml --extra eval
uv pip install sherpa-onnx
```

Các lệnh cài đặt cần mạng; pin bộ phiên bản chạy ổn trước khi bàn giao. Lockfile hiện tại không phải chứng nhận mọi môi trường GPU sẽ tương thích. Sau khi đã có dependencies và weights, bật offline:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=.
```

## 2. Chạy Gipformer để tạo transcript public test

ASR chạy CPU; chỉ đọc audio, không đọc protected state. Đoạn dưới nhận diện câu hiện tại và tối đa ba lượt user audio gần nhất theo policy hiện có. Không sử dụng transcript gold.

```bash
uv run --no-sync python - <<'PY'
import json, time
from pathlib import Path
from src.asr.gipformer import GipformerASR
from scripts.predict import _compute_sha256, _compute_weights_sha256, _extract_user_history_targets

split_dir = Path('data/public_test')
items = [json.loads(line) for line in (split_dir / 'public_test.jsonl').read_text().splitlines() if line.strip()]
assert len({x['id'] for x in items}) == len(items), 'Duplicate input IDs'
model_dir = Path('reports/p2-gipformer-ft/onnx_exported')
output = Path('runs/public-v3/transcripts.json')
assert not output.exists(), 'Cache đã tồn tại: dùng lại hoặc chọn thư mục run mới'
asr = GipformerASR(model_dir, quantize='fp32', num_threads=2)
asr.load()
cache = {'meta': {
    'version': '2.1', 'asr_model': str(model_dir), 'asr_adapter': None,
    'asr_weights_sha256': _compute_weights_sha256(model_dir),
    'history_policy': 'recent_3_user_audio', 'merge_adapters': False,
}, 'samples': {}}
output.parent.mkdir(parents=True, exist_ok=True)
for index, item in enumerate(items, 1):
    start = time.monotonic()
    final = asr.transcribe(split_dir / item['audio'])
    final_ms = (time.monotonic() - start) * 1000
    start = time.monotonic()
    history = {str(i): asr.transcribe(split_dir / item['history'][i]['audio'])
               for i in _extract_user_history_targets(item)}
    history_ms = (time.monotonic() - start) * 1000
    assert final.strip() and all(t.strip() for t in history.values()), item['id']
    cache['samples'][item['id']] = {
        'final_transcript': final, 'history_transcripts': history,
        'audio_sha256': _compute_sha256(split_dir / item['audio']),
        'asr_final_ms': final_ms, 'asr_history_ms': history_ms,
    }
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf-8')
    temp.replace(output)
    print(f"[{index}/{len(items)}] {item['id']}", flush=True)
print('Cache SHA256:', _compute_sha256(output))
PY
```

Nếu ASR trả transcript rỗng, lệnh dừng để kiểm tra audio; không âm thầm đoán nội dung. Nếu cache mới chỉ tạo được một phần, đổi tên/giữ bản đó để debug rồi chọn run mới. Không lấy cache dev200 dùng cho public test.

## 3. Chạy Agent → submission.jsonl

Ví dụ cho GPU local 4GB: **NF4**, history tools, prefix cache và lowercase. Giữ schema-limit20 để dùng cấu hình tham chiếu đã đo; full-schema/weekday là candidate khác cần đánh giá riêng trước khi nộp.

```bash
CACHE_SHA=$(sha256sum runs/public-v3/transcripts.json | cut -d ' ' -f 1)

uv run --no-sync python scripts/predict.py \
  --split public_test \
  --input data/public_test/public_test.jsonl \
  --output runs/public-v3/submission.jsonl \
  --trace runs/public-v3/trace.jsonl \
  --mode cached_diagnostic \
  --cache runs/public-v3/transcripts.json \
  --frozen-cache-sha256 "$CACHE_SHA" \
  --asr-model reports/p2-gipformer-ft/onnx_exported \
  --agent-model models/qwen2.5-3b-instruct \
  --adapter models/agent89 \
  --agent-quantization nf4 \
  --history-tools --reuse-prefix-cache --lowercase-user \
  --schema-limit 20
```

Frozen cache buộc đủ transcript và đúng hash, tránh fallback sang PhoWhisper. Không thêm `--merge-adapters` vào lệnh này vì metadata cache đang đặt `false`. Chạy lại đúng lệnh có thể resume; không ghép kết quả từ các cấu hình khác nhau. Muốn smoke trước, dùng output/trace khác và thêm `--max-samples 5`.

Đây là **hai stage chạy tuần tự**, phù hợp VRAM local; không phải bằng chứng online E2E đạt deadline trên máy chấm. Không suy điểm public từ điểm dev. Nếu đổi agent/precision/prompt, cần chấm lại dev200 trước.

## 4. Kiểm tra file trước khi nộp

```bash
uv run --no-sync python - <<'PY'
import json, hashlib
from pathlib import Path
from collections import Counter

source = Path('data/public_test/public_test.jsonl')
pred = Path('runs/public-v3/submission.jsonl')
items = [json.loads(x) for x in source.read_text().splitlines() if x.strip()]
lines = pred.read_text(encoding='utf-8').splitlines()
assert lines and all(x.strip() for x in lines), 'Blank line'
rows = [json.loads(x) for x in lines]
ids = [x['id'] for x in rows]
assert len(ids) == len(set(ids)) == len(items)
assert set(ids) == {x['id'] for x in items}
for row in rows:
    assert set(row) == {'id', 'tool_calls', 'state_hash'}, row['id']
    assert isinstance(row['tool_calls'], list), row['id']
    assert isinstance(row['state_hash'], str) and row['state_hash'], row['id']
    for call in row['tool_calls']:
        assert isinstance(call, dict) and isinstance(call.get('name'), str)
        assert isinstance(call.get('arguments'), dict)
trace = [json.loads(x) for x in Path('runs/public-v3/trace.jsonl').read_text().splitlines() if x.strip()]
assert len(trace) == len(items) and {t['sample_id'] for t in trace} == set(ids)
print('Stop reasons:', dict(Counter(t.get('final_stop_reason') for t in trace)))
errors = [t['sample_id'] for t in trace if t.get('error') or t.get('final_stop_reason') == 'timeout']
assert not errors, f'Có error/timeout, kiểm tra trace: {errors}'
print('Samples:', len(rows))
print('SHA256:', hashlib.sha256(pred.read_bytes()).hexdigest())
print('File để nộp:', pred.resolve())
PY
```

Bước này kiểm tra cấu trúc/đủ IDs/trace, **không chấm độ đúng tool và state** của public vì không có nhãn. Chạy thêm validator chính thức theo README của SDK đã được BTC cấp, nếu có; không tạo thêm ToolEnv chỉ để validate file. Dataset hiện có 634 samples; kiểm tra theo manifest thực tế khi BTC phát hành split khác.

File cuối để team tải lên: **`runs/public-v3/submission.jsonl`**. Giữ kèm `trace.jsonl`, run metadata và SHA256. Chưa có lượt chạy public đầy đủ cho recipe này trong snapshot; tài liệu mô tả đường chạy qua source hiện có, không tuyên bố submission đã được tạo hay nghiệm thu.
