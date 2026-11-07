# Báo cáo baseline LifeMate — checkpoint-89

## Phạm vi chốt

Chốt một baseline tham chiếu để team hiểu, tiếp nhận và phát triển tiếp: Agent checkpoint-89 với ASR Medium gốc, cấu hình đã được đánh giá online trên dev. Đây là mốc thông tin kỹ thuật, không tuyên bố hoàn thành nghiệm thu cuộc thi hoặc phát hành bản code mới.

## Kiến trúc

```mermaid
flowchart LR
    A[Audio lượt cuối và tối đa 3 lượt user trước] --> B[PhoWhisper-medium + LoRA]
    B --> C[Transcript NFC và chuẩn hóa văn bản]
    C --> D[Qwen2.5-3B + LoRA checkpoint-89]
    H[Context, tool schemas và history tool observations] --> D
    D --> E[Parse JSON, chuẩn hóa arguments và schema/ID guard]
    E --> F[ToolEnv: thực thi tool]
    F -->|Observation cho lượt tiếp theo| D
    F --> G[tool_calls và state_hash]
```

ASR nhận dạng tiếng Việt; Agent chọn tool và tham số dựa trên yêu cầu, schema và kết quả tool. Mỗi mẫu dùng đúng một ToolEnv. Guard kiểm tra cấu trúc và bằng chứng ID; thông tin bắt buộc thiếu dùng sys.ask_missing_info, ngoài phạm vi trả chuỗi tool rỗng. Không truy cập trực tiếp file môi trường để suy ra hành động.

Agent dùng Transformers với greedy decoding, tối đa 6 lượt và 192 token sinh mỗi lượt. Có tái sử dụng prefix KV cache; parser có sửa lỗi JSON giới hạn, chưa phải constrained generation. ITN và grounding thời gian/tham số nằm trong các bước chuẩn hóa của pipeline; không coi chúng là bộ giải ngôn ngữ hoàn hảo.

## Model và cấu hình

| Thành phần | Cấu hình giữ lại |
|---|---|
| ASR | vinai/PhoWhisper-medium + LoRA gốc tại models/phowhisper-medium-lora/best |
| Agent | Qwen/Qwen2.5-3B-Instruct + checkpoint-89 từ lifemate-goal-train-c18b9aa9-2 |
| Runtime tham chiếu | Dense FP16, merge adapters, reuse prefix cache |
| History | recent_3_user_audio, strip gold transcript; **history_tools=true** |
| Determinism | Greedy temperature=0, seed=42; replay toàn bộ chưa nghiệm thu |
| Context | Mặc định Agent 8192 token, cap 16384 |
| Deadline | Decision budget 24s, safeguard 24,5s/mẫu |
| Offline | Local weights, HF_HUB_OFFLINE=1 |

Pipeline cỡ 4B tham số, dưới trần tổng 6B và Agent dưới 5B theo thiết kế; khi đóng gói triển khai phải kiểm kê số tham số duy nhất thực tế và model identities. Không gộp PhoWhisper-large vào bản bàn giao này.

Adapter **models/lifemate-lora mặc định là bản cũ**, không phải checkpoint-89. Phải chỉ định đường dẫn hoặc archive đã remap checkpoint-89; đối chiếu SHA trong manifest.

## Dữ liệu và huấn luyện

Split cố định: 1345 train / 200 dev từ dữ liệu có nhãn; public test không dùng để train. Agent đã qua SFT/continuation, checkpoint-89 được chọn qua local screening; các checkpoint sau không cải thiện. Dữ liệu SFT có transcript gold và noisy, loss trên action assistant. Recipe và trạng thái train chi tiết nằm trong training_manifest.json của checkpoint; thông tin trong báo cáo không thay thế artifact này.

## Kết quả đã có bằng chứng

| Phép đo | Mean Score | State Acc | Tool exact | Tool F1 |
|---|---:|---:|---:|---:|
| Checkpoint-89 online E2E, T4, history tools bật | **37,2679%** | **44,50%** | **32,50%** | **51,9860%** |
| Checkpoint-89 cached dense FP16, history tools bật | 37,7679% | 45,00% | 33,00% | 52,4702% |
| Checkpoint-89 local cached NF4 | 39,5861% | 49,50% | 33,00% | 52,7501% |
| Gold final diagnostic, cùng history audio | 49,3071% | 58,50% | 42,00% | 63,7265% |

**Kết quả dev tốt nhất: 39,5861% cached local NF4. Kết quả online đã xác minh: 37,2679% T4 Dense FP16.** Không so local cached với online để suy ra riêng tác động quantization/ASR; gold diagnostic không phải điểm triển khai hay trần đảm bảo.

Run online pckhanh/lifemate-goal-eval-c18b9aa9-1 v1 có đủ 200 dự đoán, 0 crash/exception và **2 logical timeouts**. Latency p50=12,14s, p95=21,27s, max=23,816s. runtime_valid=true không có nghĩa mọi mẫu đều hoàn tất hành động trước deadline. Mean Score tăng 7,4429 điểm phần trăm so online reference 29,8250%.

### Phụ lục tái lập 07/11/2026

Job pckhanh/lifemate-checkpoint89-dense-history-e2e với checkpoint89, Medium gốc, dense FP16 merged, prefix cache và history tools bật đã chạy đủ 200 unique IDs ở mỗi chế độ:

| Phép chạy | Mean | Timeout / crash | p50 / p95 / max | Peak allocated / reserved |
|---|---:|---:|---|---|
| Cached | 37,7679% | 0 / 0 | 8,20 / 15,46 / 20,09 s | 8551,9 / 8862 MiB |
| Online E2E | 37,2679% | 2 / 0 | 11,81 / 20,51 / 23,83 s | 10008,8 / 10324 MiB (joint ASR+Agent) |

Online khớp nguyên vẹn 200/200 prediction records lịch sử. Cached khớp điểm 200/200, nhưng chỉ khớp nguyên vẹn 197/200 records; không gọi score ties là giống tuyệt đối tool calls. Online so cached có 199 score ties và một mẫu mất 1 điểm vì timeout, giảm Mean 0,50 điểm phần trăm. Có hai logical timeouts tổng cộng, không phải chỉ một.

Bật history tools trên matched cached control phục hồi +5,6357 điểm phần trăm so dense không history; 21 wins / 8 losses / 171 ties. Đây là bằng chứng trong đối chứng này, không phải bảo đảm mức tăng tương tự trên public.

Thời gian tính theo sample trace khác subprocess wallclock: cached 1613,7s + init 16,9s; online 2356,5s + init 20,9s. Joint reserved 10324 MiB (~10,08 GiB) đo trên T4; chưa phải số đo A30. Tổng job wallclock 4143,4s; quota/GPU-hours phải căn cứ số GPU được cấp, không suy ra chỉ từ wallclock. Artifacts có cả job-failure.json của lần trước; khi kiểm tra provenance phải phân biệt với lần đã sinh job-complete.json, không coi mọi file cùng thư mục thuộc cùng version.

Scorer repo tính điểm từng mẫu: Tool-F1 nếu state_hash khớp, ngược lại bằng 0; Mean Score là trung bình điểm mẫu. Các chỉ số này chưa được xác nhận bằng public leaderboard hoặc scorer độc lập của BTC.

## Thí nghiệm không đưa vào baseline

Pilot tiếp tục train Medium giảm WER nhưng cached task Mean giảm 37,7679% → 36,3262%; không promote. Runtime comparison mới với history_tools=false cho dense 32,1321%/0 timeout, NF4 33,6107%/23 timeout trên 200 cached mẫu. Hai arm so được với nhau nhưng khác chính sách baseline lịch sử; không dùng chúng thay điểm online 37,2679%. Dense là lựa chọn cho lần kiểm chứng tiếp theo nhờ độ trễ thấp hơn trên T4.

Phụ lục 07/11: PhoWhisper-large v6 đã COMPLETE phần P1 pretrained matched cached evaluation, cùng Agent89 và history tools bật. Medium đạt Mean 37,7679%, State 45%; Large pretrained đạt Mean 32,5512%, State 42%. Large giảm 5,2167 điểm phần trăm, 15 wins / 30 losses / 155 ties. Cả hai có 200 mẫu, không crash/timeout trong Agent cached; Large có 1 parse_error. Chưa train LoRA Large và chưa đo online E2E Large. Giữ Medium; kết quả này chỉ bác bỏ việc thay ngay bằng Large pretrained, không kết luận Large fine-tuned không có tiềm năng. Nguồn: reports/asr-large/codex-summary-v6/asr-large/result.json và paired.json. Nhánh Antigravity online được quản lý độc lập; tài liệu không khởi chạy lại job.

## Hạn chế và việc tiếp nối

- Chưa có điểm public test; không dự báo leaderboard từ dev 200 mẫu.
- Chưa nghiệm thu A30 24GB hoặc deterministic replay đầy đủ trên các phần cứng. Đã đo joint ASR+Agent VRAM trong online T4 ở phụ lục; VRAM cached Agent không đại diện cho E2E.
- Source hiện tại khác snapshot run lịch sử; dependency và base model/tokenizer identities cần giữ theo manifests nguồn, không cài tùy ý bản mới nhất.
- Còn lỗi thực thể ASR, chọn tool/arguments, thiếu/thừa call và dừng sớm; gold diagnostic cho thấy dư địa nhưng không bảo đảm đạt mức đó.
- Team tiếp nhận baseline này để tích hợp; chủ thí nghiệm cập nhật kết quả hai job bằng phụ lục mới. Chỉ đổi baseline khi có paired evidence và full online gate, không chỉ dựa WER hoặc cached score.

Nguồn: docs/baseline-40-45-progress.md; reports/goal-40-45/checkpoint89-online-review.md; checkpoint89-diagnostics.md; artifacts online và runtime comparison được liệt kê trong manifest bàn giao.
