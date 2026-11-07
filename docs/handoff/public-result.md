# Baseline 0: public test đầu tiên

User báo điểm trên hệ thống chấm: **26,34000** (ghi nhận 07/11/2026), với file submission-checkpoint89.jsonl,634 mẫu, SHA17893181edd967a132a25830db86d77ae2cc63fd461c90a763a2f9aa9ef274c2. Kết quả do user cung cấp, chưa truy vấn leaderboard độc lập.

File được tạo hoàn toàn local theo hai giai đoạn: PhoWhisper-medium LoRA gốc → Agent89 NF4/BF16, history tools và prefix cache bật. Validation:0 lỗi schema,0 thiếu transcript,0 exception/timeout. Có7 unknown_tool,6 max_turns,6 schema_reject và2 parse_error sample stops; đây là chỉ dấu chẩn đoán, không phải error breakdown có nhãn public.

Các mốc phải ghi đúng điều kiện:39,5861% dev cached local NF4;37,2679% dev online T4 Dense;26,34 public do user báo. Public thấp hơn dev cached13,2461 điểm phần trăm. Không quy toàn bộ chênh lệch cho ASR, quantization hoặc guard khi chưa có đối chứng/nhãn public.

Ưu tiên tiếp theo: phân tích khả năng tổng quát schema/tool và lỗi luồng Agent trên dev; chờ đối chứng Gipformer downstream. Giữ baseline0 làm mốc public, cải tiến trên nhánh riêng. Public input không dùng làm nhãn train hoặc nguồn sửa đáp án thủ công. Tránh liên tục chỉnh theo một điểm public tổng duy nhất.

Nguồn ghi nhận: [public-score.json](public-score.json). Đây là kết quả do người dùng báo, không phải truy vấn leaderboard độc lập.
