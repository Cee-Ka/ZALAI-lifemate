# Bàn giao thông tin baseline LifeMate

Ngày lập: 07/11/2026. Đây là bộ bàn giao thông tin, cấu hình và bằng chứng; chưa phải release triển khai đã nghiệm thu trên A30. Hai job Kaggle tiếp tục hoạt động độc lập; kết quả mới chỉ bổ sung trong báo cáo sau.

Đọc theo thứ tự:

1. [Báo cáo baseline](baseline-report.md): kiến trúc, checkpoint chốt, kết quả và hạn chế.
2. [Hướng dẫn tiếp nhận](reproduction.md): tài nguyên cần chuyển, lệnh chạy và trách nhiệm tiếp nhận.
3. [Manifest](manifest.json): hashes tài nguyên và nguồn bằng chứng tại thời điểm bàn giao.
4. [Mục lục tài nguyên (Artifact Index)](artifact-index.json): danh mục chi tiết các tệp trọng số, dữ liệu và evidence cần chuyển riêng.

**Baseline checkpoint-89 đạt tốt nhất 39,5861% Mean Score dev cached trên local NF4; đã xác minh online E2E đạt 37,2679% trên T4 Dense FP16.** Đây là hai điều kiện đo khác nhau của cùng checkpoint, không phải điểm public test.

**Cấu hình bàn giao:** PhoWhisper-medium + LoRA ASR gốc → Agent Qwen2.5-3B-Instruct + LoRA checkpoint-89, dense FP16 merged cho online, prefix cache và history tool observations bật.

Phụ lục Large: Kaggle v6 đã COMPLETE phần pretrained matched cached evaluation. Medium đạt 37,7679%, Large pretrained đạt 32,5512%; giữ Medium. Chưa train LoRA Large và chưa có online gate Large. Báo cáo nguồn: reports/asr-large/codex-summary-v6/asr-large/result.json.

Mã nguồn workspace hiện có thay đổi chưa commit và thí nghiệm đang diễn ra. Manifest phân biệt nguồn của run đã đo với source hiện tại. Không gắn điểm lịch sử cho một bản code mới khi chưa tái lập.

Phụ lục tái lập: job lifemate-checkpoint89-dense-history-e2e đã tái lập 37,2679% online, 200/200 dự đoán khớp lịch sử, 0 crash và 2 logical timeouts. Joint peak reserved VRAM trên T4 là 10324 MiB (~10,08 GiB), p95=20,51s. Baseline đủ bằng chứng để bàn giao thông tin; nghiệm thu A30 và public score vẫn còn mở.

Chỉ chia sẻ thư mục docs/handoff là đủ đọc báo cáo. Để team chạy được, cần chuyển thêm weights, dữ liệu/SDK và artifacts được liệt kê trong reproduction.md; những tài nguyên này thường không nằm trong Git.
