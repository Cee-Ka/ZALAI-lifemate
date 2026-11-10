# EDA bộ dữ liệu ZAC 2026 — LifeMate

## 1. Tổng quan

Bộ dữ liệu mô tả các yêu cầu bằng tiếng Việt gửi tới trợ lý cá nhân. Với mỗi yêu cầu cuối cùng, hệ thống cần xử lý âm thanh, hiểu ngữ cảnh và lịch sử, sau đó thực hiện các tool phù hợp trên môi trường ứng dụng của mẫu. Một yêu cầu có thể cần nhiều bước đọc dữ liệu và cập nhật trạng thái, yêu cầu bổ sung thông tin, hoặc không cần gọi tool.

Phân tích sử dụng toàn bộ hai file JSONL trong gói `train+public_test/train+public_test`, phiên bản v3.2.0 theo file `VERSION`. Đơn vị phân tích chính là một mẫu / một yêu cầu cuối, không phải một lượt hội thoại hay một file WAV. Các thống kê bên dưới được tính từ dữ liệu cục bộ; `eda_dataset.py` và `eda_dataset_stats.json` cung cấp cách tái lập và kết quả chi tiết.

| Đặc điểm | Train | Public test |
| --- | --- | --- |
| Số mẫu | 1.545 | 634 |
| ID duy nhất | 1.545 | 634 |
| Transcript yêu cầu cuối `audio_text` | Có | Không |
| Nhãn `label` | Có | Không |
| Mẫu có lịch sử | 1.018 (65,9%) | 419 (66,1%) |
| Tổng lượt trong lịch sử | 6.982 | 2.598 |
| Ứng dụng / tool trong catalog | 46 / 147 | 36 / 122 |

Train chiếm 70,9% trong tổng 2.179 mẫu công khai, public test chiếm 29,1%. Đây là tỷ lệ của hai tập được cung cấp, không bao gồm private test.

## 2. Cấu trúc dữ liệu

- `<split>.jsonl`: mỗi dòng là một đối tượng gồm `id`, đường dẫn `audio`, `context` và `history`. Train bổ sung `audio_text` và `label`.

- `context`: thời gian, múi giờ, vị trí, hồ sơ người dùng và các ứng dụng/tool được cài cho riêng mẫu đó.

- `history`: các lượt user và assistant trước yêu cầu cuối. Lượt user tham chiếu audio; trong train còn có transcript. Lượt assistant có text và có thể có tool call/result.

- `label` của train gồm chuỗi `tool_calls`, `tool_results` tương ứng và `final_state` của các ứng dụng thay đổi.

- `<split>_environment/<id>/state.json`: trạng thái ứng dụng tại thời điểm yêu cầu cuối, sau khi các thao tác trong lịch sử đã được áp dụng. Theo README, agent truy cập dữ liệu qua tool thay vì đọc trực tiếp state.

- `<split>_tools_catalog.json` mô tả schema tool; `zaic_tools` cung cấp môi trường chạy tool cục bộ. `sample_submission.jsonl` là ba ví dụ định dạng bài nộp, không phải nhãn public test.

Catalog là tập tool có thể có trong split; danh sách tool được phép gọi cụ thể nằm trong `context.installed_apps` của từng mẫu. README cũng mô tả `sys.ask_missing_info` là tool meta.

## 3. Âm thanh và văn bản

| Thống kê | Train | Public test |
| --- | --- | --- |
| Số WAV được JSONL tham chiếu, gồm lịch sử | 5.036 | 1.933 |
| Tổng thời lượng yêu cầu cuối | 3,10 giờ | 1,36 giờ |
| Thời lượng yêu cầu cuối trung bình | 7,23 giây | 7,70 giây |
| Trung vị yêu cầu cuối | 6,94 giây | 7,21 giây |
| P95 yêu cầu cuối | 11,84 giây | 13,47 giây |
| Khoảng thời lượng yêu cầu cuối | 1,74–22,33 giây | 1,82–20,24 giây |
| Thời lượng audio lịch sử trung bình | 3,84 giây | 3,90 giây |

Tất cả 6.969 file WAV được tham chiếu đều đọc được header và cùng định dạng 16 kHz, mono, 16-bit. Kiểm tra này xác nhận khả năng mở và metadata, chưa đánh giá chất lượng âm thanh hay nghe toàn bộ nội dung. Tổng thời lượng audio lịch sử lần lượt khoảng 3,73 giờ và 1,41 giờ.

Transcript yêu cầu cuối trong train có trung vị 22 từ tách theo khoảng trắng, trung bình 22,45, P95 là 36 và khoảng 3–67 từ. Không có transcript rỗng. Có một transcript trùng chính xác giữa hai mẫu `train_0061` và `train_0066`; cùng câu chữ không đủ để kết luận hai mẫu trùng hoàn toàn vì `context` và state có thể khác. Toàn bộ 3.491 lượt user trong `history` của train có trường `audio_text`.

Public test không có transcript, do đó không thể tính phân phối độ dài văn bản hay đánh giá chất lượng ASR trên tập này từ dữ liệu được cung cấp. Thời lượng yêu cầu cuối public test dài hơn train về trung bình và P95, nhưng chưa đủ để kết luận sự khác biệt có ý nghĩa thống kê.

## 4. Hội thoại và ngữ cảnh

History có trung vị 2 lượt ở cả hai tập; trung bình là 4,52 lượt ở train và 4,10 ở public test. P95 lần lượt là 20 và 18 lượt, tối đa đều là 24. Số lượt user và assistant bằng nhau trong từng tập: 3.491 mỗi vai ở train và 1.299 mỗi vai ở public test. Mỗi lượt user có audio riêng, nên pipeline cần xét cả chi phí nhận dạng lịch sử và giới hạn ngữ cảnh; không nên chỉ xử lý audio cuối nếu yêu cầu phụ thuộc hội thoại trước đó.

Số app cài trên mỗi mẫu có trung vị 9 ở train và 8 ở public test; khoảng tương ứng là 3–18 và 3–17. Các app được cài phổ biến nhất là `contacts` (887 train, 352 public), `calendar` (871, 342) và `reminders` (871, 333). Tần suất cài đặt chỉ cho biết tool có thể được dùng, không phải nhãn nhu cầu thực tế.

Mọi mẫu dùng múi giờ `Asia/Ho_Chi_Minh`. Thành phố trong `profile` phân bố như sau:

| Thành phố | Train | Public test |
| --- | --- | --- |
| Hà Nội | 791 (51,2%) | 334 (52,7%) |
| TP.HCM | 343 (22,2%) | 145 (22,9%) |
| Đà Nẵng | 242 (15,7%) | 82 (12,9%) |
| Cần Thơ | 92 (6,0%) | 34 (5,4%) |
| Huế | 77 (5,0%) | 39 (6,2%) |

Thời gian hiện tại, địa điểm và `profile` là thông tin hữu ích để diễn giải các yêu cầu tương đối như “ngày mai” hoặc địa điểm quen thuộc. Phân bố trên phản ánh trường `profile`, không chứng minh phân bố giọng vùng miền.

## 5. Nhãn và hành vi tool trong train

Train có tổng 3.541 tool call trong nhãn, trung bình 2,29 call/mẫu; trung vị 2 và tối đa 6. Phân bố số call:

| Số call | Số mẫu | Tỷ lệ |
| --- | --- | --- |
| 0 | 111 | 7,2% |
| 1 | 369 | 23,9% |
| 2 | 428 | 27,7% |
| 3 | 359 | 23,2% |
| 4 | 161 | 10,4% |
| 5 | 107 | 6,9% |
| 6 | 10 | 0,6% |

Trong 3.541 call có 1.599 call `read`, 1.725 call `write` và 217 call `meta`. Có 1.172 mẫu chứa ít nhất một call `write`, 1.073 mẫu chứa ít nhất một call `read` và 217 mẫu chứa call `meta`; các nhóm có thể giao nhau. 1.172 mẫu có `final_state` không rỗng. Mỗi mẫu có tối đa 3 app thay đổi; số lượng app thay đổi trung bình là 0,99.

Các tool được gọi nhiều nhất là `contacts.search` (234), `sys.ask_missing_info` (217), `smart_home.light_set` (126), `reminders.create` (115), `bill_payment.list_bills` (112) và `smart_home.get_status` (107). Phân bố có đuôi dài: nhiều tool trong nhãn chỉ xuất hiện rất ít lần; xem bảng đầy đủ trong file thống kê. Điều này gợi ý cần đánh giá theo từng tool/nhóm tool thay vì chỉ báo cáo điểm trung bình, đồng thời kiểm tra các chuỗi nhiều bước và trường hợp thiếu thông tin.

## 6. Khác biệt catalog train và public test

Hai catalog có 25 app và 88 tool trùng tên. Có 21 app chỉ có trong catalog train và 11 app chỉ có trong catalog public test: `ecommerce`, `event_tickets`, `grocery`, `habit_tracker`, `pantry`, `parking`, `public_transit`, `recipes`, `stocks`, `train_bus_tickets`, `translator`. Ở mức tên tool, 59 tool chỉ có trong train và 34 chỉ có trong public test.

Trong public test, 410/634 mẫu (64,7%) cài ít nhất một app chỉ có trong catalog public; ví dụ `grocery` xuất hiện trong 107 mẫu, `recipes` trong 88 và `parking` trong 87. Đây là khác biệt về khả năng sẵn có, không phải bằng chứng rằng 410 yêu cầu cần gọi app mới: public test không có nhãn để xác minh. Số app/tool trùng được so theo tên, chưa kiểm tra schema của các tool trùng tên có giống nhau hay không.

Khác biệt này khiến việc học thuộc tên và ví dụ train có thể không đủ. Nên cung cấp schema catalog đúng split và danh sách tool được phép theo từng mẫu cho agent, đồng thời xây dựng validation giả lập app/tool chưa thấy để kiểm tra khả năng tổng quát hóa.

## 7. Kiểm tra tính toàn vẹn và hướng xử lý

Không phát hiện ID lặp trong từng split; mọi mẫu đều có các trường cấp cao tương ứng với split. Tất cả đường dẫn audio được tham chiếu mở được bằng thư viện `wave`, và tất cả mẫu đều có `state.json` tại đường dẫn dự kiến. Trong train, mọi mẫu đều có số `tool_calls` bằng số `tool_results`. Các kiểm tra này không xác minh tính đúng đắn ngữ nghĩa, tính hợp lệ schema của mọi call hay khả năng tái tạo chính xác `final_state`.

Đề xuất thực nghiệm:

1. Tách validation từ train, tránh chỉ dựa vào public test; cân nhắc nhóm các yêu cầu trùng hoặc gần trùng và kiểm tra phân bố lịch sử, số bước và loại tool giữa các phần.

2. Đánh giá ASR trên audio cuối và audio lịch sử có transcript train; quan tâm tên riêng, thời gian, địa chỉ, số tiền và ID, vì lỗi ở các thực thể này có thể đổi hành động.

3. Đánh giá riêng lựa chọn tool, đối số, thứ tự call và trạng thái cuối; có nhóm riêng cho không gọi tool, hỏi thiếu thông tin, nhiều bước và tool ít gặp.

4. Dùng `zaic_tools` theo hướng dẫn README, kiểm tra schema trước khi gọi và theo dõi state trong cùng phiên. Không xem state là đầu vào trực tiếp của agent nếu tuân thủ cách sử dụng được mô tả trong gói.

Để tái lập số liệu, chạy `python eda_dataset.py` từ thư mục dự án. Script chỉ đọc dataset và ghi `eda_dataset_stats.json`; thời gian chạy phụ thuộc tốc độ truy cập nhiều file nhỏ. Số liệu có thể thay đổi nếu nội dung dataset được cập nhật.
