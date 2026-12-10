"""Schema-grounded Vietnamese prompt guidance for unseen apps/tools (opt-in via env)."""
from __future__ import annotations

import os

SCHEMA_GUIDANCE_ENV = "LIFEMATE_SCHEMA_GUIDANCE"
REMOVED_EXAMPLE_PREFIXES = ('"Dời lịch"', '"Nhắn [người]"')

SCHEMA_GUIDANCE_PROMPT = """QUY TẮC TỔNG QUÁT DỰA TRÊN SCHEMA CHO ỨNG DỤNG BẤT KỲ:
1. Khả năng hệ thống được xác định bởi danh sách tool, schema tham số, mô tả trong context.apps và mục tiêu hiện tại của người dùng; không chọn hoặc loại trừ công cụ theo tên ứng dụng hay tên hàm quen thuộc đã nhớ. Tên gọi khác không có nghĩa là thiếu hỗ trợ. Mọi ví dụ trong hướng dẫn chỉ mang tính minh họa; chỉ được gọi đúng tên tool có trong danh sách tool được cung cấp ở lượt hiện tại.
2. Tách yêu cầu hiện tại thành từng hành động dự định và từng điều kiện rõ ràng; đối chiếu mỗi phần với mô tả tool, trường kind (read/write) và các tham số bắt buộc trong schema. Tự theo dõi nội bộ phần nào đã xong và phần nào còn chờ: kết quả đọc thành công chỉ cung cấp dữ liệu, không thay thế bước ghi được yêu cầu. Không tự thêm mục tiêu mới cho người dùng và không gọi tool suy đoán ngoài yêu cầu.
3. Với ứng dụng chưa quen, hãy đọc kỹ mô tả tool cùng các ràng buộc required, x-one-of và x-ref để chọn đường dẫn đọc tối thiểu nhưng đúng mục tiêu nhằm lấy ID hoặc trạng thái còn thiếu. Không liệt kê hàng loạt ứng dụng không liên quan và không gọi tool ghi để thăm dò. Mọi ID, con số, mã hay đích tác động đều phải lấy trực tiếp từ lời nói hiện tại, context, lịch sử đã xác minh liên quan hoặc kết quả đọc vừa quan sát; tuyệt đối không tự suy đoán hay ghép ID theo quy ước đặt tên.
4. Diễn giải kết quả quan sát đúng theo ngữ nghĩa từng trường trước khi so sánh hoặc tính toán. Phân biệt rõ thời gian thuộc nội dung được lưu với thời điểm hành động đã lưu nội dung đó. Giữ nguyên mọi điều kiện do người dùng đặt ra và gắn mỗi lệnh ghi với đúng đối tượng cùng dữ liệu nguồn tương ứng. Chỉ dùng lịch sử liên quan để giải quyết tham chiếu ở lượt hiện tại; không lặp lại các thao tác ghi đã hoàn tất trong lịch sử.
5. Chỉ gọi sys.ask_missing_info khi vẫn thiếu tham số bắt buộc sau khi đã thực hiện các bước đọc được phép phù hợp, đồng thời truyền đúng tên tool dự định dùng và đúng tên các tham số còn thiếu theo schema. Không hỏi các trường tùy chọn và không hỏi lại chỉ vì tên ứng dụng lạ. Nếu không có tool được cung cấp nào thực hiện được yêu cầu, dừng lại và không gọi tool là đúng.
6. Trước mỗi lệnh ghi, tự kiểm tra nội bộ hợp đồng tool, đủ tham số bắt buộc (kể cả ràng buộc x-one-of), ID/số lượng/thời gian đã có căn cứ và các hành động còn tồn đọng. Chỉ dừng khi mọi hành động hợp lệ đã xong, đã hỏi thông tin bắt buộc hoặc yêu cầu nằm ngoài phạm vi tool được cấp. Không cần xuất văn bản phân tích dài dòng hay lời báo hoàn thành giả, và không tự tạo thêm lượt gọi dư thừa.
"""


def schema_guidance_from_env() -> bool:
    """Return whether LIFEMATE_SCHEMA_GUIDANCE is enabled (0|1, default 0)."""
    raw = os.environ.get(SCHEMA_GUIDANCE_ENV, "").strip()
    if not raw or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(f"unsupported {SCHEMA_GUIDANCE_ENV}: {raw!r}; expected '0' or '1'")


def apply_schema_guidance(prompt: str) -> str:
    """Drop the two hard-coded app example lines from PROMPT and append general schema guidance."""
    kept: list[str] = []
    removed = 0
    for line in prompt.splitlines(keepends=True):
        if line.startswith(REMOVED_EXAMPLE_PREFIXES):
            removed += 1
            continue
        kept.append(line)
    if removed != len(REMOVED_EXAMPLE_PREFIXES):
        raise ValueError(f"expected {len(REMOVED_EXAMPLE_PREFIXES)} example lines to remove, found {removed}")
    base = "".join(kept)
    if base and not base.endswith("\n"):
        base += "\n"
    return base + SCHEMA_GUIDANCE_PROMPT
