# Smoke test v1.5

- Unit tests toàn gói: **31/31 PASS**.
- Micro pipeline T0 -> T7: **hoàn tất** trên fixture nhỏ; trạng thái khoa học của fixture không được dùng làm kết quả bài báo.
- `--resume` trên pipeline đã hoàn tất: **PASS**, thời gian chạy lại khoảng 2.4 s trong môi trường kiểm tra; các checkpoint không bị tính lại.
- T1 hỗ trợ tái sử dụng bảng temporal label có audit H/gamma/packet/split/sequence trước khi chấp nhận.
- Ghi file CSV/JSON dùng ghi tạm rồi đổi tên nguyên tử; checkpoint policy/rate và fold độc lập.

Smoke test chỉ xác nhận logic phần mềm và khả năng phục hồi, không xác nhận hiệu quả khoa học trên V2U4Real.
- Reuse temporal labels: **PASS**; code kiểm tra H=5, gamma=0.9, 208 bit, split, sequence và khóa candidate `(sequence_id, frame_id, frame_candidate_index, source_object_id)` trước khi chấp nhận.
