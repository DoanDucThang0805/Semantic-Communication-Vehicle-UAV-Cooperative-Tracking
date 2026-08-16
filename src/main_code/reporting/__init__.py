"""main_code.reporting — Thống kê, gates G0-G5, bảng kết quả cuối (Nhóm 10-11).

Thuộc: Nhóm 10 (WI-10.1 .. WI-10.3) và Nhóm 11 (WI-11.1 .. WI-11.3),
work_breakdown.md.
Định nghĩa/công thức gốc: bản thảo mục 5.5 (paired bootstrap), mục 5.6
(gates G0-G5), Bảng 3 hướng dẫn tối ưu tài nguyên.

Vai trò:
    Paired bootstrap theo sequence, đánh giá 6 gate còn lại (G0 đã tự kiểm
    ở main_code.dataset), channel sweep replay, và xuất bảng kết quả cuối
    (bảng chính trên `val`, bảng ablation, kết luận đúng mức bằng chứng).
    Module dự kiến: bootstrap.py, gates.py, report.py.

Phụ thuộc module nội bộ:
    main_code.core, main_code.evaluation, main_code.model (Spearman/AUROC),
    main_code.dataset (trạng thái kiểm tra G0).

Không được phụ thuộc ngược:
    Đây là subpackage ở tầng cao nhất (chỉ đọc kết quả từ các subpackage
    khác) — không subpackage nào được import ngược lại reporting.
"""
