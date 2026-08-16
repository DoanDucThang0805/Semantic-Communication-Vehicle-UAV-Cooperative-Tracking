"""main_code.core — Hạ tầng dùng chung: schema cột và hằng số (Nhóm 0).

Thuộc: Nhóm 0 (work_breakdown.md).

Vai trò:
    Chứa 2 module nền mà mọi subpackage khác của main_code đều phụ thuộc:
    schema.py (tên cột, dataclass PolicyFeatures/CandidateRow — WI-0.2) và
    constants.py (toàn bộ tham số đã khóa/chưa khóa — WI-0.2 mở rộng).

Phụ thuộc module nội bộ:
    Không có — đây là subpackage ở tầng thấp nhất, không import từ
    subpackage nào khác trong main_code.

Không được phụ thuộc ngược:
    core không được import bất kỳ subpackage nào khác của main_code (data,
    tracking, features, labels, channel, dataset, model, policy,
    evaluation, reporting) — tránh vòng lặp phụ thuộc.
"""
