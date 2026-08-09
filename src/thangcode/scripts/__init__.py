"""Các chương trình chạy từ dòng lệnh, mỗi file một mục đích rõ ràng.

Xem dữ liệu thô::

    python src/thangcode/scripts/inspect_pcd.py --agent 2 --n 10
    python src/thangcode/scripts/inspect_frame.py
    python src/thangcode/scripts/summarize_dataset.py

Kiểm chứng từng bước của chuỗi xử lý::

    python src/thangcode/scripts/check_transform.py     # transform UAV -> xe
    python src/thangcode/scripts/check_association.py   # ghép cặp object
    python src/thangcode/scripts/run_tracking.py        # tracking + so sánh

Script chỉ đọc dataset và ghi kết quả vào ``data_exploration/``; không script
nào sửa dữ liệu gốc.
"""
