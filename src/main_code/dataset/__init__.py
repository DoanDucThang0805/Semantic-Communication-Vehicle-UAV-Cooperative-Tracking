"""main_code.dataset — Orchestration xây bảng candidate huấn luyện RF (Nhóm 6).

Thuộc: Nhóm 6 (work_breakdown.md): WI-6.0 .. WI-6.2.
Định nghĩa/công thức gốc: feature_plan.md mục 7 (quy trình tạo 1 hàng dữ liệu).

Vai trò:
    Lặp sequence/frame/candidate theo đúng thứ tự bắt buộc, gọi lần lượt
    main_code.tracking (predict/associate/update), main_code.features (build
    16 feature), main_code.labels (chỉ khi split hợp lệ), ghi kết quả thành
    bảng candidate. Module dự kiến: candidate_dataset.py.

    Đây là subpackage DUY NHẤT được phép import cả main_code.features lẫn
    main_code.labels cùng lúc — mọi ranh giới G0 giữa 2 subpackage đó được
    main_code.dataset canh giữ bằng cách kiểm tra split trước khi gọi
    labels (main_code.core.schema.validate_split_for_utility_training).

Phụ thuộc module nội bộ:
    main_code.core, main_code.data, main_code.tracking, main_code.features,
    main_code.labels, main_code.channel.

Không được phụ thuộc ngược:
    main_code.model (Nhóm 7) chỉ được đọc OUTPUT (bảng candidate) của
    subpackage này, không được import ngược lại candidate_dataset.py.
"""
