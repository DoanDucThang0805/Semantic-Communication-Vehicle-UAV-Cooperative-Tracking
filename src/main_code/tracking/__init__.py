"""main_code.tracking — Receiver tracker: predict, associate, Kalman update (Nhóm 2).

Thuộc: Nhóm 2 (work_breakdown.md): WI-2.1 .. WI-2.6.
Định nghĩa/công thức gốc: feature_plan.md mục 4.

Vai trò:
    Cài đặt mô hình constant-velocity Kalman filter phía receiver: trạng
    thái track, dự đoán, đo lường, 2 kiểu association (Hungarian cho
    vehicle, nearest-in-gate cho UAV candidate), vòng đời track. Module dự
    kiến: receiver_tracker.py.

    kalman_update() trong module này PHẢI là hàm thuần và được dùng lại y
    hệt ở cả cập nhật thật (main_code.policy) lẫn cập nhật giả định
    (main_code.labels) — không viết 2 phiên bản khác nhau.

Phụ thuộc module nội bộ:
    main_code.core (schema, constants).

Không được phụ thuộc ngược:
    tracking không được biết gì về ground truth, nhãn utility, hay policy
    — chỉ thao tác trên trạng thái track và quan sát detector.
"""
