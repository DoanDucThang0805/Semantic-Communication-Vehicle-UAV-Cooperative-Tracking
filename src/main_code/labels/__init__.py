"""main_code.labels — Nhãn utility ngoại tuyến (counterfactual) cho RF (Nhóm 4).

Thuộc: Nhóm 4 (work_breakdown.md): WI-4.1 .. WI-4.6.
Định nghĩa/công thức gốc: feature_plan.md mục 6.

Vai trò:
    Khớp candidate với ground truth ngoại tuyến, tính loss trước/sau một
    Kalman update giả định trên bản sao tracker, trả về utility u = ell^- -
    ell^+. Module dự kiến: utility_label.py.

Phụ thuộc module nội bộ:
    main_code.core, main_code.tracking (dùng lại kalman_update, deep-copy
    tracker), main_code.data (đọc bảng ground truth từ gt_extractor).

Không được phụ thuộc ngược:
    KHÔNG module nào ngoài main_code.dataset (orchestration, Nhóm 6) được
    import subpackage này — đặc biệt main_code.features và main_code.policy
    tuyệt đối không được import labels (ràng buộc G0). Chỉ được gọi khi
    split thuộc UTILITY_TRAINING_SPLITS (main_code.core.schema).
"""
