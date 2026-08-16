"""main_code.model — Huấn luyện Random Forest, chọn ngưỡng tau (Nhóm 7).

Thuộc: Nhóm 7 (work_breakdown.md): WI-7.1 .. WI-7.4.
Định nghĩa/công thức gốc: feature_plan.md mục 6.4; bản thảo mục 4.2, eq. 8.

Vai trò:
    Fit RandomForestRegressor trên split "utility_train", chọn ngưỡng tau
    trên "utility_calibration" (Quantile 0.7), đánh giá Spearman/AUROC, rồi
    đóng băng (f_theta, tau) thành 1 artifact dùng lại xuyên suốt Nhóm 8-11.
    Module dự kiến: train_utility_model.py.

Phụ thuộc module nội bộ:
    main_code.core (constants: RF_N_ESTIMATORS, RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF, RF_N_JOBS, THRESHOLD_QUANTILE).

Không được phụ thuộc ngược:
    main_code.policy (Nhóm 8) chỉ được đọc artifact đã đóng băng (WI-7.4),
    tuyệt đối không được gọi lại bất kỳ hàm fit nào trong subpackage này.
"""
