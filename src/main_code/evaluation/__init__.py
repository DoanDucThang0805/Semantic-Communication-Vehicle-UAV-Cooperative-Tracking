"""main_code.evaluation — Đánh giá tracking trên tập `val` cục bộ (Nhóm 9).

Thuộc: Nhóm 9 (work_breakdown.md): WI-9.1 .. WI-9.4.
Định nghĩa/công thức gốc: bản thảo mục 5.5 (metric), Bảng 6.

Vai trò:
    Với quỹ đạo track mỗi policy (main_code.policy) và ground truth của
    `val` (main_code.data.gt_extractor, split "val_eval"), tính chẩn đoán
    nội bộ (RMSE_p, recall, precision, Q), evaluator kiểu AB3DMOT (AMOTA,
    AMOTP, sAMOTA, MOTA, MOTP, MT, ML — KHÔNG có sẵn trong V2U4Real/opencood,
    phải tự viết), và communication metrics. Module dự kiến:
    diagnostics.py, tracking_evaluator.py, communication_metrics.py.

    QUAN TRỌNG: mọi output của subpackage này phải gắn cột/nhãn
    evaluation_source = "val_local_eval" — không được gọi là "official
    V2U4Real test" (feature_plan.md mục 2.4).

Phụ thuộc module nội bộ:
    main_code.core, main_code.policy (quỹ đạo track), main_code.data
    (ground truth của val).

Không được phụ thuộc ngược:
    Không subpackage nào khác được phép dùng ground truth của "val_eval"
    ngoài subpackage này.
"""
