"""main_code.data — Nạp dữ liệu thô: detector thật và ground truth (Nhóm 1).

Thuộc: Nhóm 1 (work_breakdown.md): WI-1.0 (chọn/audit sequence), WI-1.1
(detector_export.py), WI-1.2 (data_loader.py), WI-1.3 (gt_extractor.py).

Vai trò:
    Là ranh giới duy nhất giữa main_code và V2U4Real/opencood. Mọi lời gọi
    vào opencood (LateFusionDataset, load_saved_model, generate_object_center)
    chỉ được thực hiện trong subpackage này — feature_plan.md mục 0 ("Ranh
    giới tái sử dụng với V2U4Real/"). Các module dự kiến:
        sequence_manifest.py   WI-1.0 — chọn & audit sequence, ghi
                                sequence_manifest.csv.
        detector_export.py     WI-1.1 — chạy PointPillar thật, cache kết quả.
        data_loader.py          WI-1.2 — đọc cache detection thành DataFrame.
        gt_extractor.py          WI-1.3 — trích ground truth từ YAML.

Phụ thuộc module nội bộ:
    main_code.core (schema, constants).

Không được phụ thuộc ngược:
    Không subpackage nào khác được phép import trực tiếp opencood — chỉ
    được đi qua các hàm mà main_code.data xuất ra.
"""
