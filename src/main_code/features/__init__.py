"""main_code.features — Tính 16 feature receiver-conditioned phi_{t,j} (Nhóm 3).

Thuộc: Nhóm 3 (work_breakdown.md): WI-3.1 .. WI-3.17.
Định nghĩa/công thức gốc: feature_plan.md mục 5.

Vai trò:
    Tính từng feature trong 16 feature (4 nhóm A/B/C/D) và gộp thành
    PolicyFeatures (main_code.core.schema). Module dự kiến:
    feature_builder.py, hàm chính build_features(track_or_none, candidate,
    channel) -> PolicyFeatures.

Phụ thuộc module nội bộ:
    main_code.core, main_code.tracking (đọc trạng thái track, không sửa),
    main_code.channel (đọc kịch bản kênh).

Không được phụ thuộc ngược:
    features KHÔNG được import main_code.labels — feature online tuyệt đối
    không được biết gì về ground truth/nhãn (ràng buộc G0, feature_plan.md
    mục 0).
"""
