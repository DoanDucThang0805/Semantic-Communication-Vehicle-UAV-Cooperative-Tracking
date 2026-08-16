"""main_code — Cài đặt độc lập của RBA-Update (receiver-belief-aware updates).

Package này hiện thực 16 feature + 1 nhãn utility + pipeline huấn luyện
Random Forest cho phương pháp RBA-Update, bám theo `guide/rba_update_manuscript
(1).pdf` (bản thảo — nguồn thẩm quyền cao nhất). Kế hoạch chi tiết và lý do
của từng quyết định kỹ thuật nằm ở `feature_plan.md` (định nghĩa/công thức)
và `work_breakdown.md` (chia việc, cách triển khai, chuẩn code).

Đây là code viết mới, độc lập — không import từ `src/rba_v2u` (code tham
khảo). Có gọi trực tiếp `V2U4Real/opencood` cho phần detector/dataset chính
thức (LateFusionDataset, checkpoint PointPillar), vì bản thảo yêu cầu dùng
đúng thành phần này để tương thích checkpoint đã huấn luyện sẵn.

Cấu trúc thư mục con — mỗi thư mục ứng đúng 1 Nhóm trong work_breakdown.md,
có __init__.py riêng ghi rõ vai trò/phụ thuộc/ràng buộc chi tiết hơn:

    core/           Nhóm 0 — schema.py (tên cột, dataclass), constants.py
                    (mọi tham số đã khóa/chưa khóa). Mọi subpackage khác
                    đều phụ thuộc core, core không phụ thuộc ai.
    data/           Nhóm 1 — sequence_manifest.py, detector_export.py,
                    data_loader.py, gt_extractor.py. Ranh giới DUY NHẤT
                    được phép gọi vào V2U4Real/opencood.
    tracking/       Nhóm 2 — receiver_tracker.py (predict/associate/update
                    Kalman, dùng chung cho cả track thật lẫn counterfactual).
    features/       Nhóm 3 — feature_builder.py (16 feature phi). KHÔNG
                    được phụ thuộc labels/ (ràng buộc G0).
    labels/         Nhóm 4 — utility_label.py (nhãn utility ngoại tuyến).
                    Chỉ được gọi từ dataset/, không ai khác.
    channel/        Nhóm 5 — channel_scenario.py (kịch bản kênh).
    dataset/        Nhóm 6 — candidate_dataset.py (orchestration, canh giữ
                    ranh giới G0 giữa features/ và labels/).
    model/          Nhóm 7 — train_utility_model.py (fit RF, chọn tau,
                    đóng băng artifact).
    policy/         Nhóm 8 — policy_replay.py (7 baseline, delivery, update
                    tracker thật). KHÔNG được phụ thuộc labels/.
    evaluation/     Nhóm 9 — diagnostics.py, tracking_evaluator.py (AMOTA
                    kiểu AB3DMOT, tự viết), communication_metrics.py. Đánh
                    giá trên split "val_eval" — luôn gắn nhãn rõ không phải
                    "official test".
    reporting/      Nhóm 10-11 — bootstrap.py, gates.py, report.py.

Quy ước import: các module trong package này gọi lẫn nhau bằng import tuyệt
đối `from main_code.<thư_mục>.<module> import ...` (ví dụ
`from main_code.core.schema import PolicyFeatures`), giống quy ước
`rba_v2u` sẵn có trong dự án — không dùng import tương đối.
"""
