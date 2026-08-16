"""main_code.policy — Replay 7 chính sách + kênh truyền, cập nhật tracker thật (Nhóm 8).

Thuộc: Nhóm 8 (work_breakdown.md): WI-8.1 .. WI-8.3.
Định nghĩa/công thức gốc: bản thảo mục 5.3 (baseline), eq. 4 (delivery), eq. 9
(quyết định learned).

Vai trò:
    Hiện thực 7 baseline (no_coop, all, periodic_3, random_30, uncertainty,
    innovation, learned), replay điều kiện kênh dùng chung 1 biến ngẫu nhiên
    U_{q,t,j} giữa mọi policy (paired comparison), áp Kalman update THẬT lên
    receiver tracker khi gói tin được delivered. Module dự kiến:
    policy_replay.py.

Phụ thuộc module nội bộ:
    main_code.core, main_code.tracking (kalman_update thật, KHÁC bản sao
    counterfactual của main_code.labels), main_code.features, main_code.channel,
    main_code.model (chỉ đọc artifact f_theta/tau đã đóng băng).

Không được phụ thuộc ngược:
    policy KHÔNG được import main_code.labels — suy luận online tuyệt đối
    không dùng ground truth.
"""
