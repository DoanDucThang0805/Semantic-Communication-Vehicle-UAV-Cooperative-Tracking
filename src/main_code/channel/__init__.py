"""main_code.channel — Kịch bản kênh truyền: SNR, mất gói, trễ (Nhóm 5).

Thuộc: Nhóm 5 (work_breakdown.md): WI-5.1.
Định nghĩa/công thức gốc: feature_plan.md mục 3 (Dữ liệu đầu vào), bản thảo
mục 3.3 và 5.4.

Vai trò:
    Cung cấp kịch bản kênh mặc định (huấn luyện RF) và lưới quét kịch bản
    (đánh giá độ nhạy, WI-10.3). Module dự kiến: channel_scenario.py.

Phụ thuộc module nội bộ:
    main_code.core (constants: DEFAULT_SNR_DB, DEFAULT_PACKET_LOSS,
    DEFAULT_DELAY_MS, CHANNEL_DEADLINE_MS, các lưới sweep).

Không được phụ thuộc ngược:
    Không có ràng buộc đặc biệt — đây là subpackage thuần cấu hình, không
    chứa logic nghiệp vụ nhạy cảm (không GT, không tracker).
"""
