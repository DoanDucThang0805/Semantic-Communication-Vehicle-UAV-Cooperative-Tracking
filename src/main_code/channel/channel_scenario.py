"""channel_scenario.py — Kịch bản kênh truyền: SNR, xác suất mất gói, độ trễ.

Thuộc: Nhóm 5, WI-5.1 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.3 (eq. 4) và mục 5.4.

Vai trò:
    Gói ba tham số kênh của một lần chạy thành **một đối tượng bất biến**,
    để không nơi nào trong hệ thống phải tự nhớ "lần chạy này SNR bao nhiêu".
    Đây vừa là nguồn của 4 feature nhóm D (WI-3.13..3.16), vừa là tham số
    của phép mô phỏng giao gói (eq. 4, WI-8.2).

    Bản thảo mục 5.4 khoá cấu hình mặc định:
        *"The default replay uses 20-ms delay, zero packet loss, and 10-dB
        SNR metadata."*

    và lưới quét đã đăng ký trước:
        *"The preregistered sweep uses delay {0, 100, 300, 500, 1000} ms and
        packet-loss probability {0, 0.1, 0.3}."*

    ⚠️ **SNR không nằm trong lưới quét.** Bản thảo chỉ cho một giá trị duy
    nhất (10 dB) và nói rõ ở mục 8: *"SNR is metadata for the utility
    regressor rather than a physical-layer error generator"* — nó không sinh
    lỗi bit, không ảnh hưởng tới việc gói tin có tới hay không (eq. 4 chỉ
    dùng `p_loss` và `d_max`). Hệ quả trực tiếp: **feature 13 là hằng số
    trong toàn bộ dữ liệu huấn luyện lẫn toàn bộ sweep.** Đây là tính chất
    của bản thảo, không phải lỗi cài đặt — Random Forest sẽ đơn giản không
    bao giờ chia trên cột đó.

    Quan hệ giữa `p_loss` và việc gói tin có tới hay không (eq. 4):

        D_{t,j} = A_{t,j} · I[U_{q,t,j} > p_loss] · I[d_{t,j} <= d_max]

    tức `p_loss` là **tham số** của phép thử, còn kết quả giao gói còn phụ
    thuộc biến ngẫu nhiên đều `U`. Vì vậy feature 14 mang `p_loss` — thứ mà
    bên gửi biết trước khi quyết định — chứ không phải kết quả giao gói.

Phụ thuộc module nội bộ:
    main_code.core.constants.

Không được phụ thuộc ngược:
    Không import gì thuộc tracking/features/labels — đây là subpackage
    thuần cấu hình.

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — dataclass bất biến và các hàm thuần.
"""

from __future__ import annotations

from dataclasses import dataclass

from main_code.core.constants import (
    CHANNEL_DEADLINE_MS,
    CHANNEL_DELAY_SWEEP_MS,
    CHANNEL_LOSS_SWEEP,
    DEFAULT_DELAY_MS,
    DEFAULT_PACKET_LOSS,
    DEFAULT_SNR_DB,
)


@dataclass(frozen=True)
class ChannelScenario:
    """Ba tham số kênh của một lần chạy, cùng thời hạn giao gói.

    Ràng buộc:
        Bất biến. Một lần chạy (một policy trên một sequence) dùng **đúng
        một** thể hiện từ đầu tới cuối — kịch bản kênh không đổi giữa chừng.
    """

    snr_db: float = DEFAULT_SNR_DB
    """SNR (dB). Bản thảo mục 8: chỉ là **metadata** cho bộ hồi quy utility,
    KHÔNG sinh lỗi bit và KHÔNG tham gia eq. 4."""

    p_loss: float = DEFAULT_PACKET_LOSS
    """Xác suất mất gói, thuộc [0, 1]. Tham số của eq. 4."""

    delay_ms: float = DEFAULT_DELAY_MS
    """Độ trễ một chiều (ms). Gói tin trượt thời hạn khi `delay_ms > d_max`."""

    deadline_ms: float = CHANNEL_DEADLINE_MS
    """Thời hạn `d_max` (ms). Bản thảo eq. 4 khoá ở 120 ms."""

    def __post_init__(self) -> None:
        """Kiểm tra miền giá trị ngay lúc dựng, không để lỗi lan xuống dưới."""
        if not 0.0 <= self.p_loss <= 1.0:
            raise ValueError(f"p_loss phải thuộc [0, 1], nhận {self.p_loss}.")
        if self.delay_ms < 0.0:
            raise ValueError(f"delay_ms không được âm, nhận {self.delay_ms}.")
        if self.deadline_ms <= 0.0:
            raise ValueError(f"deadline_ms phải dương, nhận {self.deadline_ms}.")

    @property
    def delay_ratio(self) -> float:
        """Độ trễ đã chuẩn hoá theo thời hạn — nguồn của feature 15.

        ⚠️ **LỰA CHỌN KỸ THUẬT.** Bảng 2 bản thảo ghi "normalized delay"
        nhưng không cho công thức. Chọn `delay_ms / d_max` vì `d_max` là
        thang chuẩn hoá **duy nhất có sẵn trong bản thảo** cho đại lượng
        thời gian này (eq. 4), và vì mốc 1,0 khi đó mang đúng ý nghĩa vật
        lý: **vượt 1,0 là gói tin chắc chắn trượt thời hạn**.

        Trên lưới quét, giá trị nhận được là 0 · 0,833 · 2,5 · 4,167 · 8,333
        — tức 3 trong 5 mức sweep nằm bên kia mốc trượt hạn. Mặc định (20 ms)
        cho 0,1667.
        """
        return self.delay_ms / self.deadline_ms

    @property
    def qua_han(self) -> bool:
        """True nếu kịch bản này khiến MỌI gói tin đều trượt thời hạn (eq. 4).

        Hữu ích để kiểm tra tỉnh táo khi đọc kết quả sweep: ở các mức trễ
        300/500/1000 ms thì không policy nào giao được gói nào, nên mọi
        policy phải cho cùng kết quả bám. Nếu không, có lỗi ở nơi khác.
        """
        return self.delay_ms > self.deadline_ms


def kich_ban_mac_dinh() -> ChannelScenario:
    """Kịch bản mặc định của bản thảo mục 5.4 — dùng khi build bảng huấn luyện RF.

    Trả về:
        `ChannelScenario(snr_db=10.0, p_loss=0.0, delay_ms=20.0)`.
    """
    return ChannelScenario()


def luoi_quet_kich_ban() -> list[ChannelScenario]:
    """Toàn bộ lưới quét đã đăng ký trước (bản thảo mục 5.4).

    ⚠️ **KHÔNG dùng cho bảng huấn luyện RF.** Bản thảo mục 5.4 nói rõ sweep
    *"is disabled during pilot development and enabled only after the base
    configuration is locked"* — nó thuộc bước đánh giá độ nhạy (WI-10.3),
    chạy trên mô hình đã đóng băng. Trộn sweep vào dữ liệu huấn luyện sẽ
    làm hỏng đúng phép đo mà sweep sinh ra để thực hiện.

    Trả về:
        15 kịch bản = 5 mức trễ x 3 mức mất gói, SNR giữ nguyên 10 dB ở mọi
        điểm (bản thảo không quét SNR). Thứ tự: trễ tăng dần, trong mỗi mức
        trễ thì mất gói tăng dần — cố định để kết quả tái lập được.
    """
    return [
        ChannelScenario(p_loss=p_loss, delay_ms=delay_ms)
        for delay_ms in CHANNEL_DELAY_SWEEP_MS
        for p_loss in CHANNEL_LOSS_SWEEP
    ]
