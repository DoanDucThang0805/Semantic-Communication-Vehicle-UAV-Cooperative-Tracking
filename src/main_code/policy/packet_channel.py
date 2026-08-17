"""packet_channel.py — Mô phỏng giao gói theo eq. 4, dùng chung biến ngẫu nhiên.

Thuộc: Nhóm 8, WI-8.2 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.3, eq. 4:

    D_{t,j} = A_{t,j} · I[U_{q,t,j} > p_loss] · I[d_{t,j} <= d_max]

Vai trò:
    Quyết định một gói tin **đã được chọn để gửi** có thật sự tới nơi kịp
    hạn hay không.

⚠️ **Điểm cốt lõi của cả module: `U_{q,t,j}` phải GIỐNG HỆT giữa mọi chính
sách.** Bản thảo mục 3.3 nói dứt khoát: *"The same U_{q,t,j} is reused
across policies, ensuring paired channel realizations."*

    Lý do là thống kê, không phải tiện lợi. Bản thảo mục 5.5 tính khoảng tin
    cậy bằng **paired bootstrap**, tức so sánh từng cặp chính sách trên cùng
    một hiện thực kênh. Nếu mỗi chính sách gieo lại số ngẫu nhiên riêng thì
    chênh lệch quan sát được sẽ trộn lẫn hai nguồn: khác biệt thật giữa các
    chính sách, và nhiễu do hai lần gieo khác nhau. Với 34 sequence, nhiễu
    đó hoàn toàn có thể lớn hơn hiệu ứng cần đo.

    Vì vậy `U` sinh **tất định từ khoá `(sequence, frame, candidate)`** chứ
    không lấy từ một bộ sinh có trạng thái. Cách này còn mạnh hơn "gieo cùng
    hạt giống": nó không phụ thuộc **thứ tự** duyệt, nên vẫn đúng kể cả khi
    một chính sách bỏ qua candidate mà chính sách khác xét tới.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.channel.channel_scenario.

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — hàm thuần, không giữ trạng thái nào.
"""

from __future__ import annotations

import hashlib

from main_code.channel.channel_scenario import ChannelScenario
from main_code.core.constants import EXPERIMENT_SEED

_DO_PHAN_GIAI = 2**53
"""Số trạng thái rời rạc của biến ngẫu nhiên. Chọn 2^53 vì đó là số nguyên
lớn nhất mà float64 còn biểu diễn chính xác từng giá trị — thương số vì thế
không bị lượng tử hoá thêm lần nữa."""


def bien_ngau_nhien_dong_bo(
    sequence_id: str,
    frame_id: int,
    candidate_id: str,
    khoa: str = "channel",
    seed: int = EXPERIMENT_SEED,
) -> float:
    """Sinh `U_{q,t,j}` tất định trong `[0, 1)` từ khoá định danh candidate.

    Tất định theo **nội dung khoá**, không theo thứ tự gọi. Gọi lại với cùng
    tham số luôn cho cùng giá trị, ở bất kỳ tiến trình nào, bất kỳ lúc nào.

    Tham số:
        sequence_id: Tên sequence.
        frame_id: Số thứ tự frame.
        candidate_id: Định danh candidate trong frame.
        khoa: Không gian tên, để hai mục đích khác nhau có hai dãy số **độc
            lập**. `"channel"` cho mất gói (eq. 4), `"policy"` cho
            `random_30`. Dùng chung một khoá sẽ tạo tương quan giả: candidate
            được `random_30` chọn (U nhỏ) lại đúng là candidate dễ mất gói
            (U nhỏ) — một liên hệ không hề có trong mô hình bản thảo.
        seed: Hạt giống thí nghiệm. Mặc định 20260728 (bản thảo mục 5.1).

    Trả về:
        Số thực thuộc `[0, 1)`.
    """
    noi_dung = f"{seed}|{khoa}|{sequence_id}|{frame_id}|{candidate_id}"
    bam = hashlib.sha256(noi_dung.encode("utf-8")).digest()
    # Lấy 53 bit đầu -> chia cho 2^53 để ra một số trong [0, 1).
    nguyen = int.from_bytes(bam[:8], "big") >> 11
    return nguyen / _DO_PHAN_GIAI


def goi_tin_toi_noi(
    quyet_dinh_gui: bool,
    scenario: ChannelScenario,
    u: float,
) -> bool:
    """Áp đúng eq. 4 để biết gói tin có tới nơi kịp hạn không.

    Tham số:
        quyet_dinh_gui: `A_{t,j}` — chính sách có chọn gửi không.
        scenario: Kịch bản kênh (WI-5.1), cho `p_loss` và `delay_ms`/`d_max`.
        u: `U_{q,t,j}` từ `bien_ngau_nhien_dong_bo`.

    Trả về:
        `D_{t,j}` — True nếu bên nhận thật sự nhận được và còn kịp hạn.

    Ràng buộc:
        Ba điều kiện nhân nhau đúng theo eq. 4. Chú ý dấu: gói **sống sót**
        khi `U > p_loss` (không phải `>=`), và **kịp hạn** khi
        `delay <= d_max` (không phải `<`). Với `p_loss = 0` thì mọi `U > 0`
        đều qua — đúng nghĩa "không mất gói".
    """
    if not quyet_dinh_gui:
        return False
    khong_mat_goi = u > scenario.p_loss
    kip_han = scenario.delay_ms <= scenario.deadline_ms
    return khong_mat_goi and kip_han
