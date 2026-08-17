"""policies.py — Bảy chính sách quyết định gửi tin (baseline + learned).

Thuộc: Nhóm 8, WI-8.1 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 5.3 (danh sách baseline) và eq. 9 (quyết định
của RBA-Update).

Vai trò:
    Mỗi chính sách trả lời đúng một câu hỏi cho **một** UAV candidate:
    *"có gửi gói tin này không?"*. Bảy chính sách dùng chung một chữ ký để
    vòng replay (WI-8.3) chạy chúng qua cùng một đường mã — nếu mỗi cái có
    đường riêng thì chênh lệch kết quả có thể đến từ đường mã chứ không phải
    từ chính sách.

Bảy chính sách (bản thảo mục 5.3, nguyên văn):

    1. *"Receiver-only: no UAV message"* -> luôn False.
    2. *"All-object: every UAV candidate is sent"* -> luôn True.
    3. *"Periodic-3: all candidates are sent every third frame"*.
    4. *"Random-30: candidates are selected with probability 0.3 using
       deterministic paired random numbers"*.
    5. *"Uncertainty: send when receiver position standard deviation is at
       least 2 m"*.
    6. *"Innovation: send when center innovation is ..."* (mục 5.3 bị cắt
       trang; ngưỡng 2 m lấy theo kế hoạch WI-8.1 — xem ghi chú bên dưới).
    7. `learned`: eq. 9, `A_RBA = 1[f_theta(phi) >= tau]`.

⚠️ **Hai ngưỡng 2 m KHÔNG cùng thẩm quyền:**

    - `uncertainty` dùng 2 m — bản thảo mục 5.3 **khoá tường minh**
      (*"at least 2 m"*).
    - `innovation` dùng 2 m — bản thảo bị **cắt trang** đúng chỗ nêu con số.
      Đây là **LỰA CHỌN KỸ THUẬT** theo kế hoạch WI-8.1, không được trích
      dẫn thành "theo bản thảo". Trùng số với ngưỡng trên là tình cờ, không
      phải vì cùng nguồn.

⚠️ **`random_30` KHÔNG dùng RNG toàn cục.** Bản thảo yêu cầu *"deterministic
paired random numbers"* — cùng một chuỗi số ngẫu nhiên phải được dùng lại y
hệt giữa mọi chính sách, để chênh lệch giữa chúng không lẫn nhiễu lấy mẫu.
Vì vậy biến ngẫu nhiên sinh từ khoá `(sequence, frame, candidate)` qua
`packet_channel.bien_ngau_nhien_dong_bo`, đúng cơ chế mà eq. 4 dùng cho mất
gói.

Phụ thuộc module nội bộ:
    main_code.core.schema, main_code.model.utility_model,
    main_code.policy.packet_channel.

Không được phụ thuộc ngược:
    KHÔNG import main_code.labels — suy luận online không dùng ground truth.

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — mọi hàm quyết định đều thuần.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from main_code.core.schema import PolicyFeatures
from main_code.model.utility_model import UtilityModel
from main_code.policy.packet_channel import bien_ngau_nhien_dong_bo

POLICY_NAMES: tuple[str, ...] = (
    "no_coop",
    "all",
    "periodic_3",
    "random_30",
    "uncertainty",
    "innovation",
    "learned",
)
"""Bảy chính sách, thứ tự cố định để bảng kết quả tái lập được."""

UNCERTAINTY_THRESHOLD_M: float = 2.0
"""Ngưỡng `position_std` của chính sách `uncertainty`. **Bản thảo mục 5.3
khoá tường minh**: *"send when receiver position standard deviation is at
least 2 m"*."""

INNOVATION_THRESHOLD_M: float = 2.0
"""Ngưỡng `innovation_norm` của chính sách `innovation`. ⚠️ **LỰA CHỌN KỸ
THUẬT** — bản thảo mục 5.3 bị cắt trang đúng chỗ nêu con số, nên lấy theo kế
hoạch WI-8.1. Không được trích dẫn thành "theo bản thảo"."""

PERIODIC_INTERVAL: int = 3
"""Chu kỳ của `periodic_3` (bản thảo mục 5.3: *"every third frame"*)."""

RANDOM_SEND_PROBABILITY: float = 0.3
"""Xác suất gửi của `random_30` (bản thảo mục 5.3)."""


@dataclass(frozen=True)
class BoiCanhQuyetDinh:
    """Mọi thứ một chính sách được phép biết khi quyết định.

    Ràng buộc:
        Bất biến, và **không có trường nào mang ground truth** — đây là lớp
        phòng vệ G0 ở tầng chính sách: không tồn tại đường để nhãn lọt vào
        quyết định gửi.
    """

    sequence_id: str
    frame_id: int
    candidate_id: str
    features: PolicyFeatures


QuyetDinhFn = Callable[[BoiCanhQuyetDinh], bool]


def _no_coop(_: BoiCanhQuyetDinh) -> bool:
    """Baseline 1 — không bao giờ gửi. Đây là mốc dưới của mọi so sánh."""
    return False


def _all(_: BoiCanhQuyetDinh) -> bool:
    """Baseline 2 — gửi mọi candidate. Mốc trên về chất lượng, mốc trên về bit."""
    return True


def _periodic_3(boi_canh: BoiCanhQuyetDinh) -> bool:
    """Baseline 3 — gửi toàn bộ candidate ở mỗi frame thứ ba.

    Lưu ý là điều kiện đặt trên **frame**, không phải trên candidate: ở frame
    được chọn thì gửi *tất cả*, ở frame khác thì không gửi gì. Đó là cách đọc
    đúng của *"all candidates are sent every third frame"*.
    """
    return boi_canh.frame_id % PERIODIC_INTERVAL == 0


def _random_30(boi_canh: BoiCanhQuyetDinh) -> bool:
    """Baseline 4 — gửi với xác suất 0,3, dùng số ngẫu nhiên ĐỒNG BỘ.

    Dùng cùng cơ chế sinh số với eq. 4 nhưng **khoá khác** (`"policy"`), để
    quyết định gửi và sự kiện mất gói là hai biến ngẫu nhiên độc lập. Nếu
    dùng chung khoá thì một candidate được `random_30` chọn sẽ có `U` cao,
    tức lại càng ít khả năng bị mất gói — một tương quan giả không hề có
    trong mô hình của bản thảo.
    """
    u = bien_ngau_nhien_dong_bo(
        boi_canh.sequence_id, boi_canh.frame_id, boi_canh.candidate_id, khoa="policy"
    )
    return u < RANDOM_SEND_PROBABILITY


def _uncertainty(boi_canh: BoiCanhQuyetDinh) -> bool:
    """Baseline 5 — gửi khi bên nhận đang mơ hồ về vị trí (>= 2 m).

    Đây là baseline **chỉ dùng niềm tin bên nhận**, không nhìn nội dung tin.
    """
    return boi_canh.features.position_std >= UNCERTAINTY_THRESHOLD_M


def _innovation(boi_canh: BoiCanhQuyetDinh) -> bool:
    """Baseline 6 — gửi khi bên gửi và bên nhận bất đồng >= 2 m.

    ⚠️ Baseline này đặc biệt quan trọng trong bối cảnh kết quả Nhóm 7: đã đo
    được rằng `innovation_norm` một mình xếp hạng utility **tốt hơn** cả mô
    hình 16 đặc trưng ở nhóm có track receiver. Vì vậy đây là đối thủ thật
    sự của `learned`, không phải một baseline yếu cho đủ bảng.
    """
    return boi_canh.features.innovation_norm >= INNOVATION_THRESHOLD_M


def _learned(model: UtilityModel) -> QuyetDinhFn:
    """Baseline 7 — RBA-Update, eq. 9: `A_RBA = 1[f_theta(phi) >= tau]`.

    Tham số:
        model: Artefact đã ĐÓNG BĂNG ở WI-7.4. Không được fit lại ở đây.

    Trả về:
        Hàm quyết định đóng gói sẵn mô hình.
    """

    def quyet_dinh(boi_canh: BoiCanhQuyetDinh) -> bool:
        X = boi_canh.features.to_array().reshape(1, -1)
        return bool(model.du_doan(X)[0] >= model.tau)

    return quyet_dinh


def get_policy(ten: str, model: UtilityModel | None = None) -> QuyetDinhFn:
    """Trả về hàm quyết định của một chính sách.

    Tham số:
        ten: Một trong `POLICY_NAMES`.
        model: Bắt buộc khi `ten == "learned"`; bỏ qua với các chính sách
            khác. Yêu cầu tường minh thay vì tự nạp từ đĩa, để không xảy ra
            chuyện replay âm thầm dùng một artefact cũ còn sót lại.

    Trả về:
        Hàm `(BoiCanhQuyetDinh) -> bool`.

    Ngoại lệ:
        ValueError: nếu tên chính sách không hợp lệ, hoặc `learned` mà thiếu
            mô hình.
    """
    if ten == "learned":
        if model is None:
            raise ValueError(
                "Chính sách 'learned' cần `model` (artefact WI-7.4). "
                "Nạp bằng `main_code.model.utility_model.load_model()`."
            )
        return _learned(model)

    bang: dict[str, QuyetDinhFn] = {
        "no_coop": _no_coop,
        "all": _all,
        "periodic_3": _periodic_3,
        "random_30": _random_30,
        "uncertainty": _uncertainty,
        "innovation": _innovation,
    }
    if ten not in bang:
        raise ValueError(
            f"Chính sách '{ten}' không hợp lệ. Hợp lệ: {sorted(POLICY_NAMES)}."
        )
    return bang[ten]
