"""lifecycle.py — Vòng đời track: sinh, đánh dấu đã cập nhật, xoá quá hạn.

Thuộc: Nhóm 2, WI-2.5 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.2 — "Unmatched observations spawn tracks. ...
Tracks are removed after eight missed frames."

Vai trò:
    Quản lý ba mốc trong đời một track: **sinh ra**, **được cập nhật**, và
    **bị xoá**. Ba bộ đếm thời gian trong `Track` (`age`,
    `frames_since_external_update`, `missed_frames`) đều được tăng ở bước dự
    đoán (WI-2.1); module này lo phần **đặt lại** và **kết thúc**.

    **Phân biệt hai kiểu cập nhật — đây là điểm mấu chốt của cả bài:**

    | Nguồn cập nhật | `missed_frames` | `frames_since_external_update` |
    |---|---|---|
    | Quan sát của **xe** | về 0 | **GIỮ NGUYÊN** |
    | Tin từ **UAV** | về 0 | về 0 |

    Cột phải là lý do feature 5 tồn tại: nó đo độ "cũ" của **thông tin hợp
    tác**, chứ không phải độ cũ của thông tin nói chung. Một track được xe
    nhìn thấy liên tục nhưng chưa bao giờ nhận tin UAV vẫn phải có giá trị
    lớn ở cột này — đó chính là tình huống mà một tin nhắn từ UAV có thể
    mang lại thông tin mới. Cài nhầm thành "cập nhật nào cũng đặt lại cả
    hai" sẽ **xoá sạch tín hiệu** mà RBA-Update cần học.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.tracking.receiver_tracker.

Không được phụ thuộc ngược:
    Không biết gì về ground truth hay chính sách truyền tin (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Các hàm là hàm thuần, trả về `Track`/danh sách mới. Riêng
    `BoCapPhatIdTrack` có trạng thái (bộ đếm) — đó là bản chất của việc cấp
    phát định danh duy nhất.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from main_code.core.constants import TRACK_MAX_MISSED_FRAMES
from main_code.tracking.receiver_tracker import Track


def danh_dau_da_cap_nhat(track: Track, tu_external: bool = False) -> Track:
    """Đặt lại bộ đếm sau khi track nhận được một quan sát.

    Tham số:
        track: Track vừa được cập nhật.
        tu_external: True nếu nguồn cập nhật là **tin từ UAV**; False nếu là
            quan sát của chính xe. Đây là tham số quan trọng nhất của module
            — xem bảng trong docstring module.

    Trả về:
        `Track` MỚI với `missed_frames = 0`, và `frames_since_external_update
        = 0` **chỉ khi** `tu_external=True`.

    Tác dụng phụ:
        Không có — track truyền vào không bị sửa.
    """
    if tu_external:
        return replace(track, missed_frames=0, frames_since_external_update=0)
    return replace(track, missed_frames=0)


def track_qua_han(
    track: Track, max_missed_frames: int = TRACK_MAX_MISSED_FRAMES
) -> bool:
    """Kiểm tra một track đã quá hạn để bị xoá chưa.

    Bản thảo mục 3.2 viết "Tracks are removed **after** eight missed frames".
    Câu này mơ hồ ở đúng một frame: xoá khi `missed == 8` hay khi
    `missed == 9`? Ở đây theo cách đọc "sống sót qua 8 lần trượt, bị xoá ở
    lần thứ 9", tức **giữ khi `missed_frames <= 8`** — trùng với bản tham
    chiếu `src/rba_v2u` (`t.missed <= self.max_missed_frames`), nên hai bản
    cho cùng số lượng track ở mọi frame.

    Tham số:
        track: Track cần kiểm tra.
        max_missed_frames: Số frame trượt tối đa còn được giữ. Mặc định 8
            (bản thảo mục 3.2 khoá con số này).

    Trả về:
        True nếu track phải bị xoá.
    """
    return track.missed_frames > max_missed_frames


def loai_track_qua_han(
    tracks: list[Track], max_missed_frames: int = TRACK_MAX_MISSED_FRAMES
) -> tuple[list[Track], list[Track]]:
    """Tách danh sách track thành phần giữ lại và phần bị xoá.

    Trả về cả hai phần (thay vì chỉ phần giữ lại) để bên gọi ghi được thống
    kê chẩn đoán — số track chết mỗi frame là chỉ báo sớm cho việc bám hỏng.

    Tham số:
        tracks: Danh sách track hiện có.
        max_missed_frames: Số frame trượt tối đa còn được giữ.

    Trả về:
        Cặp `(giữ_lại, bị_xoá)`, giữ nguyên thứ tự tương đối của đầu vào.

    Tác dụng phụ:
        Không có — danh sách và các track đầu vào không bị sửa.
    """
    giu_lai = [t for t in tracks if not track_qua_han(t, max_missed_frames)]
    bi_xoa = [t for t in tracks if track_qua_han(t, max_missed_frames)]
    return giu_lai, bi_xoa


@dataclass
class BoCapPhatIdTrack:
    """Cấp phát định danh track, đảm bảo không bao giờ trùng trong một sequence.

    Ràng buộc:
        Mỗi sequence phải dùng **một thể hiện riêng** (hoặc gọi `reset()`).
        Dùng chung giữa các sequence thì ID vẫn duy nhất nhưng sẽ không bắt
        đầu từ 0, gây khó khi đối chiếu kết quả giữa các sequence.

        ID này là **định danh nội bộ của bộ bám**, không liên quan gì tới
        `object_id` của ground truth — bộ bám online không được biết ground
        truth (ràng buộc G0).
    """

    id_tiep_theo: int = 0

    def cap_phat(self) -> int:
        """Cấp một ID mới và tăng bộ đếm.

        Trả về:
            Số nguyên chưa từng được cấp trong thể hiện này.
        """
        gia_tri = self.id_tiep_theo
        self.id_tiep_theo += 1
        return gia_tri

    def reset(self) -> None:
        """Đưa bộ đếm về 0 — gọi khi bắt đầu một sequence mới."""
        self.id_tiep_theo = 0
