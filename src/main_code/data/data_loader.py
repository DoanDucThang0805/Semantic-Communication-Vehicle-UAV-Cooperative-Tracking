"""data_loader.py — Đọc cache detector thành bảng quan sát theo từng frame.

Thuộc: Nhóm 1, WI-1.2 (work_breakdown.md).

Vai trò:
    Lớp truy cập duy nhất tới cache do WI-1.1 sinh ra. Cung cấp API để duyệt
    **tuần tự theo thời gian** từng frame của một sequence, mỗi frame tách sẵn
    thành hai phần: quan sát của xe (agent 1, dùng cập nhật bộ bám) và
    candidate của UAV (agent 2, đối tượng mà RBA-Update phải quyết định gửi
    hay không). Không module nào khác được tự đọc file Parquet trong cache.

    **Điểm quan trọng nhất — frame rỗng vẫn phải được trả về.** Cache chỉ
    chứa các dòng hộp, nên frame mà detector không phát hiện được gì sẽ
    không có dòng nào. Đã đo trên dữ liệu thật: **18,5% frame không có hộp
    nào của UAV**. Nếu duyệt theo dữ liệu trong cache thì những frame đó bị
    bỏ qua, và đồng hồ của bộ bám sẽ chạy sai (`track_age` và
    `time_since_external_update` không tăng đủ, tracker không được dự đoán
    tiến lên). Vì vậy module này duyệt theo **danh sách frame đầy đủ** lấy
    từ `sequence_manifest.liet_ke_frame_dung_duoc` — đúng danh sách mà
    WI-1.1 đã dùng khi export, nên `frame_id` khớp tuyệt đối.

Phụ thuộc module nội bộ:
    main_code.core.paths, main_code.data.sequence_manifest.

Không được phụ thuộc ngược:
    Module này KHÔNG import opencood và KHÔNG chạy detector — chỉ đọc kết
    quả đã cache. Nhờ vậy toàn bộ Nhóm 2-8 chạy được mà không cần GPU hay
    môi trường detector.

Ràng buộc dữ liệu:
    Cache **không chứa ground truth** (WI-1.1 chỉ đọc `lidar_pose`, không
    đọc `vehicles`), nên mọi thứ module này trả về đều an toàn để đưa vào
    đặc trưng online — không có đường rò rỉ ground truth (ràng buộc G0).

Tác dụng phụ:
    Chỉ đọc đĩa. Có nhớ đệm bảng đã đọc trong bộ nhớ để không đọc lại file
    nhiều lần khi duyệt qua nhiều chính sách.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from main_code.core.paths import (
    RECEIVER_AGENT_ID,
    SENDER_AGENT_ID,
    WORK_DIR,
    split_dir_for_role,
)
from main_code.data.sequence_manifest import (
    liet_ke_frame_dung_duoc,
    load_sequence_manifest,
)

logger = logging.getLogger(__name__)

CACHE_DIRNAME = "detector_cache"


@dataclass(frozen=True)
class FrameObservations:
    """Toàn bộ quan sát của một frame, đã tách theo vai trò hai agent.

    Ràng buộc:
        `vehicle` và `uav` có thể RỖNG — đó là tình huống hợp lệ, không phải
        lỗi. Bên gọi phải xử lý được trường hợp rỗng (bộ bám vẫn phải dự
        đoán tiến lên và tăng tuổi track dù frame không có quan sát nào).
    """

    sequence_id: str
    role: str
    frame_id: int
    """Số thứ tự frame trong sequence, bắt đầu từ 0, tăng theo thời gian."""

    timestamp: str
    """Mốc thời gian gốc — dùng để ghép với ground truth ở WI-1.3/Nhóm 4."""

    vehicle: pd.DataFrame
    """Hộp do xe (agent 1) tự phát hiện. Dùng cập nhật bộ bám phía nhận."""

    uav: pd.DataFrame
    """Hộp do UAV (agent 2) phát hiện — chính là các **candidate** mà
    RBA-Update phải quyết định gửi hay không gửi."""

    @property
    def n_candidates(self) -> int:
        """Số UAV candidate của frame này (có thể bằng 0)."""
        return len(self.uav)


class DetectionCache:
    """Truy cập cache detector do WI-1.1 sinh ra."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        """Mở cache và đọc manifest.

        Tham số:
            cache_dir: Thư mục cache. Mặc định `work/detector_cache`.

        Ngoại lệ:
            FileNotFoundError: nếu chưa có thư mục cache (phải chạy WI-1.1
                trước) hoặc chưa có `sequence_manifest.csv` (WI-1.0).
        """
        self.cache_dir = (
            cache_dir if cache_dir is not None else WORK_DIR / CACHE_DIRNAME
        )
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(
                f"Chưa có cache detector tại {self.cache_dir}. "
                "Chạy `python -m main_code.data.detector_export` (WI-1.1) trước."
            )
        self.manifest = load_sequence_manifest()
        self._bo_nho_dem: dict[str, pd.DataFrame] = {}

    def danh_sach_sequence(self, role: str | None = None) -> list[tuple[str, str]]:
        """Liệt kê sequence có trong cache, kèm vai trò split.

        Tham số:
            role: Lọc theo vai trò ("utility_train", "utility_calibration",
                "val_eval"). None = lấy tất cả.

        Trả về:
            Danh sách cặp `(sequence_id, role)`, sắp xếp theo tên sequence
            để thứ tự duyệt tái lập được giữa các lần chạy.
        """
        hop_le = self.manifest[self.manifest["hop_le"] & self.manifest["role"].notna()]
        if role is not None:
            hop_le = hop_le[hop_le["role"] == role]
        return sorted(
            (str(d["sequence_id"]), str(d["role"])) for _, d in hop_le.iterrows()
        )

    def load_sequence(self, sequence_id: str) -> pd.DataFrame:
        """Đọc toàn bộ hộp của một sequence từ cache.

        Tham số:
            sequence_id: Tên sequence.

        Trả về:
            Bảng đã sắp xếp theo `(frame_id, agent_id)`. Kết quả được nhớ
            đệm nên gọi lại nhiều lần không tốn thêm lượt đọc đĩa.

        Ngoại lệ:
            FileNotFoundError: nếu sequence chưa có trong cache — nghĩa là
                WI-1.1 chưa chạy xong cho sequence đó.
        """
        if sequence_id in self._bo_nho_dem:
            return self._bo_nho_dem[sequence_id]

        duong_dan = self.cache_dir / f"{sequence_id}.parquet"
        if not duong_dan.is_file():
            raise FileNotFoundError(
                f"Sequence '{sequence_id}' chưa có trong cache ({duong_dan}). "
                "Chạy lại WI-1.1 để export nốt."
            )
        bang = pd.read_parquet(duong_dan).sort_values(
            ["frame_id", "agent_id"], kind="stable"
        )
        self._bo_nho_dem[sequence_id] = bang
        return bang

    def danh_sach_frame(self, sequence_id: str, role: str) -> list[str]:
        """Trả về danh sách timestamp ĐẦY ĐỦ của sequence, theo thứ tự thời gian.

        Lấy từ đĩa (`liet_ke_frame_dung_duoc`) chứ KHÔNG lấy từ cache — vì
        cache thiếu những frame mà detector không phát hiện được gì. Đây
        cũng đúng là hàm mà WI-1.1 dùng khi export nên `frame_id` khớp
        tuyệt đối giữa hai bên.

        Tham số:
            sequence_id: Tên sequence.
            role: Vai trò split, để suy ra thư mục dataset vật lý.

        Trả về:
            Danh sách timestamp tăng dần; chỉ số trong danh sách chính là
            `frame_id`.
        """
        return liet_ke_frame_dung_duoc(split_dir_for_role(role) / sequence_id)

    def iter_frames(
        self, sequence_id: str, role: str | None = None
    ) -> Iterator[FrameObservations]:
        """Duyệt TỪNG frame của một sequence theo đúng thứ tự thời gian.

        Duyệt trên danh sách frame đầy đủ, nên frame không có hộp nào vẫn
        được trả về với bảng rỗng — điều kiện bắt buộc để bộ bám (Nhóm 2)
        chạy đúng nhịp thời gian.

        Tham số:
            sequence_id: Tên sequence.
            role: Vai trò split. None thì tự tra trong manifest.

        Trả về:
            Bộ lặp các `FrameObservations`, `frame_id` tăng dần từ 0.

        Ngoại lệ:
            KeyError: nếu `sequence_id` không có trong manifest.
            FileNotFoundError: nếu sequence chưa có trong cache.
        """
        if role is None:
            khop = self.manifest[self.manifest["sequence_id"] == sequence_id]
            if khop.empty:
                raise KeyError(f"Sequence '{sequence_id}' không có trong manifest.")
            role = str(khop.iloc[0]["role"])

        bang = self.load_sequence(sequence_id)
        theo_frame = dict(tuple(bang.groupby("frame_id")))
        rong = bang.iloc[0:0]

        for frame_id, timestamp in enumerate(self.danh_sach_frame(sequence_id, role)):
            cua_frame = theo_frame.get(frame_id, rong)
            yield FrameObservations(
                sequence_id=sequence_id,
                role=role,
                frame_id=frame_id,
                timestamp=timestamp,
                vehicle=cua_frame[cua_frame["agent_id"] == RECEIVER_AGENT_ID],
                uav=cua_frame[cua_frame["agent_id"] == SENDER_AGENT_ID],
            )

    def kiem_tra_toan_ven(self) -> pd.DataFrame:
        """Đối chiếu cache với manifest để phát hiện cache thiếu hoặc cũ.

        Kiểm tra ba điều cho mỗi sequence: có file cache không, số frame
        trên đĩa có khớp manifest không, và `frame_id` lớn nhất trong cache
        có vượt quá số frame thật không (dấu hiệu cache sinh từ một lần
        chạy khác).

        Trả về:
            Bảng một dòng mỗi sequence, cột `nguyen_ven` là kết luận và
            cột `ghi_chu` nêu lý do khi không đạt.
        """
        cac_dong = []
        for sequence_id, role in self.danh_sach_sequence():
            ghi_chu = ""
            n_frame = len(self.danh_sach_frame(sequence_id, role))
            try:
                bang = self.load_sequence(sequence_id)
            except FileNotFoundError:
                cac_dong.append(
                    {
                        "sequence_id": sequence_id,
                        "role": role,
                        "n_frame": n_frame,
                        "n_hop": 0,
                        "nguyen_ven": False,
                        "ghi_chu": "Thiếu file cache.",
                    }
                )
                continue

            trong_manifest = int(
                self.manifest.loc[
                    self.manifest["sequence_id"] == sequence_id, "n_frame_dung_duoc"
                ].iloc[0]
            )
            if n_frame != trong_manifest:
                ghi_chu = (
                    f"Số frame trên đĩa ({n_frame}) khác manifest "
                    f"({trong_manifest}) — dữ liệu đã thay đổi sau khi audit."
                )
            elif not bang.empty and int(bang["frame_id"].max()) >= n_frame:
                ghi_chu = (
                    f"Cache có frame_id tới {int(bang['frame_id'].max())} trong khi "
                    f"sequence chỉ có {n_frame} frame — cache sinh từ lần chạy khác."
                )

            cac_dong.append(
                {
                    "sequence_id": sequence_id,
                    "role": role,
                    "n_frame": n_frame,
                    "n_hop": len(bang),
                    "nguyen_ven": not ghi_chu,
                    "ghi_chu": ghi_chu,
                }
            )
        return pd.DataFrame(cac_dong)


def load_observations(
    role: str | None = None, cache_dir: Path | None = None
) -> pd.DataFrame:
    """Đọc gộp toàn bộ hộp của mọi sequence thuộc một vai trò split.

    Dùng khi cần nhìn dữ liệu ở dạng bảng phẳng (thống kê, kiểm tra nhanh).
    Với vòng lặp của bộ bám thì phải dùng `DetectionCache.iter_frames` vì
    hàm này KHÔNG cho biết những frame rỗng.

    Tham số:
        role: Lọc theo vai trò split. None = lấy tất cả.
        cache_dir: Thư mục cache. Mặc định `work/detector_cache`.

    Trả về:
        Bảng gộp, sắp theo `(sequence_id, frame_id, agent_id)`.
    """
    cache = DetectionCache(cache_dir)
    cac_bang = [
        cache.load_sequence(sequence_id)
        for sequence_id, _ in cache.danh_sach_sequence(role)
    ]
    if not cac_bang:
        return pd.DataFrame()
    return pd.concat(cac_bang, ignore_index=True).sort_values(
        ["sequence_id", "frame_id", "agent_id"], kind="stable"
    )
