"""Theo dõi object qua nhiều frame bằng Kalman filter -- tạo ra "niềm tin"
(belief) của xe về từng vật thể xung quanh.

Vì sao cần: association chỉ xử lý **một khoảnh khắc**. Nhưng để quyết định
"tin này từ UAV có đáng gửi không", xe cần biết trạng thái tích lũy theo thời
gian của từng vật thể:

* đang ước lượng nó ở đâu, đi hướng nào (``state``);
* ước lượng đó **chắc chắn đến mức nào** (``covariance``);
* đã bao lâu chưa nhận tin mới về nó (``frames_since_external``).

Ba thứ này chính là "receiver belief" trong tên đề tài. Ví dụ cùng một tin từ
UAV: nếu xe vừa nhìn thấy vật đó frame trước và độ bất định còn thấp thì gửi
thêm gần như vô ích; nếu xe đã mất dấu 10 frame và độ bất định đã phình to thì
tin đó rất giá trị.

Phần lọc Kalman dùng thư viện chuẩn ``filterpy`` (``KalmanFilter`` và
``Q_discrete_white_noise``) thay vì tự cài phương trình -- cùng thư viện mà
AB3DMOT dùng, và AB3DMOT chính là chuẩn đánh giá tracking mà tài liệu dự án
trích dẫn. Module này chỉ lo phần quanh bộ lọc: ghép quan sát với track, sinh
/ xoá track, và theo dõi thời gian kể từ tin ngoài gần nhất.

Mô hình: vận tốc không đổi (constant velocity), trạng thái ``[x, y, vx, vy]``.
Mỗi frame gồm 2 pha:

* **predict** -- vật thể được dự đoán đi tiếp theo vận tốc hiện tại, độ bất
  định **tăng lên** (càng lâu không thấy càng mơ hồ);
* **update** -- có quan sát mới thì chỉnh lại ước lượng, độ bất định **giảm**.

Chỉ đo **vị trí** (``z = [x, y]``), để Kalman tự suy ra vận tốc, vì một
detector thật mỗi frame chỉ cho ra hộp bao chứ không cho vận tốc. (Bản
``rba_v2u/tracker.py`` đo cả vận tốc vì bảng quan sát của nó đã tính sẵn vx/vy
bằng sai phân -- khác biệt có chủ ý, không phải nhầm lẫn.)

Cách dùng::

    tracker = KalmanTracker(dt=0.1)
    for frame in sequence:
        tracker.predict()
        tracker.update(ego_detections, external=False)   # xe tự thấy
        tracker.update(uav_detections, external=True)    # tin UAV gửi sang
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import KalmanFilter

from .association import associate_objects

# Chưa từng nhận tin ngoài: dùng số lớn thay vì None để so sánh/đưa vào
# feature không phải xử lý trường hợp đặc biệt.
NEVER_UPDATED_EXTERNALLY = 10_000


@dataclass
class Track:
    """Một vật thể đang được theo dõi, kèm mức độ tin cậy của ước lượng.

    Trạng thái và hiệp phương sai được giữ bên trong ``kalman_filter`` (đối
    tượng ``filterpy.kalman.KalmanFilter``); các thuộc tính bên dưới chỉ là
    lối truy cập cho gọn.

    Attributes:
        track_id: Số hiệu do tracker tự cấp, tăng dần, không phải ID nhãn.
        kalman_filter: Bộ lọc Kalman riêng của track này.
        age: Số frame kể từ khi track được tạo.
        hits: Số lần thực sự khớp được với một quan sát.
        missed: Số frame liên tiếp gần đây không khớp được quan sát nào.
        frames_since_external: Số frame kể từ lần cuối nhận tin từ UAV. Đây là
            đặc trưng cốt lõi của đề tài -- càng lớn thì tin mới càng giá trị.
        class_name: Loại vật thể, giữ để báo cáo/thống kê.
    """

    track_id: int
    kalman_filter: KalmanFilter
    age: int = 1
    hits: int = 1
    missed: int = 0
    frames_since_external: int = NEVER_UPDATED_EXTERNALLY
    class_name: str = "unknown"

    @property
    def state(self) -> np.ndarray:
        """Trạng thái ước lượng ``[x, y, vx, vy]``."""
        return np.asarray(self.kalman_filter.x).reshape(-1)

    @property
    def covariance(self) -> np.ndarray:
        """Ma trận hiệp phương sai 4x4 -- độ bất định của ``state``."""
        return np.asarray(self.kalman_filter.P)

    @property
    def position(self) -> np.ndarray:
        """Vị trí ước lượng ``[x, y]``."""
        return self.state[:2]

    @property
    def velocity(self) -> np.ndarray:
        """Vận tốc ước lượng ``[vx, vy]``."""
        return self.state[2:]

    @property
    def position_std_m(self) -> float:
        """Độ lệch chuẩn vị trí (m) -- tóm tắt "xe đang mơ hồ cỡ nào".

        Lấy căn bậc hai của phương sai trung bình theo 2 trục x/y.
        """
        return float(np.sqrt(max(np.trace(self.covariance[:2, :2]) / 2.0, 0.0)))

    def is_confirmed(self, min_hits: int) -> bool:
        """Track đã đủ tin cậy để báo ra ngoài chưa.

        Một quan sát đơn lẻ có thể là nhiễu. Chỉ khi khớp được ``min_hits``
        lần thì mới coi là vật thể có thật. Quy ước này lấy từ SORT/AB3DMOT
        và tồn tại đúng để tránh detection nhiễu sinh ra track rác bị tính là
        false positive.

        Track chưa xác nhận vẫn nằm trong tracker và vẫn tham gia ghép cặp --
        nếu loại chúng khỏi bước ghép thì quan sát tiếp theo của cùng vật thể
        sẽ lại sinh thêm một track mới nữa.
        """
        return self.hits >= min_hits


class KalmanTracker:
    """Bộ theo dõi đa vật thể dùng Kalman filter vận tốc không đổi.

    Ghép quan sát mới với track đang có bằng ``thangcode.core.association``
    (Hungarian + ngưỡng khoảng cách) -- dùng lại đúng module đã viết và đã
    kiểm chứng, không cài lại logic ghép cặp lần nữa.
    """

    def __init__(
        self,
        dt: float = 0.1,
        process_accel_std: float = 1.2,
        initial_position_std: float = 4.0,
        initial_velocity_std: float = 3.0,
        gate_m: float = 5.0,
        max_missed_frames: int = 8,
        min_hits: int = 3,
    ):
        """Khởi tạo tracker.

        Args:
            dt: Khoảng thời gian giữa 2 frame (giây). V2U4Real là 10 Hz -> 0.1.
            process_accel_std: Mức gia tốc bất ngờ mà mô hình cho phép (m/s^2).
                Càng lớn thì bộ lọc càng "tin quan sát, ngờ dự đoán".
            initial_position_std: Độ bất định vị trí khi vừa tạo track (m).
            initial_velocity_std: Độ bất định vận tốc khi vừa tạo track (m/s).
                Đặt cao vì từ một quan sát đơn lẻ chưa suy ra được vận tốc.
            gate_m: Ngưỡng khoảng cách để ghép quan sát với track (m).
            max_missed_frames: Mất dấu quá số frame này thì xóa track.
            min_hits: Số lần phải khớp được quan sát thì track mới được báo ra
                ngoài qua :meth:`belief_snapshot`. Mặc định 3 theo quy ước
                SORT/AB3DMOT. Đặt 1 để báo mọi track ngay khi vừa sinh.
        """
        self.dt = float(dt)
        self.process_accel_std = float(process_accel_std)
        self.initial_position_std = float(initial_position_std)
        self.initial_velocity_std = float(initial_velocity_std)
        self.gate_m = float(gate_m)
        self.max_missed_frames = int(max_missed_frames)
        self.min_hits = int(min_hits)
        self.tracks: list[Track] = []
        self._next_track_id = 1

    def _new_filter(self, x: float, y: float, position_std: float) -> KalmanFilter:
        """Dựng một ``KalmanFilter`` vận tốc không đổi cho track mới.

        * ``F`` -- vị trí mới = vị trí cũ + vận tốc * dt, vận tốc giữ nguyên.
        * ``H`` -- chỉ quan sát được 2 thành phần vị trí của trạng thái.
        * ``Q`` -- nhiễu gia tốc trắng: vật thể có thể tăng/giảm tốc bất ngờ,
          nên độ bất định phải tự phình ra sau mỗi bước dự đoán.
        """
        dt = self.dt
        kalman_filter = KalmanFilter(dim_x=4, dim_z=2)
        kalman_filter.x = np.array([x, y, 0.0, 0.0], dtype=float)
        kalman_filter.F = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        kalman_filter.H = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )
        # order_by_dim=False cho thứ tự [x, y, vx, vy] khớp với vector trạng
        # thái ở trên (mặc định của filterpy là [x, vx, y, vy]).
        kalman_filter.Q = Q_discrete_white_noise(
            dim=2,
            dt=dt,
            var=self.process_accel_std**2,
            block_size=2,
            order_by_dim=False,
        )
        position_variance = max(position_std**2, self.initial_position_std**2)
        kalman_filter.P = np.diag(
            [
                position_variance,
                position_variance,
                self.initial_velocity_std**2,
                self.initial_velocity_std**2,
            ]
        )
        return kalman_filter

    def predict(self) -> None:
        """Đẩy mọi track tiến 1 frame: vị trí đi tiếp, độ bất định tăng lên."""
        for track in self.tracks:
            track.kalman_filter.predict()
            track.age += 1
            track.missed += 1
            track.frames_since_external += 1

    def _spawn(self, detection: dict, external: bool) -> Track:
        """Tạo track mới từ một quan sát chưa khớp được track nào."""
        track = Track(
            track_id=self._next_track_id,
            kalman_filter=self._new_filter(
                float(detection["x"]),
                float(detection["y"]),
                float(detection.get("sigma_pos", self.initial_position_std)),
            ),
            missed=0,
            frames_since_external=0 if external else NEVER_UPDATED_EXTERNALLY,
            class_name=str(detection.get("class_name", "unknown")),
        )
        self._next_track_id += 1
        self.tracks.append(track)
        return track

    def _kalman_update(self, track: Track, detection: dict, external: bool) -> None:
        """Kết hợp quan sát mới vào track: chỉnh ước lượng, giảm độ bất định."""
        position_std = float(detection.get("sigma_pos", 1.0))
        track.kalman_filter.update(
            np.array([float(detection["x"]), float(detection["y"])], dtype=float),
            R=np.eye(2) * (position_std**2),
        )
        track.missed = 0
        track.hits += 1
        if external:
            track.frames_since_external = 0

    def update(self, detections: list[dict], external: bool = False) -> dict:
        """Ghép danh sách quan sát với các track hiện có rồi cập nhật.

        Args:
            detections: Danh sách dict, mỗi dict cần ``x``, ``y``; tuỳ chọn
                ``sigma_pos`` (độ bất định của phép đo) và ``class_name``.
            external: ``True`` nếu quan sát đến từ UAV (tin truyền qua mạng),
                ``False`` nếu do xe tự phát hiện. Cờ này điều khiển
                ``frames_since_external`` -- đặc trưng then chốt của đề tài.

        Returns:
            Thống kê ngắn của bước cập nhật: số cặp ghép được, số track mới
            sinh ra, số track bị xóa vì mất dấu quá lâu.
        """
        if not detections:
            return {"n_matched": 0, "n_spawned": 0, "n_removed": self._prune()}

        if not self.tracks:
            for detection in detections:
                self._spawn(detection, external)
            return {
                "n_matched": 0,
                "n_spawned": len(detections),
                "n_removed": self._prune(),
            }

        # Dùng lại module association đã kiểm chứng. Cả track lẫn quan sát đều
        # cần dạng (N, 3); trục z không dùng nên đặt 0.
        track_centers = np.array(
            [[track.state[0], track.state[1], 0.0] for track in self.tracks]
        )
        detection_centers = np.array(
            [[float(d["x"]), float(d["y"]), 0.0] for d in detections]
        )
        result = associate_objects(
            track_centers, detection_centers, gate_m=self.gate_m
        )

        for track_index, detection_index, _ in result.matches:
            self._kalman_update(
                self.tracks[track_index], detections[detection_index], external
            )

        for detection_index in result.unmatched_uav:
            self._spawn(detections[detection_index], external)

        return {
            "n_matched": result.n_matched,
            "n_spawned": len(result.unmatched_uav),
            "n_removed": self._prune(),
        }

    def nearest_track(self, detection: dict) -> tuple[Track | None, float]:
        """Track gần nhất với một quan sát, nếu nằm trong ngưỡng ``gate_m``.

        Dùng để **xem trước** mà không thay đổi gì: cần biết tin này sẽ khớp
        vào track nào trước khi quyết định có nhận nó hay không (bước tính
        utility trong ``thangcode.core.utility``).

        Returns:
            Cặp ``(track, khoảng_cách)``. ``track`` là ``None`` nếu chưa có
            track nào hoặc track gần nhất vẫn xa hơn ngưỡng -- khi đó khoảng
            cách trả về vẫn là khoảng cách tới track gần nhất (``inf`` nếu
            chưa có track nào).
        """
        if not self.tracks:
            return None, float("inf")
        point = np.array([float(detection["x"]), float(detection["y"])])
        distances = [
            float(np.linalg.norm(track.position - point)) for track in self.tracks
        ]
        index = int(np.argmin(distances))
        if distances[index] > self.gate_m:
            return None, distances[index]
        return self.tracks[index], distances[index]

    def _prune(self) -> int:
        """Xóa các track mất dấu quá lâu; trả về số track đã xóa."""
        before = len(self.tracks)
        self.tracks = [
            track for track in self.tracks if track.missed <= self.max_missed_frames
        ]
        return before - len(self.tracks)

    @property
    def confirmed_tracks(self) -> list[Track]:
        """Các track đã đủ tin cậy để báo ra ngoài (xem :meth:`Track.is_confirmed`)."""
        return [track for track in self.tracks if track.is_confirmed(self.min_hits)]

    def belief_snapshot(self, confirmed_only: bool = True) -> list[dict]:
        """Chụp lại "niềm tin" hiện tại về các track -- dữ liệu cho bước sau.

        Args:
            confirmed_only: Mặc định chỉ báo track đã xác nhận, đúng cách một
                hệ thống thật công bố kết quả. Đặt ``False`` để xem cả track
                tạm thời khi cần gỡ lỗi.

        Returns:
            Danh sách dict mô tả từng track: vị trí, vận tốc, độ bất định và
            số frame kể từ lần cuối nhận tin từ UAV.
        """
        tracks = self.confirmed_tracks if confirmed_only else self.tracks
        return [
            {
                "track_id": track.track_id,
                "x": float(track.state[0]),
                "y": float(track.state[1]),
                "vx": float(track.state[2]),
                "vy": float(track.state[3]),
                "position_std_m": track.position_std_m,
                "covariance_trace": float(np.trace(track.covariance)),
                "age": track.age,
                "hits": track.hits,
                "missed": track.missed,
                "frames_since_external": track.frames_since_external,
                "class_name": track.class_name,
            }
            for track in tracks
        ]
