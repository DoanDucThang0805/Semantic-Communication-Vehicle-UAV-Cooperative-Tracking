"""receiver_belief.py — Nhóm A: 6 feature mô tả NIỀM TIN của bên nhận.

Thuộc: Nhóm 3, WI-3.1 .. WI-3.6 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.1 và Bảng 2, dòng "Receiver belief":
    *"tr(P), position/velocity standard deviation, track age, time since
    external update, receiver speed"*.

Vai trò:
    Đây là nhóm đặc trưng **làm nên tên bài báo**. Mọi phương pháp khác
    trong Bảng 1 của bản thảo đều quyết định gửi hay không dựa trên thứ mà
    **bên gửi** nhìn thấy; RBA-Update quyết định dựa trên thứ mà **bên
    nhận** đang tin. Sáu con số dưới đây chính là toàn bộ nội dung của
    "niềm tin" đó.

    Toàn bộ nhóm A được tính từ **một** đối tượng: track receiver `i(j)` mà
    UAV candidate `j` được ghép vào (WI-2.4). Vì vậy mọi hàm ở đây nhận
    `track: Track | None` — và `None` **không phải** trường hợp hiếm cần
    xử lý qua loa: đã đo trên toàn bộ dữ liệu thật, **19,2% UAV candidate
    (3.209/16.712) không có track nào trong gate 5 m**.

    Bản thảo mục 4.1 quy định rõ cách xử lý trường hợp đó:

        *"If no valid track exists, the implementation assigns the initial
        receiver uncertainty and a bounded large innovation."*

    Nghĩa là nhóm A dùng `P0` — **đúng ma trận `P0` mà một track mới sẽ
    được khởi tạo**, không phải một biến thể rút gọn nào khác. Cách đọc này
    cũng nhất quán với ngữ nghĩa: khi bên nhận chưa hề có track nào ở đó,
    niềm tin của nó về vật thể ấy đúng bằng niềm tin lúc mới sinh track.

Phụ thuộc module nội bộ:
    main_code.tracking.receiver_tracker (đọc `Track`, không sửa).

Không được phụ thuộc ngược:
    KHÔNG import main_code.labels, KHÔNG chạm ground truth (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — toàn hàm thuần, không sửa `Track` truyền vào.
"""

from __future__ import annotations

import numpy as np

from main_code.core.constants import NEVER_RECEIVED_EXTERNAL_UPDATE
from main_code.tracking.receiver_tracker import Track, hiep_phuong_sai_khoi_tao

KMH_SANG_MS: float = 3.6
"""Hệ số quy đổi km/h -> m/s. Khoá `ego_speed` trong YAML của V2U4Real ghi
bằng km/h — đã kiểm chứng bằng cách đối chiếu với độ dịch chuyển `lidar_pose`
giữa hai frame liên tiếp (tỉ số đo được 3,602)."""


def hiep_phuong_sai_hien_hanh(track: Track | None) -> np.ndarray:
    """Lấy ma trận hiệp phương sai dùng cho nhóm A, xử lý luôn ca không có track.

    Gom vào một chỗ để cả 3 feature 1-2-3 dùng chung **đúng một** cách xử
    lý ca biên. Ba nơi tự xử lý riêng là ba cơ hội để chúng trôi lệch nhau.

    Tham số:
        track: Track receiver đã ghép với candidate, hoặc None khi không có
            track nào trong gate (bản thảo mục 4.1).

    Trả về:
        Ma trận 4x4. Là `track.covariance` nếu có track; ngược lại là `P0`
        từ `hiep_phuong_sai_khoi_tao()` — chính là "initial receiver
        uncertainty" mà bản thảo mục 4.1 chỉ định.

        **Trả về bản sao** khi có track, để bên gọi không thể vô tình sửa
        niềm tin của tracker thật qua tham chiếu này.
    """
    if track is None:
        return hiep_phuong_sai_khoi_tao()
    return track.covariance.copy()


def feature_1_receiver_cov_trace(track: Track | None) -> float:
    """Feature 1 — `tr(P)`: tổng độ bất định của niềm tin bên nhận.

    Bản thảo Bảng 2 ghi thẳng `tr(P)`, không kèm hệ số hay chuẩn hoá nào,
    nên đây là **vết đầy đủ của ma trận 4x4** — cộng cả 2 thành phần vị trí
    lẫn 2 thành phần vận tốc.

    Ý nghĩa: `tr(P)` lớn nghĩa là bên nhận đang mơ hồ về vật thể này, nên
    một tin nhắn từ UAV có nhiều khả năng đáng gửi. Đây là tín hiệu thô
    nhất trong 16 đặc trưng, và cũng là tín hiệu trực tiếp nhất cho luận
    điểm của bài báo.

    ⚠️ **LỆCH CÓ CHỦ ĐÍCH so với bản tham chiếu `src/rba_v2u`.** Ở nhánh
    không có track, `tracker.py:108` gán `cov_trace = 2.0 *
    initial_position_std**2`, tức chỉ lấy **phần vị trí** của `P0` (bằng 8,0
    với `P0` của ta) chứ không lấy vết đầy đủ (bằng 458,0). Ta **không**
    theo, vì ba lý do:

    1. Nó **tự mâu thuẫn với chính định nghĩa của feature 1**: ở nhánh có
       track, cùng biến đó lấy `np.trace(track.P)` đầy đủ 4x4. Một cột dữ
       liệu không thể mang hai định nghĩa khác nhau tuỳ theo dòng.
    2. Bản thảo mục 4.1 nói gán "the initial receiver uncertainty" — tức
       `P0`, không nói lấy một khối con của `P0`.
    3. Về ngữ nghĩa: khi không có track, ta **không biết gì** về vận tốc
       vật thể. Bỏ đi thành phần vận tốc của `P0` chính là vứt bỏ đúng phần
       bất định lớn nhất và thật nhất.

    Hệ quả đã đo trên đúng quần thể sẽ đi vào tập huấn luyện (16.712 UAV
    candidate, toàn bộ 34 sequence):

    | Nhóm | Tỉ lệ | `tr(P)` |
    |---|---|---|
    | Có track ghép được | 80,80% | trung vị **0,75** · phân vị 99 **498,6** · max 746,4 |
    | Không có track | 19,20% | **458,0** (hằng số) |

    Giá trị 458 nằm ở vùng rất cao nhưng **vẫn chồng lấn** với đuôi phân bố
    của track thật — 2,21% track thật có `tr(P)` vượt 458 — nên feature
    không suy biến thành biến nhị phân trá hình. Ngược lại, giá trị 8,0 của
    bản tham chiếu rơi vào **giữa** phân bố track thật, tức tín hiệu "bên
    nhận chưa có track nào ở đây" bị hoà lẫn và mất hẳn.

    Tham số:
        track: Track receiver đã ghép, hoặc None nếu không có track hợp lệ.

    Trả về:
        `tr(P)`, đơn vị hỗn hợp (m² cho 2 hạng đầu, (m/s)² cho 2 hạng sau).
        Luôn dương vì `P` là ma trận hiệp phương sai xác định dương.
    """
    return float(np.trace(hiep_phuong_sai_hien_hanh(track)))


def _gop_do_lech_chuan(khoi_2x2: np.ndarray) -> float:
    """Gộp hai phương sai trên đường chéo của một khối 2x2 thành một độ lệch chuẩn.

    ⚠️ **LỰA CHỌN KỸ THUẬT — bản thảo KHÔNG khoá công thức này.** Bảng 2 chỉ
    ghi "position/velocity standard deviation", tức một số vô hướng, mà
    `P` lại cho hai phương sai riêng theo trục x và y. Phải tự chọn cách gộp.

    Chọn `sqrt((P_xx + P_yy) / 2)` — căn bậc hai của phương sai **trung
    bình**. So với hai phương án còn lại:

    | Cách gộp | Vấn đề |
    |---|---|
    | `sqrt(P_xx + P_yy)` | Là độ lệch chuẩn của *sai số tổng*, lớn hơn hệ số `sqrt(2)`; không còn là "độ lệch chuẩn theo một trục" nên khó diễn giải và không so sánh trực tiếp được với `sigma_p` của bên gửi (feature 9) |
    | `max(sqrt(P_xx), sqrt(P_yy))` | Vứt bỏ hoàn toàn thông tin của trục còn lại |

    Cách đã chọn giữ đúng thứ nguyên "mét" và **cùng thang đo với feature 9**
    (`candidate_sigma_pos`), điều kiện cần để feature 8 (NIS xấp xỉ) cộng
    được hai phương sai đó vào cùng một mẫu số. Trùng luôn với bản tham
    chiếu `src/rba_v2u` (`tracker.py:117-118`).

    Tham số:
        khoi_2x2: Khối con 2x2 của `P` — `P[0:2,0:2]` cho vị trí hoặc
            `P[2:4,2:4]` cho vận tốc.

    Trả về:
        Độ lệch chuẩn vô hướng, không âm. Kẹp sàn ở 0 trước khi lấy căn để
        một sai số làm tròn cực nhỏ không sinh ra `NaN` (dạng Joseph ở
        WI-2.6 đã bảo đảm không âm, đây chỉ là lớp phòng vệ thứ hai).
    """
    trung_binh_phuong_sai = float(np.trace(khoi_2x2)) / 2.0
    return float(np.sqrt(max(trung_binh_phuong_sai, 0.0)))


def feature_2_position_std(track: Track | None) -> float:
    """Feature 2 — `position_std`: độ bất định VỊ TRÍ của niềm tin bên nhận.

    Lấy khối `P[0:2, 0:2]` rồi gộp bằng `_gop_do_lech_chuan` (xem docstring
    hàm đó — công thức gộp là **lựa chọn kỹ thuật**, không phải bản thảo).

    Đây là feature dễ diễn giải nhất của nhóm A: "bên nhận đang sai vị trí
    khoảng bao nhiêu mét". Cũng chính là `sigma_receiver_pos` mà feature 8
    dùng ở mẫu số.

    Không có track: dùng `P0`, cho ra đúng `INITIAL_POSITION_STD` = 2,0 m.

    Tham số:
        track: Track receiver đã ghép, hoặc None.

    Trả về:
        Độ lệch chuẩn vị trí (m), không âm.
    """
    return _gop_do_lech_chuan(hiep_phuong_sai_hien_hanh(track)[0:2, 0:2])


def feature_3_velocity_std(track: Track | None) -> float:
    """Feature 3 — `velocity_std`: độ bất định VẬN TỐC của niềm tin bên nhận.

    Giống feature 2 nhưng trên khối `P[2:4, 2:4]`.

    Feature này tách bạch được hai tình huống mà feature 1 gộp chung: một
    track vừa được cập nhật vị trí nhưng vẫn mơ hồ về hướng đi (vận tốc bất
    định lớn) là ứng viên rất khác so với một track đã bám ổn định.

    Không có track: dùng `P0`, cho ra đúng `INITIAL_VELOCITY_STD` = 15,0 m/s.

    Tham số:
        track: Track receiver đã ghép, hoặc None.

    Trả về:
        Độ lệch chuẩn vận tốc (m/s), không âm.
    """
    return _gop_do_lech_chuan(hiep_phuong_sai_hien_hanh(track)[2:4, 2:4])


def feature_4_track_age(track: Track | None) -> float:
    """Feature 4 — `track_age`: track này đã sống bao nhiêu frame.

    Đơn vị **frame** (LỰA CHỌN KỸ THUẬT đã khoá ở WI-2.1; feature_plan.md
    mục 8 điểm 3). Chọn frame thay vì giây vì mọi bộ đếm trong `Track` đều
    là số nguyên frame — quy đổi ra giây chỉ là nhân 0,1 và sẽ tạo thêm một
    chỗ có thể quy đổi nhầm mà không được gì.

    **Không có track thì trả về 0,0** — LỰA CHỌN KỸ THUẬT, bản thảo im lặng.
    Lý do: 0 là giá trị mà một track **vừa mới sinh ra** sẽ có, và "bên nhận
    chưa có track nào ở đây" đúng là tình huống tương đương với "sắp phải
    sinh một track mới". Cách này cũng trùng bản tham chiếu
    (`rba_v2u/tracker.py:111`).

    Lưu ý là ở đây 0 **không** gây nhập nhằng như trường hợp feature 5: một
    track thật có tuổi 0 chỉ tồn tại đúng ở frame nó sinh ra, và một
    candidate không ghép được track thì cũng thực sự chưa có lịch sử nào.

    Tham số:
        track: Track receiver đã ghép, hoặc None.

    Trả về:
        Tuổi track tính bằng frame, dạng float để đồng nhất kiểu cột.
    """
    if track is None:
        return 0.0
    return float(track.age)


def feature_5_time_since_external_update(track: Track | None) -> float:
    """Feature 5 — `time_since_external_update`: thông tin HỢP TÁC đã cũ bao lâu.

    Đây là đặc trưng mang tính "receiver-belief-aware" rõ nhất trong 16 cái:
    nó đo riêng độ cũ của thông tin **đến từ UAV**, không tính các lần bên
    nhận tự nhìn thấy vật thể bằng LiDAR của mình. Một track được xe bám
    liên tục nhưng chưa từng nhận tin UAV vẫn phải có giá trị rất lớn ở đây
    — đó chính là lúc một tin nhắn mới đáng giá nhất.

    Đơn vị **frame**, thống nhất với feature 4.

    **Ca "chưa từng nhận tin UAV"** dùng mốc canh
    `NEVER_RECEIVED_EXTERNAL_UPDATE` = 10 000 (đã khoá ở WI-2.1/2.5), nên
    giá trị thực tế là `10 000 + track_age`. LỰA CHỌN KỸ THUẬT; lý do đầy đủ
    ở `feature_plan.md` mục 5, ghi chú dưới bảng nhóm A. Tóm tắt: gán bằng
    `track_age` như phương án ban đầu sẽ làm track *chưa bao giờ* hợp tác
    lẫn với track đã nhận tin ngay lúc sinh — đúng hai tình huống mà giá trị
    của một tin nhắn khác nhau nhiều nhất.

    **Không có track** cũng trả về mốc canh `NEVER_RECEIVED_EXTERNAL_UPDATE`
    (không cộng tuổi, vì không có tuổi nào để cộng). Trùng bản tham chiếu
    (`rba_v2u/tracker.py:112` dùng đúng 10 000).

    Tham số:
        track: Track receiver đã ghép, hoặc None.

    Trả về:
        Số frame kể từ lần cập nhật ngoài gần nhất, dạng float.
    """
    if track is None:
        return float(NEVER_RECEIVED_EXTERNAL_UPDATE)
    return float(track.frames_since_external_update)


def feature_6_receiver_speed(ego_speed_kmh: float) -> float:
    """Feature 6 — `receiver_speed`: tốc độ của CHÍNH XE nhận (agent 1), m/s.

    ⚠️ **ĐIỂM LỆCH CÓ CHỦ ĐÍCH so với bản tham chiếu `src/rba_v2u`.**
    `tracker.py:120` tính `speed = norm(track.x[2:])`, tức tốc độ của **vật
    thể đang được bám**, và gán 0,0 khi không có track. Ta hiểu khác.

    Lý do: bản thảo mục 3.1 định nghĩa dứt khoát *"Agent 1 is a ground
    vehicle and acts as **the receiver**"*. Suốt bản thảo, "receiver" luôn
    trỏ tới agent 1 — "receiver track", "receiver covariance", "receiver
    tracker" đều là "của agent 1". Vậy "receiver speed" ở Bảng 2 là tốc độ
    của agent 1, không phải tốc độ của một vật thể mà agent 1 đang bám.
    Nếu bản thảo muốn nói tốc độ vật thể thì đã viết "track speed", giống
    cách nó viết "track age" ngay bên cạnh.

    Cách hiểu này còn hợp lý về vật lý: tốc độ xe nhận chi phối mức khó của
    bài toán bám (xe chạy nhanh thì hình học thay đổi nhanh, quan sát cũ
    mất giá trị nhanh hơn), nên nó là ngữ cảnh chung của cả frame. Giá trị
    vì thế **giống nhau cho mọi candidate trong cùng một frame** — đúng như
    bản chất một đặc trưng ngữ cảnh, không phải lỗi.

    **Nguồn dữ liệu và đơn vị.** Lấy khoá `ego_speed` trong YAML annotation
    của agent 1. Đã kiểm chứng đơn vị bằng cách đối chiếu với độ dịch chuyển
    `lidar_pose` giữa hai frame liên tiếp (dt = 0,1 s) trên 40 frame: tỉ số
    `ego_speed / tốc_độ_từ_pose` = **3,602**, tức `ego_speed` ghi bằng
    **km/h**. Hàm này quy đổi sang **m/s** để đồng nhất thứ nguyên với vận
    tốc của track và với feature 10.

    Tham số:
        ego_speed_kmh: Giá trị `ego_speed` đọc thẳng từ YAML của agent 1,
            đơn vị km/h.

    Trả về:
        Tốc độ xe nhận, đơn vị **m/s**.

    Ngoại lệ:
        ValueError: nếu tốc độ âm — dữ liệu vào đã hỏng, báo sớm còn hơn để
            một giá trị vô nghĩa lan vào bảng đặc trưng.
    """
    if ego_speed_kmh < 0.0:
        raise ValueError(f"ego_speed không được âm, nhận {ego_speed_kmh}.")
    return float(ego_speed_kmh) / KMH_SANG_MS
