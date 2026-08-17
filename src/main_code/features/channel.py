"""channel.py — Nhóm D: 4 feature mô tả điều kiện KÊNH TRUYỀN.

Thuộc: Nhóm 3, WI-3.13 .. WI-3.16 (work_breakdown.md).
Định nghĩa gốc: bản thảo Bảng 2 dòng "Channel":
    *"SNR, loss probability, normalized delay and bits"*.

Vai trò:
    Cho phép chính sách truyền tin **thích ứng theo tài nguyên**: khi kênh
    xấu, một tin nhắn có cùng giá trị nội dung nhưng chi phí kỳ vọng cao
    hơn. Đây là nhóm đặc trưng làm nên chữ "Bandwidth-Constrained" trong
    tiêu đề bài báo.

⚠️ **PHẢI ĐỌC TRƯỚC KHI XEM KẾT QUẢ — cả 4 feature nhóm này gần như không
có phương sai trong bảng huấn luyện, và đó là ĐÚNG THEO BẢN THẢO:**

    | Feature | Giá trị khi huấn luyện | Có biến thiên trong sweep? |
    |---|---|---|
    | 13 `snr_db` | 10,0 (hằng số) | **KHÔNG** — bản thảo không quét SNR |
    | 14 `p_loss` | 0,0 (hằng số) | Có: {0 · 0,1 · 0,3} |
    | 15 `delay_ratio` | 0,1667 (hằng số) | Có: 5 mức |
    | 16 `message_bits_ratio` | 1,0 (hằng số) | Chỉ trong ablation codec |

    Bản thảo mục 5.4 khoá cấu hình huấn luyện là **một điểm duy nhất**
    (20 ms, p_loss 0, SNR 10 dB), còn sweep thì *"disabled during pilot
    development and enabled only after the base configuration is locked"*.
    Vì vậy Random Forest huấn luyện trên bảng mặc định sẽ **không bao giờ
    chia trên 4 cột này** — phương sai bằng 0 thì không có mức giảm bất
    thuần nào để đạt được.

    Đây **không phải bug**, và cũng không làm 4 cột đó vô dụng: ở bước suy
    luận (WI-8.1) và sweep (WI-10.3), giá trị của chúng thay đổi, và ablation
    "(iii) channel features" ở mục 5.4 bản thảo chính là phép đo xem việc
    giữ chúng có ích hay không. Ghi rõ ở đây để sau này không ai thấy
    `feature_importance ~ 0` rồi kết luận nhầm là cài sai.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.channel.channel_scenario.

Không được phụ thuộc ngược:
    KHÔNG chạm ground truth (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — toàn hàm thuần.
"""

from __future__ import annotations

from main_code.channel.channel_scenario import ChannelScenario
from main_code.core.constants import PACKET_TOTAL_BITS


def feature_13_snr_db(scenario: ChannelScenario) -> float:
    """Feature 13 — `snr_db`: SNR của kênh (dB), đọc thẳng từ kịch bản.

    Bản thảo mục 8 nói rõ đây là **metadata thuần**: *"SNR is metadata for
    the utility regressor rather than a physical-layer error generator"*.
    Nó KHÔNG xuất hiện trong eq. 4, tức không ảnh hưởng gì tới việc gói tin
    có tới hay không. Vai trò duy nhất là làm đầu vào cho bộ hồi quy.

    Hằng số 10,0 trong mọi cấu hình bản thảo mô tả (kể cả sweep) — xem bảng
    ở docstring module.

    Tham số:
        scenario: Kịch bản kênh đang active (WI-5.1).

    Trả về:
        SNR (dB).
    """
    return float(scenario.snr_db)


def feature_14_p_loss(scenario: ChannelScenario) -> float:
    """Feature 14 — `p_loss`: xác suất mất gói của kênh.

    ⚠️ Đây là **tham số của kịch bản**, KHÔNG phải kết quả giao gói thực tế.
    Theo eq. 4, việc một gói có tới hay không còn phụ thuộc biến ngẫu nhiên
    đều `U_{q,t,j}` sinh từ hạt giống thí nghiệm. Nhầm hai thứ này sẽ đưa
    **kết quả** của một phép thử ngẫu nhiên vào đặc trưng dùng để **ra quyết
    định trước khi thử** — tức nhìn trộm tương lai.

    Tham số:
        scenario: Kịch bản kênh đang active.

    Trả về:
        Xác suất mất gói, thuộc [0, 1].
    """
    return float(scenario.p_loss)


def feature_15_delay_ratio(scenario: ChannelScenario) -> float:
    """Feature 15 — `delay_ratio`: độ trễ đã chuẩn hoá theo thời hạn.

    ⚠️ **LỰA CHỌN KỸ THUẬT.** Bảng 2 ghi "normalized delay" mà không cho
    công thức; chọn `delay_ms / d_max`. Lý do đầy đủ ở docstring
    `ChannelScenario.delay_ratio`. Tóm tắt: `d_max` là thang chuẩn hoá duy
    nhất mà bản thảo cung cấp cho đại lượng này (eq. 4), và mốc 1,0 mang
    đúng nghĩa vật lý "vượt mức này là chắc chắn trượt thời hạn".

    Tham số:
        scenario: Kịch bản kênh đang active.

    Trả về:
        Tỉ số trễ, không thứ nguyên, không âm. Có thể **lớn hơn 1** (các mức
        sweep 300/500/1000 ms cho 2,5 · 4,167 · 8,333) — cố ý không kẹp, vì
        chính phần vượt ngưỡng mới là thông tin có ích.
    """
    return float(scenario.delay_ratio)


def feature_16_message_bits_ratio(payload_bits: int = PACKET_TOTAL_BITS) -> float:
    """Feature 16 — `message_bits_ratio`: kích thước gói so với codec chuẩn.

    ⚠️ **LỰA CHỌN KỸ THUẬT.** Bảng 2 ghi "normalized ... bits", Bảng 3 khoá
    payload ở **208 bit** (203 bit trường dữ liệu, đệm cho tròn byte thành
    26 byte). Bản thảo không nói chuẩn hoá theo cái gì.

    Chọn chuẩn hoá theo **chính payload của codec chuẩn** (208 bit), nên:

    - Trong toàn bộ thí nghiệm chính, giá trị luôn đúng bằng **1,0**.
    - Trong **ablation codec** ở mục 5.4 bản thảo (*"compares quantized and
      floating-point object states"*), bản dấu phẩy động sẽ cho tỉ số > 1 và
      feature này mới thực sự mang thông tin.

    Đó chính là nơi duy nhất bản thảo cho phép kích thước gói thay đổi, nên
    đây là cách chuẩn hoá khiến feature có nghĩa đúng ở chỗ cần.

    **Không theo bản tham chiếu `src/rba_v2u`** (`experiment.py:79` dùng
    `codec.payload_bits / 1200.0`): số 1200 không xuất hiện ở đâu trong bản
    thảo và không có lời giải thích nào trong mã nguồn, nên không thể tái
    lập được lý do chọn nó. Hai cách chỉ khác nhau một **hằng số nhân**, mà
    Random Forest chia theo ngưỡng nên bất biến với phép co giãn — kết quả
    mô hình không đổi, chỉ khác ở chỗ cách của ta giải thích được.

    Tham số:
        payload_bits: Số bit của gói tin thực tế. Mặc định
            `PACKET_TOTAL_BITS` = 208 (codec chuẩn của bản thảo).

    Trả về:
        Tỉ số bit so với codec chuẩn. Bằng 1,0 với codec mặc định.

    Ngoại lệ:
        ValueError: nếu `payload_bits` không dương.
    """
    if payload_bits <= 0:
        raise ValueError(f"payload_bits phải dương, nhận {payload_bits}.")
    return float(payload_bits) / float(PACKET_TOTAL_BITS)
