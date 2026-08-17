"""run_signature.py — Khoá protocol TRƯỚC khi build bảng candidate.

Thuộc: Nhóm 6, WI-6.0 (work_breakdown.md).
Tương ứng mốc CP3 trong hướng dẫn tối ưu tài nguyên (nhưng tự viết, không
phụ thuộc `tools/build_protocol_tables.py`).

Vai trò:
    Hai việc, đều phải làm **trước** vòng lặp tốn thời gian của WI-6.1 chứ
    không phải sau:

    1. **Chặn rò rỉ giữa các split.** Một sequence xuất hiện ở hai vai trò
       khác nhau sẽ khiến Random Forest được hiệu chỉnh ngưỡng trên chính
       dữ liệu nó đã fit — bản thảo mục 4.2 nói dứt khoát *"No test
       candidate is used for fitting or threshold selection"*, và mục 5.1
       nhấn mạnh *"Individual frames are never randomly split because
       adjacent frames share objects and tracker state"*. Phát hiện sau khi
       build xong thì đã tốn cả lượt chạy, mà tệ hơn là dễ bị bỏ qua.

    2. **Chữ ký để resume an toàn.** Bảng candidate mất hàng chục phút để
       dựng. Nhưng resume mù là nguy hiểm hơn cả không resume: nếu ai đó
       sửa `PROCESS_NOISE_ACCEL_STD` rồi chạy lại, một bảng cũ vẫn còn đó sẽ
       được dùng tiếp mà **không có dấu hiệu gì**, và mọi kết quả sau đó mô
       tả một cấu hình không còn tồn tại. Chữ ký biến lỗi thầm lặng đó thành
       một quyết định tường minh: khớp thì resume, khác thì build lại **toàn
       bộ**, không bao giờ trộn bảng cũ với tham số mới.

Chữ ký gồm những gì:
    Nội dung `sequence_manifest.csv` (ai vào vai trò nào) + **toàn bộ** hằng
    số đã khoá ảnh hưởng tới giá trị từng ô trong bảng. Cố ý liệt kê tường
    minh thay vì quét tự động `dir(constants)`: quét tự động sẽ lặng lẽ bỏ
    sót hằng số mới thêm, còn danh sách tường minh thì khi thêm hằng số mà
    quên cập nhật, `test_run_signature.py` sẽ đỏ.

Phụ thuộc module nội bộ:
    main_code.core.{constants, paths, schema}, main_code.data.sequence_manifest.

Ràng buộc dữ liệu:
    Đọc `work/sequence_manifest.csv`, ghi `work/run_signature.json`.

Tác dụng phụ:
    Ghi một file JSON nhỏ.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from main_code.core import constants
from main_code.core.paths import WORK_DIR
from main_code.core.schema import UTILITY_TRAINING_SPLITS, VALID_SPLITS
from main_code.data.sequence_manifest import load_sequence_manifest

SIGNATURE_FILENAME = "run_signature.json"

THAM_SO_ANH_HUONG_BANG: tuple[str, ...] = (
    # Bộ bám (Nhóm 2) — quyết định P và vị trí track, tức feature 1-5, 7, 8.
    "FRAME_DT_SECONDS",
    "PROCESS_NOISE_ACCEL_STD",
    "INITIAL_POSITION_STD",
    "INITIAL_VELOCITY_STD",
    "TRACK_MAX_MISSED_FRAMES",
    "NEVER_RECEIVED_EXTERNAL_UPDATE",
    "VEHICLE_ASSOCIATION_GATE_METERS",
    "UAV_ASSOCIATION_GATE_METERS",
    "GEOMETRIC_ASSOCIATION_GATE_METERS",
    "VELOCITY_DIFFERENCE_FRAMES",
    # Đo lường (Nhóm 2) — feature 9, 10 và R của mọi cập nhật.
    "SENDER_POSITION_SIGMA_FLOOR",
    "SENDER_POSITION_SIGMA_SCALE",
    "SENDER_VELOCITY_SIGMA_FLOOR",
    # Đặc trưng (Nhóm 3).
    "INNOVATION_NORM_BOUND",
    "NIS_BOUND",
    "PACKET_TOTAL_BITS",
    # Kênh (Nhóm 5) — feature 13-16.
    "DEFAULT_SNR_DB",
    "DEFAULT_PACKET_LOSS",
    "DEFAULT_DELAY_MS",
    "CHANNEL_DEADLINE_MS",
    # Nhãn (Nhóm 4).
    "OFFLINE_GT_MATCH_GATE_METERS",
    "MISS_PENALTY_METERS",
    "BENEFICIAL_THRESHOLD_METERS",
    # Chia vai trò (Nhóm 1).
    "UTILITY_TRAIN_SEQUENCE_COUNT",
    "UTILITY_CALIBRATION_SEQUENCE_COUNT",
    "EXPERIMENT_SEED",
)
"""Danh sách hằng số mà **giá trị của bảng candidate phụ thuộc vào**.

KHÔNG gồm những thứ không ảnh hưởng tới từng ô: `RF_*` (thuộc Nhóm 7, đổi
mô hình không cần dựng lại bảng), `THRESHOLD_QUANTILE` (chọn ngưỡng sau khi
đã có bảng), `GT_RANGE_*` (đã cố định trong cache detector từ WI-1.1),
`CHANNEL_*_SWEEP` (chỉ dùng ở WI-10.3, ngoài bảng huấn luyện)."""


@dataclass(frozen=True)
class ChuKyLanChay:
    """Chữ ký một lần chạy build bảng candidate.

    Ràng buộc:
        Bất biến. Hai lần chạy có cùng `digest` thì bảo đảm cùng manifest
        **và** cùng toàn bộ tham số trong `THAM_SO_ANH_HUONG_BANG`.
    """

    digest: str
    """SHA-256 rút gọn 16 ký tự của (manifest + tham số)."""

    manifest_digest: str
    """SHA-256 riêng của manifest — tách ra để chẩn đoán được là đổi dữ liệu
    hay đổi tham số khi chữ ký tổng không khớp."""

    tham_so: dict[str, float | int | str]
    """Giá trị từng tham số tại thời điểm chạy, ghi thẳng vào JSON để đọc
    được bằng mắt mà không cần chạy lại code."""


def kiem_tra_khong_ro_ri_split(manifest=None) -> dict[str, int]:
    """Chặn một sequence xuất hiện ở nhiều vai trò split (WI-6.0 bước 1).

    Tham số:
        manifest: Bảng manifest. None thì tự đọc từ `work/`.

    Trả về:
        Số sequence theo từng vai trò, ví dụ
        `{"utility_train": 17, "utility_calibration": 8, "val_eval": 9}`.

    Ngoại lệ:
        ValueError: nếu có sequence trùng ở hai vai trò, hoặc có vai trò lạ
            không thuộc `VALID_SPLITS`, hoặc có `sequence_id` trùng lặp.
    """
    if manifest is None:
        manifest = load_sequence_manifest()

    vai_tro_la = set(manifest["role"].unique()) - set(VALID_SPLITS)
    if vai_tro_la:
        raise ValueError(f"Manifest có vai trò không hợp lệ: {sorted(vai_tro_la)}.")

    trung_lap = manifest["sequence_id"][manifest["sequence_id"].duplicated()].tolist()
    if trung_lap:
        raise ValueError(
            "Sequence xuất hiện nhiều lần trong manifest — rò rỉ giữa các "
            f"split: {sorted(set(trung_lap))}."
        )

    return {
        str(vai_tro): int(so_luong)
        for vai_tro, so_luong in manifest["role"].value_counts().items()
    }


def _bam(noi_dung: str) -> str:
    """Băm một chuỗi bằng SHA-256, trả về 16 ký tự hex đầu."""
    return hashlib.sha256(noi_dung.encode("utf-8")).hexdigest()[:16]


def tinh_chu_ky(manifest=None) -> ChuKyLanChay:
    """Tính chữ ký của cấu hình hiện tại (WI-6.0 bước 2).

    Tham số:
        manifest: Bảng manifest. None thì tự đọc từ `work/`.

    Trả về:
        `ChuKyLanChay`.

    Ngoại lệ:
        ValueError: nếu manifest có rò rỉ split (kiểm tra luôn ở đây, để
            không thể tính được chữ ký của một cấu hình đã hỏng).
    """
    if manifest is None:
        manifest = load_sequence_manifest()
    kiem_tra_khong_ro_ri_split(manifest)

    # Sắp xếp để thứ tự dòng trong file không làm đổi chữ ký.
    cot = ["sequence_id", "role"]
    manifest_txt = (
        manifest[cot].sort_values(cot, kind="stable").to_csv(index=False, sep=",")
    )
    manifest_digest = _bam(manifest_txt)

    tham_so: dict[str, float | int | str] = {}
    for ten in THAM_SO_ANH_HUONG_BANG:
        gia_tri = getattr(constants, ten)
        tham_so[ten] = (
            gia_tri if isinstance(gia_tri, (int, float, str)) else str(gia_tri)
        )

    tham_so_txt = json.dumps(tham_so, sort_keys=True, ensure_ascii=False)
    return ChuKyLanChay(
        digest=_bam(manifest_digest + "|" + tham_so_txt),
        manifest_digest=manifest_digest,
        tham_so=tham_so,
    )


def ghi_chu_ky(chu_ky: ChuKyLanChay, thu_muc: Path | None = None) -> Path:
    """Ghi chữ ký ra `run_signature.json`.

    Tham số:
        chu_ky: Chữ ký cần ghi.
        thu_muc: Thư mục đích. Mặc định `work/`.

    Trả về:
        Đường dẫn file đã ghi.

    Tác dụng phụ:
        Ghi đĩa kiểu nguyên tử (ghi tạm rồi đổi tên), để một lần chạy bị
        ngắt giữa chừng không để lại file JSON hỏng mà lần sau vẫn đọc được.
    """
    thu_muc = thu_muc if thu_muc is not None else WORK_DIR
    thu_muc.mkdir(parents=True, exist_ok=True)
    duong_dan = thu_muc / SIGNATURE_FILENAME

    noi_dung = {
        "digest": chu_ky.digest,
        "manifest_digest": chu_ky.manifest_digest,
        "tham_so": chu_ky.tham_so,
    }
    tam = duong_dan.with_suffix(".json.tmp")
    tam.write_text(
        json.dumps(noi_dung, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    tam.replace(duong_dan)
    return duong_dan


def doc_chu_ky(thu_muc: Path | None = None) -> ChuKyLanChay | None:
    """Đọc chữ ký đã ghi lần trước.

    Tham số:
        thu_muc: Thư mục chứa. Mặc định `work/`.

    Trả về:
        `ChuKyLanChay` đã lưu, hoặc None nếu chưa từng chạy.
    """
    thu_muc = thu_muc if thu_muc is not None else WORK_DIR
    duong_dan = thu_muc / SIGNATURE_FILENAME
    if not duong_dan.is_file():
        return None

    noi_dung = json.loads(duong_dan.read_text(encoding="utf-8"))
    return ChuKyLanChay(
        digest=str(noi_dung["digest"]),
        manifest_digest=str(noi_dung["manifest_digest"]),
        tham_so=dict(noi_dung["tham_so"]),
    )


def co_the_resume(chu_ky_hien_tai: ChuKyLanChay, thu_muc: Path | None = None) -> bool:
    """Quyết định có được dùng lại bảng candidate cũ không (WI-6.0 bước 3).

    Tham số:
        chu_ky_hien_tai: Chữ ký của cấu hình đang chạy.
        thu_muc: Thư mục chứa chữ ký cũ. Mặc định `work/`.

    Trả về:
        True **chỉ khi** chữ ký cũ tồn tại và trùng khít. Mọi khác biệt —
        dù chỉ một hằng số — đều trả về False, tức phải build lại toàn bộ.
        Cố ý không có chế độ "build bù phần thiếu": trộn bảng cũ với tham số
        mới tạo ra một tập dữ liệu không ứng với bất kỳ cấu hình nào.
    """
    cu = doc_chu_ky(thu_muc)
    return cu is not None and cu.digest == chu_ky_hien_tai.digest


def khoa_protocol(thu_muc: Path | None = None) -> tuple[ChuKyLanChay, bool]:
    """Chạy trọn WI-6.0: kiểm rò rỉ, tính chữ ký, quyết định resume, ghi file.

    Tham số:
        thu_muc: Thư mục làm việc. Mặc định `work/`.

    Trả về:
        Cặp `(chữ_ký, resume_được)`.

    Tác dụng phụ:
        Ghi `run_signature.json`. Ghi **sau** khi đã quyết định resume, để
        lần chạy này không tự làm chữ ký của chính nó khớp trước khi kịp so.
    """
    chu_ky = tinh_chu_ky()
    resume = co_the_resume(chu_ky, thu_muc)
    ghi_chu_ky(chu_ky, thu_muc)
    return chu_ky, resume


def kiem_tra_split_hop_le_de_tinh_nhan(role: str) -> bool:
    """Trả lời: vai trò này có được phép tính nhãn utility không?

    Đây là **điểm canh giữ ranh buộc G0 ở tầng orchestration**. Bản thảo mục
    4.2 nói nhãn chỉ được tính *"during utility-model construction only"*,
    và feature_plan.md mục 6.4 giới hạn cụ thể vào hai vai trò.

    Tham số:
        role: Vai trò split của sequence.

    Trả về:
        True nếu thuộc `UTILITY_TRAINING_SPLITS`.
    """
    return role in UTILITY_TRAINING_SPLITS
