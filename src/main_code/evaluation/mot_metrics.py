"""mot_metrics.py — MOTA/MOTP/IDS/MT/ML theo quy ước CLEAR-MOT.

Thuộc: Nhóm 9, WI-9.3 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 5.5 và Bảng 6.

Vai trò:
    Bộ chỉ số bám **có tính đến định danh theo thời gian**, khác hẳn bộ chẩn
    đoán ở `tracking_metrics.py` (chỉ ghép từng frame rời rạc). Một bộ bám
    có thể có recall cao mà vẫn tệ nếu nó liên tục đổi ID cho cùng một vật
    thể — chỉ MOTA mới bắt được điều đó, qua thành phần **ID switch**.

⚠️ **PHẠM VI VÀ CÁCH ĐỌC AMOTA Ở ĐÂY — đọc trước khi trích số:**

    Module cài **AMOTA, AMOTP, sAMOTA** bằng **cài đặt riêng của dự án theo
    quy ước AB3DMOT** (bản thảo trích [12] Weng et al., IROS 2020). Đây
    **KHÔNG phải** evaluator chính thức của V2U4Real — đã xác nhận evaluator
    đó không có trong repo (`opencood/utils/eval_utils.py` chỉ có AP/mAP cho
    detection). Mọi con số phải được trích kèm câu này.

    **Công thức dùng, ghi tường minh để kiểm chứng được:**

        Với mỗi ngưỡng recall r trong `NGUONG_RECALL`:
            - Chọn ngưỡng điểm tin cậy nhỏ nhất sao cho recall đạt >= r
              (lọc bỏ track có điểm thấp hơn).
            - MOTAR_r = max(0, 1 − (FN_r + FP_r + IDS_r − (1−r)·N_gt) / (r·N_gt))
            - MOTA_r  = 1 − (FN_r + FP_r + IDS_r) / N_gt
            - MOTP_r  = khoảng cách trung bình của các cặp đã ghép

        AMOTA  = trung bình MOTA_r
        sAMOTA = trung bình MOTAR_r   (dạng đã chuẩn hoá theo recall)
        AMOTP  = trung bình MOTP_r

    ⚠️ **Điểm còn chưa chắc chắn, phải nói rõ:** chưa đối chiếu được trực
    tiếp với mã nguồn AB3DMOT, nên **cách phân vai giữa `AMOTA` và `sAMOTA`
    có thể ngược** so với bản gốc (một số bản định nghĩa AMOTA chính là
    trung bình của MOTAR). Cả hai đại lượng đều được xuất ra kèm công thức,
    nên người đọc kiểm lại được. **Không** so con số này với bảng trong
    `V2U4Real/README.md` khi chưa xác nhận cùng quy ước ghép nối (họ dùng
    IoU 3D, ta dùng khoảng cách tâm 5 m theo bản thảo mục 5.5).

**Điểm xếp hạng track lấy từ đâu:** điểm tin cậy của **quan sát gần nhất đã
cập nhật track đó** (WI-8.3 ghi vào cột `confidence`). Đây đúng cách AB3DMOT
làm — track mang theo điểm của detection đã ghép — chứ không phải một đại
lượng tự chế.

**Vì sao phép quét này quan trọng, không chỉ để đủ cột:** MOTA ở một ngưỡng
duy nhất của ta ra **âm** (−0,14 tới −0,23) vì precision chỉ ~0,43. Quét
ngưỡng điểm tin cậy cho thấy hệ thống hoạt động ra sao ở các điểm vận hành
khác, thay vì chỉ ở điểm "giữ mọi track" vốn là điểm tệ nhất về false
positive.

Công thức (quy ước CLEAR-MOT, Bernardin & Stiefelhagen 2008):

    MOTA = 1 − (FN + FP + IDS) / N_gt
    MOTP = trung bình khoảng cách của các cặp đã ghép
    MT   = tỉ lệ quỹ đạo GT được bám >= 80% số frame nó xuất hiện
    ML   = tỉ lệ quỹ đạo GT được bám <= 20%

    MOTA **có thể âm** khi FP nhiều hơn số GT — đó là hành vi đúng của công
    thức, không phải lỗi cần kẹp về 0.

Phụ thuộc module nội bộ:
    main_code.core.paths, main_code.evaluation.tracking_metrics.

Ràng buộc dữ liệu:
    Đọc quỹ đạo và ground truth; ghi `work/mot_metrics.parquet`.

Tác dụng phụ:
    Đọc đĩa, ghi Parquet.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from main_code.core.paths import WORK_DIR
from main_code.evaluation.tracking_metrics import (
    EVALUATION_SOURCE,
    GT_MATCH_GATE_METERS,
    ghep_track_voi_gt,
)

logger = logging.getLogger(__name__)

MOT_FILENAME = "mot_metrics.parquet"

NGUONG_MOSTLY_TRACKED = 0.8
"""Tỉ lệ frame tối thiểu để một quỹ đạo GT được coi là "mostly tracked"."""

NGUONG_MOSTLY_LOST = 0.2
"""Tỉ lệ frame tối đa để một quỹ đạo GT bị coi là "mostly lost"."""

SO_NGUONG_CONF_QUET: int = 100
"""Số ngưỡng điểm tin cậy đem thử, lấy theo lưới **phân vị** của chính dữ liệu.

⚠️ **Đây là sửa một vấn đề độ phức tạp có thật, không phải cắt bớt cho
nhanh.** Bản cài đầu duyệt **mọi mức confidence phân biệt** — đo được
4.480-5.155 mức mỗi chính sách, nhân 9 sequence là ~46.000 lượt đánh giá
toàn sequence cho MỖI chính sách, tức nhiều giờ cho cả bảng. Không dùng
được.

Chỉ cần đủ độ phân giải để chạm 40 điểm recall, nên 100 ngưỡng lấy theo
phân vị là thừa: trung bình mỗi điểm recall có 2,5 ngưỡng để chọn. Chi phí
giảm ~50 lần."""

NGUONG_RECALL: tuple[float, ...] = tuple(round(0.025 * k, 3) for k in range(1, 41))
"""40 điểm recall đều nhau trong (0, 1], theo đúng số điểm AB3DMOT dùng.

**LỰA CHỌN KỸ THUẬT** ở chỗ số điểm: bản thảo không nêu, 40 là con số quy
ước của AB3DMOT."""


@dataclass(frozen=True)
class ChiSoMOT:
    """Chỉ số CLEAR-MOT của MỘT chính sách trên MỘT sequence.

    Ràng buộc:
        Bất biến. `mota` có thể âm — xem docstring module.
    """

    sequence_id: str
    policy: str
    n_gt: int
    fn: int
    fp: int
    ids: int
    tong_khoang_cach: float
    so_ghep: int
    mostly_tracked: int
    mostly_lost: int
    so_quy_dao_gt: int

    @property
    def mota(self) -> float:
        """`MOTA = 1 − (FN + FP + IDS) / N_gt`."""
        if not self.n_gt:
            return float("nan")
        return 1.0 - (self.fn + self.fp + self.ids) / self.n_gt

    @property
    def motp(self) -> float:
        """Khoảng cách trung bình của các cặp đã ghép (m). Càng nhỏ càng tốt."""
        if not self.so_ghep:
            return float("nan")
        return self.tong_khoang_cach / self.so_ghep

    @property
    def mt(self) -> float:
        """Tỉ lệ quỹ đạo GT thuộc nhóm "mostly tracked"."""
        if not self.so_quy_dao_gt:
            return float("nan")
        return self.mostly_tracked / self.so_quy_dao_gt

    @property
    def ml(self) -> float:
        """Tỉ lệ quỹ đạo GT thuộc nhóm "mostly lost"."""
        if not self.so_quy_dao_gt:
            return float("nan")
        return self.mostly_lost / self.so_quy_dao_gt


def do_mot_sequence_mot(
    quy_dao: pd.DataFrame,
    gt: pd.DataFrame,
    sequence_id: str,
    policy: str,
    gate_metres: float = GT_MATCH_GATE_METERS,
) -> ChiSoMOT:
    """Tính CLEAR-MOT cho một cặp (sequence, chính sách).

    ID switch đếm theo đúng định nghĩa CLEAR-MOT: một object GT bị tính một
    IDS khi nó được ghép với **track khác** so với lần ghép gần nhất trước
    đó. Chỉ so với lần ghép *gần nhất*, không so với lần đầu — nhờ vậy một
    object mất dấu rồi được bắt lại bởi track cũ **không** bị tính là switch.

    Tham số:
        quy_dao: Quỹ đạo đã lọc theo `(sequence_id, policy)`.
        gt: Ground truth đã lọc theo `sequence_id`, cần có cột `object_id`.
        sequence_id: Tên sequence.
        policy: Tên chính sách.
        gate_metres: Bán kính ghép. Mặc định 5 m (bản thảo mục 5.5).

    Trả về:
        `ChiSoMOT`.
    """
    track_theo_frame = {int(f): sub for f, sub in quy_dao.groupby("frame_id")}
    gt_theo_frame = {int(f): sub for f, sub in gt.groupby("frame_id")}

    n_gt = fn = fp = ids = so_ghep = 0
    tong_khoang_cach = 0.0

    # object_id -> track_id của lần ghép gần nhất
    ghep_gan_nhat: dict[str, int] = {}
    # object_id -> [số frame xuất hiện, số frame được bám]
    thong_ke_quy_dao: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for frame_id in sorted(set(track_theo_frame) | set(gt_theo_frame)):
        t = track_theo_frame.get(frame_id)
        g = gt_theo_frame.get(frame_id)

        p_track = (
            t[["x", "y"]].to_numpy(dtype=np.float64)
            if t is not None
            else np.zeros((0, 2))
        )
        p_gt = (
            g[["x", "y"]].to_numpy(dtype=np.float64)
            if g is not None
            else np.zeros((0, 2))
        )
        id_track = t["track_id"].to_numpy() if t is not None else np.zeros(0, dtype=int)
        id_gt = (
            g["object_id"].to_numpy() if g is not None else np.zeros(0, dtype=object)
        )

        n_gt += len(p_gt)
        for oid in id_gt:
            thong_ke_quy_dao[str(oid)][0] += 1

        cap = ghep_track_voi_gt(p_track, p_gt, gate_metres)
        so_ghep += len(cap)
        fn += len(p_gt) - len(cap)
        fp += len(p_track) - len(cap)

        for i_track, i_gt, d in cap:
            tong_khoang_cach += d
            oid = str(id_gt[i_gt])
            tid = int(id_track[i_track])
            thong_ke_quy_dao[oid][1] += 1
            if oid in ghep_gan_nhat and ghep_gan_nhat[oid] != tid:
                ids += 1
            ghep_gan_nhat[oid] = tid

    mostly_tracked = sum(
        1
        for xuat_hien, duoc_bam in thong_ke_quy_dao.values()
        if xuat_hien and duoc_bam / xuat_hien >= NGUONG_MOSTLY_TRACKED
    )
    mostly_lost = sum(
        1
        for xuat_hien, duoc_bam in thong_ke_quy_dao.values()
        if xuat_hien and duoc_bam / xuat_hien <= NGUONG_MOSTLY_LOST
    )

    return ChiSoMOT(
        sequence_id=sequence_id,
        policy=policy,
        n_gt=n_gt,
        fn=fn,
        fp=fp,
        ids=ids,
        tong_khoang_cach=tong_khoang_cach,
        so_ghep=so_ghep,
        mostly_tracked=mostly_tracked,
        mostly_lost=mostly_lost,
        so_quy_dao_gt=len(thong_ke_quy_dao),
    )


def do_toan_bo_mot(
    quy_dao: pd.DataFrame | None = None,
    gt: pd.DataFrame | None = None,
    ghi_dia: bool = True,
) -> pd.DataFrame:
    """Tính CLEAR-MOT cho mọi (sequence, chính sách).

    Tham số:
        quy_dao: Quỹ đạo (WI-8.3). None thì tự đọc.
        gt: Ground truth. None thì tự đọc và lọc `val_eval`.
        ghi_dia: Có ghi Parquet không.

    Trả về:
        Bảng chỉ số theo từng `(sequence_id, policy)`.
    """
    if quy_dao is None:
        from main_code.policy.replay import load_policy_tracks

        quy_dao = load_policy_tracks()
    if gt is None:
        from main_code.data.gt_extractor import load_ground_truth

        gt = load_ground_truth(role="val_eval")

    cac_dong: list[dict] = []
    for sequence_id in sorted(quy_dao["sequence_id"].unique()):
        gt_seq = gt[gt["sequence_id"] == sequence_id]
        qd_seq = quy_dao[quy_dao["sequence_id"] == sequence_id]
        for policy in qd_seq["policy"].unique():
            c = do_mot_sequence_mot(
                qd_seq[qd_seq["policy"] == policy], gt_seq, sequence_id, policy
            )
            cac_dong.append(
                {
                    "evaluation_source": EVALUATION_SOURCE,
                    "sequence_id": c.sequence_id,
                    "policy": c.policy,
                    "n_gt": c.n_gt,
                    "fn": c.fn,
                    "fp": c.fp,
                    "ids": c.ids,
                    "so_ghep": c.so_ghep,
                    "tong_khoang_cach": c.tong_khoang_cach,
                    "mostly_tracked": c.mostly_tracked,
                    "mostly_lost": c.mostly_lost,
                    "so_quy_dao_gt": c.so_quy_dao_gt,
                    "mota": c.mota,
                    "motp": c.motp,
                    "mt": c.mt,
                    "ml": c.ml,
                }
            )

    bang = pd.DataFrame(cac_dong)
    if ghi_dia:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        bang.to_parquet(WORK_DIR / MOT_FILENAME, index=False)
        logger.info("Đã ghi %d dòng chỉ số MOT.", len(bang))
    return bang


def gop_mot_theo_policy(bang: pd.DataFrame) -> pd.DataFrame:
    """Gộp CLEAR-MOT theo chính sách, cộng dồn đếm chứ KHÔNG trung bình tỉ lệ.

    Lý do giống `tracking_metrics.gop_theo_policy`: trung bình `MOTA` của 9
    sequence cho mỗi sequence trọng số bằng nhau bất kể số object, dễ tạo
    nghịch lý Simpson. Ở đây cộng `FN`, `FP`, `IDS`, `N_gt` rồi mới chia.

    Tham số:
        bang: Kết quả `do_toan_bo_mot`.

    Trả về:
        Một dòng cho mỗi chính sách.
    """
    cac_dong = []
    for policy in bang["policy"].unique():
        p = bang[bang["policy"] == policy]
        n_gt = int(p["n_gt"].sum())
        fn, fp, ids = int(p["fn"].sum()), int(p["fp"].sum()), int(p["ids"].sum())
        so_ghep = int(p["so_ghep"].sum())
        so_qd = int(p["so_quy_dao_gt"].sum())
        cac_dong.append(
            {
                "policy": policy,
                "n_gt": n_gt,
                "fn": fn,
                "fp": fp,
                "ids": ids,
                "mota": 1.0 - (fn + fp + ids) / n_gt if n_gt else float("nan"),
                "motp": (
                    float(p["tong_khoang_cach"].sum()) / so_ghep
                    if so_ghep
                    else float("nan")
                ),
                "mt": int(p["mostly_tracked"].sum()) / so_qd if so_qd else float("nan"),
                "ml": int(p["mostly_lost"].sum()) / so_qd if so_qd else float("nan"),
            }
        )
    return pd.DataFrame(cac_dong)


def load_mot_metrics(path: Path | None = None) -> pd.DataFrame:
    """Đọc lại bảng CLEAR-MOT đã tính.

    Tham số:
        path: Đường dẫn Parquet. None = `work/mot_metrics.parquet`.

    Trả về:
        Bảng chỉ số MOT.

    Ngoại lệ:
        FileNotFoundError: nếu chưa tính.
    """
    duong_dan = path if path is not None else WORK_DIR / MOT_FILENAME
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có chỉ số MOT tại {duong_dan}. "
            "Chạy `python -m main_code.evaluation.mot_metrics` trước."
        )
    return pd.read_parquet(duong_dan)


def main() -> None:
    """Điểm vào dòng lệnh cho WI-9.3 (phần cài được)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    gop = gop_mot_theo_policy(do_toan_bo_mot())
    print(f"\nNguồn đánh giá: {EVALUATION_SOURCE}")
    print("AMOTA/AMOTP/sAMOTA: PENDING (xem docstring module)\n")
    print(gop.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()


def _luoi_nguong_conf(
    confidence: np.ndarray, so_nguong: int = SO_NGUONG_CONF_QUET
) -> list[float]:
    """Lưới ngưỡng điểm tin cậy để quét, sắp giảm dần.

    Lấy theo **phân vị của chính dữ liệu** chứ không chia đều trên [0, 1]:
    điểm tin cậy của detector tập trung hẹp (đo được: min 0,200, trung vị
    0,259, max 0,710), nên lưới đều sẽ dồn phần lớn ngưỡng vào vùng rỗng và
    bỏ sót vùng dày.

    Tham số:
        confidence: Mọi điểm tin cậy trong quỹ đạo.
        so_nguong: Số ngưỡng tối đa.

    Trả về:
        Danh sách ngưỡng **giảm dần** (ngưỡng cao trước = giữ ít track
        trước = recall thấp trước).
    """
    if confidence.size == 0:
        return []
    phan_vi = np.linspace(0.0, 100.0, so_nguong)
    return sorted(set(np.percentile(confidence, phan_vi).tolist()), reverse=True)


def _dem_theo_nguong_conf(
    quy_dao: pd.DataFrame,
    gt: pd.DataFrame,
    nguong_conf: float,
    gate_metres: float = GT_MATCH_GATE_METERS,
) -> tuple[int, int, int, int, int, float]:
    """Đếm FN/FP/IDS/ghép sau khi LỌC track theo ngưỡng điểm tin cậy.

    Tham số:
        quy_dao: Quỹ đạo của một `(sequence, policy)`, có cột `confidence`.
        gt: Ground truth cùng sequence.
        nguong_conf: Chỉ giữ track có `confidence >= nguong_conf`.
        gate_metres: Bán kính ghép.

    Trả về:
        `(n_gt, fn, fp, ids, so_ghep, tong_khoang_cach)`.
    """
    loc = quy_dao[quy_dao["confidence"] >= nguong_conf]
    c = do_mot_sequence_mot(loc, gt, "", "", gate_metres)
    return c.n_gt, c.fn, c.fp, c.ids, c.so_ghep, c.tong_khoang_cach


def quet_nguong_recall(
    quy_dao: pd.DataFrame,
    gt: pd.DataFrame,
    nguong_recall: tuple[float, ...] = NGUONG_RECALL,
    gate_metres: float = GT_MATCH_GATE_METERS,
) -> dict[str, float]:
    """Tính AMOTA / sAMOTA / AMOTP bằng cách quét ngưỡng điểm tin cậy.

    Với mỗi ngưỡng recall `r`, tìm ngưỡng điểm tin cậy **cao nhất** mà vẫn
    đạt recall >= `r` — tức điểm vận hành tiết kiệm nhất còn thoả yêu cầu
    recall đó. Nếu ngay cả khi giữ toàn bộ track mà recall vẫn không đạt
    `r`, điểm recall đó **bị bỏ qua** (không tính là 0), vì hệ thống đơn
    giản không vận hành được ở đó.

    Công thức đầy đủ ghi trong docstring module.

    Tham số:
        quy_dao: Quỹ đạo một `(sequence, policy)`, cần cột `confidence`.
        gt: Ground truth cùng sequence.
        nguong_recall: Dãy điểm recall.
        gate_metres: Bán kính ghép.

    Trả về:
        Dict gồm `amota`, `samota`, `amotp`, `so_diem_dat_duoc` (bao nhiêu
        điểm recall thực sự đạt được trên tổng số điểm quét).
    """
    if quy_dao.empty or gt.empty:
        return {
            "amota": float("nan"),
            "samota": float("nan"),
            "amotp": float("nan"),
            "so_diem_dat_duoc": 0,
        }

    # Đi từ ngưỡng CAO xuống THẤP: recall tăng dần khi giữ thêm track.
    bang_theo_nguong = [
        (float(c), *_dem_theo_nguong_conf(quy_dao, gt, float(c), gate_metres))
        for c in _luoi_nguong_conf(quy_dao["confidence"].to_numpy(dtype=np.float64))
    ]

    mota_r: list[float] = []
    motar_r: list[float] = []
    motp_r: list[float] = []

    for r in nguong_recall:
        chon = None
        for conf, n_gt, fn, fp, ids, so_ghep, tong_kc in bang_theo_nguong:
            if n_gt and so_ghep / n_gt >= r:
                chon = (conf, n_gt, fn, fp, ids, so_ghep, tong_kc)
                break
        if chon is None:
            continue  # không đạt được mức recall này

        _, n_gt, fn, fp, ids, so_ghep, tong_kc = chon
        loi = fn + fp + ids
        mota_r.append(1.0 - loi / n_gt)
        # Kẹp vào [0, 1]. Số hạng `(1-r)*n_gt` là phần FN **dự kiến** ở mức
        # recall r. AB3DMOT chọn ngưỡng đạt recall ĐÚNG BẰNG r nên FN khớp
        # số hạng đó và MOTAR tự nhiên <= 1. Ta chọn ngưỡng đạt recall **>= r**
        # (không nội suy), nên khi recall thực vượt r thì FN nhỏ hơn dự kiến
        # và công thức trả về > 1 — với bám hoàn hảo ở r = 0,025 sẽ ra 40.
        # Kẹp trần là cách sửa trung thực: MOTAR là điểm chuẩn hoá trong
        # [0, 1], không phải đại lượng được phép vượt 1.
        motar_r.append(min(1.0, max(0.0, 1.0 - (loi - (1.0 - r) * n_gt) / (r * n_gt))))
        motp_r.append(tong_kc / so_ghep if so_ghep else float("nan"))

    if not mota_r:
        return {
            "amota": float("nan"),
            "samota": float("nan"),
            "amotp": float("nan"),
            "so_diem_dat_duoc": 0,
        }

    return {
        "amota": float(np.mean(mota_r)),
        "samota": float(np.mean(motar_r)),
        "amotp": float(np.nanmean(motp_r)),
        "so_diem_dat_duoc": len(mota_r),
    }


def quet_nguong_recall_gop(
    quy_dao: pd.DataFrame,
    gt: pd.DataFrame,
    nguong_recall: tuple[float, ...] = NGUONG_RECALL,
    gate_metres: float = GT_MATCH_GATE_METERS,
) -> dict[str, float]:
    """Như `quet_nguong_recall` nhưng GỘP nhiều sequence trước khi tính.

    ⚠️ Gộp bằng cách **cộng dồn đếm ở từng ngưỡng** rồi mới tính tỉ lệ —
    không phải tính AMOTA riêng từng sequence rồi lấy trung bình. Cùng lý do
    Simpson đã áp cho `recall` và `bit_per_s`: sequence có 180 frame và
    sequence có 1.100 frame không được cùng trọng số.

    Tham số:
        quy_dao: Quỹ đạo của MỘT chính sách, gồm nhiều sequence.
        gt: Ground truth của các sequence tương ứng.
        nguong_recall: Dãy điểm recall.
        gate_metres: Bán kính ghép.

    Trả về:
        Dict `amota`, `samota`, `amotp`, `so_diem_dat_duoc`.
    """
    cac_sequence = sorted(quy_dao["sequence_id"].unique())
    cac_muc_conf = _luoi_nguong_conf(quy_dao["confidence"].to_numpy(dtype=np.float64))

    # conf -> tổng (n_gt, fn, fp, ids, so_ghep, tong_kc) trên mọi sequence.
    tong_theo_conf: list[tuple[float, int, int, int, int, int, float]] = []
    for conf in cac_muc_conf:
        n_gt = fn = fp = ids = so_ghep = 0
        tong_kc = 0.0
        for sid in cac_sequence:
            a, b, c, d, e, f = _dem_theo_nguong_conf(
                quy_dao[quy_dao["sequence_id"] == sid],
                gt[gt["sequence_id"] == sid],
                float(conf),
                gate_metres,
            )
            n_gt, fn, fp, ids, so_ghep = n_gt + a, fn + b, fp + c, ids + d, so_ghep + e
            tong_kc += f
        tong_theo_conf.append((float(conf), n_gt, fn, fp, ids, so_ghep, tong_kc))

    mota_r: list[float] = []
    motar_r: list[float] = []
    motp_r: list[float] = []

    for r in nguong_recall:
        chon = next(
            (t for t in tong_theo_conf if t[1] and t[5] / t[1] >= r),
            None,
        )
        if chon is None:
            continue
        _, n_gt, fn, fp, ids, so_ghep, tong_kc = chon
        loi = fn + fp + ids
        mota_r.append(1.0 - loi / n_gt)
        # Kẹp vào [0, 1]. Số hạng `(1-r)*n_gt` là phần FN **dự kiến** ở mức
        # recall r. AB3DMOT chọn ngưỡng đạt recall ĐÚNG BẰNG r nên FN khớp
        # số hạng đó và MOTAR tự nhiên <= 1. Ta chọn ngưỡng đạt recall **>= r**
        # (không nội suy), nên khi recall thực vượt r thì FN nhỏ hơn dự kiến
        # và công thức trả về > 1 — với bám hoàn hảo ở r = 0,025 sẽ ra 40.
        # Kẹp trần là cách sửa trung thực: MOTAR là điểm chuẩn hoá trong
        # [0, 1], không phải đại lượng được phép vượt 1.
        motar_r.append(min(1.0, max(0.0, 1.0 - (loi - (1.0 - r) * n_gt) / (r * n_gt))))
        motp_r.append(tong_kc / so_ghep if so_ghep else float("nan"))

    if not mota_r:
        return {
            "amota": float("nan"),
            "samota": float("nan"),
            "amotp": float("nan"),
            "so_diem_dat_duoc": 0,
        }
    return {
        "amota": float(np.mean(mota_r)),
        "samota": float(np.mean(motar_r)),
        "amotp": float(np.nanmean(motp_r)),
        "so_diem_dat_duoc": len(mota_r),
    }
