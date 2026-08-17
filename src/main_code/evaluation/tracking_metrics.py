"""tracking_metrics.py — Đo chất lượng bám của từng chính sách, đối chiếu GT.

Thuộc: Nhóm 9, WI-9.1 .. WI-9.4 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 5.5 — *"Internal diagnostics match receiver
tracks and ground truth within 5 m and report position RMSE, recall,
precision, transmitted bits, bitrate, send rate, and delivery rate. The
diagnostic score is Q = Recall − 0.05 RMSE_p (10). It is used for pipeline
gates, not as a replacement for standard tracking metrics."*

Vai trò:
    Biến quỹ đạo thô của Nhóm 8 thành các con số mà ba gate G1-G3 của bản
    thảo (mục 5.6) phán quyết trên đó. **Đây là nơi đầu tiên và duy nhất của
    luồng đánh giá được đọc ground truth** — Nhóm 8 chạy hoàn toàn mù, và
    phải giữ như vậy (ràng buộc G0).

⚠️ **PHẠM VI THẬT CỦA MODULE NÀY — đọc trước khi trích số vào báo cáo:**

    Bản thảo mục 5.5 phân biệt rất rõ **hai** bộ chỉ số:

    | Bộ | Gồm | Bản thảo nói gì |
    |---|---|---|
    | **Chẩn đoán nội bộ** | RMSE_p, recall, precision, `Q` | *"used for pipeline gates"* |
    | **Bảng chính** | AMOTA, AMOTP, sAMOTA, MOTA, MOTP, MT, ML | *"will use the **official** tracking evaluation"* |

    Module này cài **bộ thứ nhất** (WI-9.2, WI-9.4) — đủ để phán quyết
    G1-G3. Bộ thứ hai (WI-9.3) bản thảo giao cho **evaluator chính thức của
    V2U4Real**, mà đã xác nhận là **không có trong repo**
    (`opencood/utils/eval_utils.py` chỉ có AP/mAP cho detection). Tự viết
    lại AB3DMOT rồi gọi nó là "official tracking evaluation" sẽ là một tuyên
    bố sai — xem ghi chú WI-9.3 trong work_breakdown.md để biết trạng thái.

Ghép track với ground truth:
    Gate **5 m**, đúng bản thảo mục 5.5 (*"within 5 m"*). Dùng **gán một-một
    tối ưu** (Hungarian) trong mỗi frame, khác với ghép nối online của
    WI-2.4. Lý do: ở đây câu hỏi là *"bộ bám phục hồi được bao nhiêu vật thể
    thật"*, nên một object GT chỉ được tính là bắt được **một lần**. Cho
    phép nhiều track cùng nhận một GT sẽ thổi phồng recall một cách giả tạo.

Phụ thuộc module nội bộ:
    main_code.core.{constants, paths}, main_code.data.gt_extractor,
    main_code.policy.replay.

Ràng buộc dữ liệu:
    Đọc quỹ đạo (WI-8.3) và ground truth (WI-1.3); ghi
    `work/tracking_metrics.parquet`.

Tác dụng phụ:
    Đọc đĩa, ghi một Parquet nhỏ.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from main_code.core.constants import FRAME_DT_SECONDS
from main_code.core.paths import WORK_DIR

logger = logging.getLogger(__name__)

METRICS_FILENAME = "tracking_metrics.parquet"

GT_MATCH_GATE_METERS: float = 5.0
"""Bán kính ghép track-GT. **Bản thảo mục 5.5 khoá tường minh**:
*"match receiver tracks and ground truth within 5 m"*."""

Q_RMSE_WEIGHT: float = 0.05
"""Hệ số của `RMSE_p` trong eq. 10. Bản thảo khoá."""

EVALUATION_SOURCE = "val_local_eval"
"""Nhãn nguồn đánh giá, gắn vào mọi output.

⚠️ **Không được ghi là "official-test".** Ta đánh giá trên thư mục `val` cục
bộ (9 sequence) vì `test` không có YAML. Không chắc `val` của bản tải về ánh
xạ đúng "official-test" mà bản thảo dùng để nộp bài, nên mọi con số phải
mang nhãn này (feature_plan.md mục 2.4)."""


@dataclass(frozen=True)
class ChiSoBam:
    """Chỉ số chẩn đoán nội bộ của MỘT chính sách trên MỘT sequence.

    Ràng buộc:
        Bất biến. Đây là **bộ chẩn đoán** của bản thảo mục 5.5, KHÔNG phải
        bộ chỉ số chính (AMOTA...) — xem docstring module.
    """

    sequence_id: str
    policy: str
    so_gt: int
    so_track: int
    so_ghep: int
    rmse_p: float
    recall: float
    precision: float

    @property
    def q(self) -> float:
        """Điểm chẩn đoán `Q = Recall − 0,05 · RMSE_p` (bản thảo eq. 10).

        ⚠️ Bản thảo nói rõ *"used for pipeline gates, not as a replacement
        for standard tracking metrics"*. Không được trình bày `Q` như thể nó
        là AMOTA.
        """
        return self.recall - Q_RMSE_WEIGHT * self.rmse_p


def ghep_track_voi_gt(
    vi_tri_track: np.ndarray,
    vi_tri_gt: np.ndarray,
    gate_metres: float = GT_MATCH_GATE_METERS,
) -> list[tuple[int, int, float]]:
    """Gán MỘT-MỘT tối ưu giữa track và ground truth trong một frame.

    Dùng Hungarian rồi loại cặp vượt gate — cùng cách làm với WI-2.3, và vì
    cùng lý do: đặt chi phí vô cực trước khi chạy sẽ khiến `scipy` không xử
    lý được khi không tồn tại phép gán hợp lệ nào.

    Tham số:
        vi_tri_track: `(n_track, 2)` vị trí track.
        vi_tri_gt: `(n_gt, 2)` vị trí ground truth cùng frame.
        gate_metres: Bán kính tối đa. Mặc định 5 m (bản thảo mục 5.5).

    Trả về:
        Danh sách `(chỉ_số_track, chỉ_số_gt, khoảng_cách)` của các cặp trong
        gate. Rỗng nếu một trong hai bên rỗng.
    """
    if len(vi_tri_track) == 0 or len(vi_tri_gt) == 0:
        return []

    chi_phi = np.linalg.norm(vi_tri_track[:, None, :] - vi_tri_gt[None, :, :], axis=2)
    hang, cot = linear_sum_assignment(chi_phi)

    return [
        (int(i), int(j), float(chi_phi[i, j]))
        for i, j in zip(hang, cot, strict=True)
        if chi_phi[i, j] <= gate_metres
    ]


def do_mot_sequence(
    quy_dao: pd.DataFrame,
    gt: pd.DataFrame,
    sequence_id: str,
    policy: str,
) -> ChiSoBam:
    """Tính chỉ số chẩn đoán cho một cặp (sequence, chính sách).

    Tham số:
        quy_dao: Quỹ đạo đã lọc theo đúng `(sequence_id, policy)`.
        gt: Ground truth đã lọc theo `sequence_id`.
        sequence_id: Tên sequence.
        policy: Tên chính sách.

    Trả về:
        `ChiSoBam`.

    Ràng buộc:
        Duyệt theo **hợp** của các frame có track và các frame có GT. Frame
        chỉ có GT mà không có track vẫn phải đếm vào mẫu số của `recall` —
        bỏ qua chúng sẽ giấu đi đúng những chỗ bộ bám thất bại hoàn toàn.
    """
    track_theo_frame = {int(f): sub for f, sub in quy_dao.groupby("frame_id")}
    gt_theo_frame = {int(f): sub for f, sub in gt.groupby("frame_id")}

    so_gt = so_track = so_ghep = 0
    binh_phuong_sai_so: list[float] = []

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

        so_track += len(p_track)
        so_gt += len(p_gt)

        for _, _, d in ghep_track_voi_gt(p_track, p_gt):
            so_ghep += 1
            binh_phuong_sai_so.append(d * d)

    return ChiSoBam(
        sequence_id=sequence_id,
        policy=policy,
        so_gt=so_gt,
        so_track=so_track,
        so_ghep=so_ghep,
        rmse_p=(
            float(np.sqrt(np.mean(binh_phuong_sai_so)))
            if binh_phuong_sai_so
            else float("nan")
        ),
        recall=so_ghep / so_gt if so_gt else float("nan"),
        precision=so_ghep / so_track if so_track else float("nan"),
    )


def do_toan_bo(
    quy_dao: pd.DataFrame | None = None,
    gt: pd.DataFrame | None = None,
    ghi_dia: bool = True,
) -> pd.DataFrame:
    """Tính chỉ số cho mọi (sequence, chính sách) — WI-9.1, WI-9.2, WI-9.4.

    Tham số:
        quy_dao: Bảng quỹ đạo (WI-8.3). None thì tự đọc từ `work/`.
        gt: Bảng ground truth (WI-1.3). None thì tự đọc và lọc `val_eval`.
        ghi_dia: Có ghi Parquet không.

    Trả về:
        Một dòng cho mỗi `(sequence_id, policy)`, kèm cột chỉ số truyền tin
        ghép từ `work/policy_comms.parquet` nếu có.

    Tác dụng phụ:
        Đọc đĩa; ghi `work/tracking_metrics.parquet`.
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
            chi_so = do_mot_sequence(
                qd_seq[qd_seq["policy"] == policy], gt_seq, sequence_id, policy
            )
            cac_dong.append(
                {
                    "evaluation_source": EVALUATION_SOURCE,
                    "sequence_id": chi_so.sequence_id,
                    "policy": chi_so.policy,
                    "so_gt": chi_so.so_gt,
                    "so_track": chi_so.so_track,
                    "so_ghep": chi_so.so_ghep,
                    "rmse_p": chi_so.rmse_p,
                    "recall": chi_so.recall,
                    "precision": chi_so.precision,
                    "q": chi_so.q,
                }
            )

    bang = pd.DataFrame(cac_dong)

    # --- WI-9.4: ghép chỉ số truyền tin ---
    from main_code.policy.replay import COMMS_FILENAME

    duong_dan_comms = WORK_DIR / COMMS_FILENAME
    if duong_dan_comms.is_file():
        comms = pd.read_parquet(duong_dan_comms)
        bang = bang.merge(comms, on=["sequence_id", "policy"], how="left")
        # Bitrate từng sequence: mỗi frame 0,1 s (bản thảo mục 3.2).
        bang["bit_per_s"] = bang["tong_bit"] / (bang["so_frame"] * FRAME_DT_SECONDS)

    if ghi_dia:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        bang.to_parquet(WORK_DIR / METRICS_FILENAME, index=False)
        logger.info("Đã ghi %d dòng chỉ số.", len(bang))

    return bang


def gop_theo_policy(bang: pd.DataFrame) -> pd.DataFrame:
    """Gộp chỉ số từng sequence thành một dòng cho mỗi chính sách.

    ⚠️ **Gộp bằng cách cộng dồn đếm, KHÔNG lấy trung bình các tỉ lệ.** Lấy
    trung bình `recall` của 9 sequence sẽ cho mỗi sequence trọng số bằng
    nhau bất kể nó có 50 hay 500 object — một dạng nghịch lý Simpson. Ở đây
    cộng `so_ghep` và `so_gt` rồi mới chia.

    `RMSE_p` cũng vậy: gộp theo **tổng bình phương sai số**, tái tạo từ
    `rmse_p^2 * so_ghep` của từng sequence.

    Tham số:
        bang: Kết quả `do_toan_bo`.

    Trả về:
        Một dòng cho mỗi chính sách, giữ nguyên thứ tự xuất hiện.
    """
    cac_dong = []
    for policy in bang["policy"].unique():
        phan = bang[bang["policy"] == policy]
        so_ghep = int(phan["so_ghep"].sum())
        tong_bp = float((phan["rmse_p"].fillna(0) ** 2 * phan["so_ghep"]).sum())
        rmse = float(np.sqrt(tong_bp / so_ghep)) if so_ghep else float("nan")
        recall = so_ghep / int(phan["so_gt"].sum())

        dong = {
            "policy": policy,
            "so_gt": int(phan["so_gt"].sum()),
            "so_track": int(phan["so_track"].sum()),
            "so_ghep": so_ghep,
            "recall": recall,
            "precision": so_ghep / int(phan["so_track"].sum()),
            "rmse_p": rmse,
            "q": recall - Q_RMSE_WEIGHT * rmse,
        }
        for cot in ("so_gui", "so_toi_noi", "tong_bit", "so_candidate"):
            if cot in phan.columns:
                dong[cot] = int(phan[cot].sum())
        if "so_gui" in dong and "so_candidate" in dong:
            dong["send_rate"] = (
                dong["so_gui"] / dong["so_candidate"] if dong["so_candidate"] else 0.0
            )
            dong["delivery_rate"] = (
                dong["so_toi_noi"] / dong["so_gui"] if dong["so_gui"] else float("nan")
            )
        if "so_frame" in phan.columns:
            # Cộng dồn tổng bit chia tổng thời lượng, KHÔNG lấy trung bình
            # bitrate của từng sequence — cùng lý do Simpson như trên. Đã đo
            # chênh lệch giữa hai cách: 7,9% tới 28,2% tuỳ chính sách, nên đây
            # không phải khác biệt lý thuyết suông.
            tong_giay = float((phan["so_frame"] * FRAME_DT_SECONDS).sum())
            dong["bit_per_s"] = (
                dong.get("tong_bit", 0) / tong_giay if tong_giay else float("nan")
            )
        cac_dong.append(dong)

    return pd.DataFrame(cac_dong)


def load_metrics(path: Path | None = None) -> pd.DataFrame:
    """Đọc lại bảng chỉ số đã tính.

    Tham số:
        path: Đường dẫn Parquet. None = `work/tracking_metrics.parquet`.

    Trả về:
        Bảng chỉ số.

    Ngoại lệ:
        FileNotFoundError: nếu chưa chạy `do_toan_bo()`.
    """
    duong_dan = path if path is not None else WORK_DIR / METRICS_FILENAME
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có chỉ số tại {duong_dan}. "
            "Chạy `python -m main_code.evaluation.tracking_metrics` (Nhóm 9) trước."
        )
    return pd.read_parquet(duong_dan)


def main() -> None:
    """Điểm vào dòng lệnh cho Nhóm 9."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    bang = do_toan_bo()
    gop = gop_theo_policy(bang)

    cot = [
        c
        for c in (
            "policy",
            "recall",
            "precision",
            "rmse_p",
            "q",
            "send_rate",
            "delivery_rate",
            "tong_bit",
            "bit_per_s",
        )
        if c in gop.columns
    ]
    print(f"\nNguồn đánh giá: {EVALUATION_SOURCE}\n")
    print(gop[cot].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
