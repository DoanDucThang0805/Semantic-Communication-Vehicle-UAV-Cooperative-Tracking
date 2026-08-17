"""ablation.py — Bỏ từng nhóm đặc trưng rồi huấn luyện lại, đo mức mất mát.

Thuộc: Nhóm 11, WI-11.2 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 5.4 — *"The planned validation ablations retrain
the same random forest after removing (i) receiver covariance and age,
(ii) innovation and NIS, or (iii) channel features."*

Vai trò:
    Trả lời câu hỏi mà cả bài báo xoay quanh: **nhóm đặc trưng nào thực sự
    đóng góp?** Đây là phép kiểm trực tiếp nhất cho luận điểm "receiver
    belief giúp ích", và bản thảo mục 7.1 nói rõ nó *"is directly testable
    through the feature ablations"*.

⚠️ **Kết quả Nhóm 7 cho một DỰ ĐOÁN rất cụ thể trước khi chạy:**

    `feature_importance` đo được cho thấy `innovation_norm` chiếm **0,7935**,
    còn **cả 5 đặc trưng nhóm receiver-belief cộng lại chỉ 0,0020**. Vì vậy
    dự đoán: **bỏ nhóm (i) gần như không đổi kết quả**, còn **bỏ nhóm (ii)
    sẽ sụt mạnh**. Ghi dự đoán ra trước khi chạy để không bị cám dỗ diễn giải
    ngược lại sau khi thấy số.

Ba nhóm ablation (bản thảo mục 5.4), ánh xạ sang cột cụ thể:

    (i)   "receiver covariance and age" -> `receiver_cov_trace`,
          `position_std`, `velocity_std`, `track_age`,
          `time_since_external_update`
    (ii)  "innovation and NIS"          -> `innovation_norm`, `nis`
    (iii) "channel features"            -> 4 cột nhóm D

    ⚠️ Nhóm (i) **KHÔNG gồm `receiver_speed`**: bản thảo viết "covariance and
    age", mà `receiver_speed` là tốc độ của xe nhận — thuộc ngữ cảnh frame,
    không phải hiệp phương sai cũng không phải tuổi. Đây là **LỰA CHỌN KỸ
    THUẬT** khi ánh xạ câu chữ sang cột.

Phụ thuộc module nội bộ:
    main_code.core.schema, main_code.model.utility_model.

Ràng buộc dữ liệu:
    Đọc bảng candidate; ghi `work/ablation.parquet`.

Tác dụng phụ:
    Huấn luyện lại rừng nhiều lần (mỗi lần vài giây); ghi Parquet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

from main_code.core.constants import (
    EXPERIMENT_SEED,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF,
    RF_N_ESTIMATORS,
    RF_N_JOBS,
    THRESHOLD_QUANTILE,
)
from main_code.core.paths import WORK_DIR
from main_code.core.schema import FEATURE_COLUMNS
from main_code.model.utility_model import SPLIT_CALIBRATION, SPLIT_FIT

logger = logging.getLogger(__name__)

ABLATION_FILENAME = "ablation.parquet"

NHOM_ABLATION: dict[str, tuple[str, ...]] = {
    "day_du": (),
    "bo_receiver_belief": (
        "receiver_cov_trace",
        "position_std",
        "velocity_std",
        "track_age",
        "time_since_external_update",
    ),
    "bo_innovation": ("innovation_norm", "nis"),
    "bo_channel": ("snr_db", "p_loss", "delay_ratio", "message_bits_ratio"),
}
"""Ánh xạ tên ablation -> các cột bị **loại bỏ**. Xem docstring module."""


def _fit_va_danh_gia(
    bang: pd.DataFrame, cot_dung: list[str]
) -> dict[str, float | int | None]:
    """Huấn luyện rừng trên một tập cột con rồi đo trên tập hiệu chỉnh.

    Dùng **đúng** siêu tham số của bản thảo mục 4.2, không tinh chỉnh lại —
    ablation phải so cùng một mô hình trên các tập đặc trưng khác nhau, chứ
    không phải so mô hình tốt nhất của từng tập.

    Tham số:
        bang: Bảng candidate đầy đủ.
        cot_dung: Danh sách cột đặc trưng được giữ.

    Trả về:
        Dict chỉ số trên tập hiệu chỉnh.
    """
    fit = bang[bang["split"] == SPLIT_FIT]
    cal = bang[bang["split"] == SPLIT_CALIBRATION]

    rung = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        n_jobs=RF_N_JOBS,
        random_state=EXPERIMENT_SEED,
    )
    rung.fit(fit[cot_dung].to_numpy(dtype=np.float64), fit["utility"].to_numpy())

    du_doan = rung.predict(cal[cot_dung].to_numpy(dtype=np.float64))
    y = cal["utility"].to_numpy(dtype=np.float64)
    beneficial = cal["beneficial"].to_numpy(dtype=bool)
    co_track = cal["track_age"].to_numpy(dtype=np.float64) > 0.0

    def _rho(mask: np.ndarray) -> float | None:
        if mask.sum() <= 2 or np.std(y[mask]) == 0 or np.std(du_doan[mask]) == 0:
            return None
        return float(spearmanr(y[mask], du_doan[mask]).statistic)

    tat_ca = np.ones(len(y), dtype=bool)
    return {
        "so_dac_trung": len(cot_dung),
        "spearman": _rho(tat_ca),
        "spearman_co_track": _rho(co_track),
        "auroc": (
            float(roc_auc_score(beneficial, du_doan))
            if 0 < beneficial.sum() < len(beneficial)
            else None
        ),
        "rmse": float(np.sqrt(np.mean((y - du_doan) ** 2))),
        "tau": float(np.quantile(du_doan, THRESHOLD_QUANTILE)),
        "ty_le_gui_calib": float(
            (du_doan >= np.quantile(du_doan, THRESHOLD_QUANTILE)).mean()
        ),
    }


def chay_ablation(
    bang: pd.DataFrame | None = None, ghi_dia: bool = True
) -> pd.DataFrame:
    """Chạy toàn bộ ablation của bản thảo mục 5.4.

    Tham số:
        bang: Bảng candidate. None thì tự đọc.
        ghi_dia: Có ghi Parquet không.

    Trả về:
        Một dòng cho mỗi cấu hình, kèm cột `delta_spearman` so với bản đầy
        đủ — đó mới là con số cần đọc, không phải giá trị tuyệt đối.
    """
    if bang is None:
        from main_code.dataset.candidate_dataset import load_candidate_dataset

        bang = load_candidate_dataset()

    cac_dong = []
    for ten, bo_di in NHOM_ABLATION.items():
        cot_dung = [c for c in FEATURE_COLUMNS if c not in set(bo_di)]
        chi_so = _fit_va_danh_gia(bang, cot_dung)
        cac_dong.append(
            {"cau_hinh": ten, "cot_bo_di": ", ".join(bo_di) or "—", **chi_so}
        )
        logger.info("Xong ablation '%s' (%d đặc trưng)", ten, len(cot_dung))

    ket_qua = pd.DataFrame(cac_dong)

    nen = ket_qua.loc[ket_qua["cau_hinh"] == "day_du"].iloc[0]
    ket_qua["delta_spearman"] = ket_qua["spearman"] - nen["spearman"]
    ket_qua["delta_spearman_co_track"] = (
        ket_qua["spearman_co_track"] - nen["spearman_co_track"]
    )
    ket_qua["delta_auroc"] = ket_qua["auroc"] - nen["auroc"]

    if ghi_dia:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        ket_qua.to_parquet(WORK_DIR / ABLATION_FILENAME, index=False)
    return ket_qua


def load_ablation(path: Path | None = None) -> pd.DataFrame:
    """Đọc lại kết quả ablation.

    Tham số:
        path: Đường dẫn Parquet. None = `work/ablation.parquet`.

    Trả về:
        Bảng ablation.

    Ngoại lệ:
        FileNotFoundError: nếu chưa chạy.
    """
    duong_dan = path if path is not None else WORK_DIR / ABLATION_FILENAME
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có kết quả ablation tại {duong_dan}. "
            "Chạy `python -m main_code.evaluation.ablation` trước."
        )
    return pd.read_parquet(duong_dan)


def main() -> None:
    """Điểm vào dòng lệnh cho WI-11.2."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    bang = chay_ablation()
    cot = [
        "cau_hinh",
        "so_dac_trung",
        "spearman",
        "delta_spearman",
        "spearman_co_track",
        "delta_spearman_co_track",
        "auroc",
        "delta_auroc",
    ]
    print("\n" + bang[cot].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
