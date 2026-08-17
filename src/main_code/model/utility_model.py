"""utility_model.py — Huấn luyện, hiệu chỉnh ngưỡng và đóng băng `f_theta`.

Thuộc: Nhóm 7, WI-7.1 .. WI-7.4 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.2 (cấu hình rừng ngẫu nhiên, eq. 8) và mục
4.4 (eq. 9, quy tắc quyết định).

Vai trò:
    Biến bảng candidate (Nhóm 6) thành hai artefact **đóng băng** mà toàn bộ
    Nhóm 8-11 chỉ được đọc, không được huấn luyện lại:

        f_theta : R^16 -> R   (dự đoán utility)
        tau     : ngưỡng quyết định, eq. 8

    Quy tắc quyết định (eq. 9): `A_RBA = 1[f_theta(phi) >= tau]`.

Cấu hình KHOÁ theo bản thảo mục 4.2:
    *"The resource-optimized configuration uses 80 trees, maximum depth 9,
    minimum leaf size 15, and two CPU jobs."* — và ngưỡng
    *"tau = Quantile_0.7 {f_theta(phi) : (t,j) in V}"* (eq. 8).

    ⚠️ `V` ở eq. 8 là tập **hiệu chỉnh**, không phải tập fit. Bản thảo mục
    4.2 nói dứt khoát *"No test candidate is used for fitting or threshold
    selection"*, và mục 5.1 tách rõ *"four ... train the utility regressor,
    two calibrate the threshold"*. Lấy phân vị trên chính tập đã fit sẽ cho
    một ngưỡng lạc quan vì rừng đã thấy các nhãn đó.

⚠️ **BA CẢNH BÁO BẮT BUỘC ĐỌC TRƯỚC KHI DIỄN GIẢI KẾT QUẢ** (đo được ở Nhóm
3 và 4, ghi đầy đủ trong work_breakdown.md):

    1. **Feature 9 và 10 trùng nhau 100%** trên bộ dữ liệu này (tương quan
       Pearson = 1,000000). Rừng sẽ chia ngẫu nhiên giữa hai cột, làm
       `feature_importance` của mỗi cột **bị chia đôi giả tạo**. Số đặc trưng
       độc lập thực chất là **15**, không phải 16.

    2. **Bốn cột kênh có phương sai đúng bằng 0** ở cấu hình huấn luyện mặc
       định (bản thảo mục 5.4 khoá một điểm duy nhất). Rừng không bao giờ
       chia trên chúng, nên `importance = 0` là **đúng thiết kế**, không phải
       lỗi.

    3. **Phân bố nhãn lưỡng cực.** Nhóm candidate không có track receiver
       (15,5%) mang `u` trung vị 9,59 m và 100% dương, so với 0,03 m ở nhóm
       còn lại. Điều kiện "không có track" đọc thẳng ra được từ 4 đặc trưng,
       nên rừng sẽ đạt tương quan cao bằng một quy tắc gần như tầm thường.
       Vì vậy module này **luôn báo cáo tách hai nhóm con** — chỉ đưa con số
       gộp là trình bày gây hiểu nhầm.

Phụ thuộc module nội bộ:
    main_code.core.{constants, paths, schema}, main_code.dataset.g0_audit.

Ràng buộc dữ liệu:
    Đọc bảng candidate; ghi artefact vào `work/utility_model.joblib`.

Tác dụng phụ:
    Ghi đĩa (một file artefact).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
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

logger = logging.getLogger(__name__)

MODEL_FILENAME = "utility_model.joblib"
REPORT_FILENAME = "utility_model_report.json"

SPLIT_FIT = "utility_train"
SPLIT_CALIBRATION = "utility_calibration"


@dataclass(frozen=True)
class BaoCaoNhomCon:
    """Chỉ số dự báo trên MỘT nhóm con của tập hiệu chỉnh.

    Ràng buộc:
        Bất biến. `auroc` là None khi nhóm chỉ có một lớp `beneficial` — khi
        đó AUROC không định nghĩa được, và trả về 0,5 sẽ là bịa số.
    """

    ten: str
    so_mau: int
    spearman: float | None
    auroc: float | None
    u_trung_vi: float
    ty_le_beneficial: float


@dataclass(frozen=True)
class UtilityModel:
    """Artefact đã ĐÓNG BĂNG: rừng + ngưỡng + chữ ký cấu hình.

    Ràng buộc:
        Bất biến. Từ Nhóm 8 trở đi **chỉ được gọi `du_doan`**, không được
        fit lại. Bản thảo mục 4.2 yêu cầu ngưỡng chọn xong là cố định, và
        mục 5.4 yêu cầu sweep chỉ chạy *"after the base configuration is
        locked"*.
    """

    rung: RandomForestRegressor
    tau: float
    feature_columns: tuple[str, ...]
    cau_hinh: dict[str, Any] = field(default_factory=dict)

    def du_doan(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Dự đoán `f_theta(phi)` cho một lô candidate.

        Tham số:
            X: `(n, 16)` ma trận đặc trưng, hoặc DataFrame có đủ 16 cột.
                Nếu là DataFrame, **thứ tự cột được ép lại** theo
                `feature_columns` — chặn đúng lỗi âm thầm nguy hiểm nhất của
                bước suy luận: rừng nhận mảng vị trí nên đảo cột sẽ cho ra
                dự đoán sai mà không có gì báo lỗi.

        Trả về:
            Mảng `(n,)` giá trị utility dự đoán (m).

        Ngoại lệ:
            ValueError: nếu thiếu cột hoặc sai số chiều.
        """
        if isinstance(X, pd.DataFrame):
            thieu = set(self.feature_columns) - set(X.columns)
            if thieu:
                raise ValueError(f"Thiếu cột đặc trưng: {sorted(thieu)}.")
            X = X[list(self.feature_columns)].to_numpy(dtype=np.float64)

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"X phải có shape (n, {len(self.feature_columns)}), nhận {X.shape}."
            )
        return self.rung.predict(X)

    def quyet_dinh_gui(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Áp eq. 9: `A_RBA = 1[f_theta(phi) >= tau]`.

        Tham số:
            X: Ma trận đặc trưng hoặc DataFrame.

        Trả về:
            Mảng bool `(n,)` — True nghĩa là gửi.
        """
        return self.du_doan(X) >= self.tau


def _tach_X_y(bang: pd.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Lấy ma trận đặc trưng và nhãn của một vai trò split.

    Tham số:
        bang: Bảng candidate (WI-6.1).
        split: Vai trò cần lọc.

    Trả về:
        Cặp `(X, y)` với `X` shape `(n, 16)` đúng thứ tự `FEATURE_COLUMNS`.

    Ngoại lệ:
        ValueError: nếu không có dòng nào, hoặc có dòng thiếu nhãn.
    """
    phan = bang[bang["split"] == split]
    if phan.empty:
        raise ValueError(f"Bảng candidate không có dòng nào thuộc split '{split}'.")

    thieu_nhan = int(phan["utility"].isna().sum())
    if thieu_nhan:
        raise ValueError(
            f"Split '{split}' có {thieu_nhan} dòng thiếu nhãn utility — "
            "không fit/hiệu chỉnh được."
        )

    X = phan[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y = phan["utility"].to_numpy(dtype=np.float64)
    return X, y


def fit_rung(bang: pd.DataFrame) -> RandomForestRegressor:
    """WI-7.1 — huấn luyện rừng trên `utility_train`.

    Cấu hình lấy nguyên từ bản thảo mục 4.2 (80 cây, độ sâu 9, lá tối thiểu
    15, 2 job CPU). `random_state` gắn `EXPERIMENT_SEED` = 20260728 để kết
    quả tái lập được — bản thảo mục 5.1 yêu cầu *"Sampling is deterministic
    with seed 20260728"*.

    Tham số:
        bang: Bảng candidate đầy đủ.

    Trả về:
        Rừng đã fit.

    Ngoại lệ:
        ValueError: nếu tập fit rỗng hoặc thiếu nhãn.
    """
    X, y = _tach_X_y(bang, SPLIT_FIT)
    rung = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        n_jobs=RF_N_JOBS,
        random_state=EXPERIMENT_SEED,
    )
    rung.fit(X, y)
    logger.info("Đã fit rừng trên %d mẫu của '%s'.", len(y), SPLIT_FIT)
    return rung


def chon_nguong(rung: RandomForestRegressor, bang: pd.DataFrame) -> float:
    """WI-7.2 — chọn `tau = Quantile_0.7` trên `utility_calibration` (eq. 8).

    ⚠️ Phân vị lấy trên **dự đoán**, không phải trên nhãn thật. Bản thảo
    eq. 8 viết rõ `{f_theta(phi_{t,j})}` — tập giá trị dự đoán. Lấy phân vị
    của nhãn thật sẽ cho một ngưỡng khác và không dùng được lúc suy luận,
    vì lúc đó không có nhãn.

    Tham số:
        rung: Rừng đã fit ở WI-7.1.
        bang: Bảng candidate đầy đủ.

    Trả về:
        Ngưỡng `tau`.

    Ngoại lệ:
        ValueError: nếu tập hiệu chỉnh rỗng.
    """
    X, _ = _tach_X_y(bang, SPLIT_CALIBRATION)
    du_doan = rung.predict(X)
    tau = float(np.quantile(du_doan, THRESHOLD_QUANTILE))
    logger.info(
        "tau = Quantile_%.2f trên %d dự đoán của '%s' = %.6f",
        THRESHOLD_QUANTILE,
        len(du_doan),
        SPLIT_CALIBRATION,
        tau,
    )
    return tau


def _chi_so_mot_nhom(
    ten: str, y_that: np.ndarray, y_du_doan: np.ndarray, beneficial: np.ndarray
) -> BaoCaoNhomCon:
    """Tính Spearman và AUROC cho một nhóm con.

    Tham số:
        ten: Nhãn nhóm để in báo cáo.
        y_that: Utility thật.
        y_du_doan: Utility dự đoán.
        beneficial: Nhãn nhị phân `u > 0,02 m`.

    Trả về:
        `BaoCaoNhomCon`. `spearman`/`auroc` là None khi không tính được
        (nhóm quá nhỏ, hoặc chỉ có một lớp) — trả None trung thực hơn là
        điền một giá trị mặc định trông như kết quả.
    """
    n = len(y_that)
    rho: float | None = None
    if n > 2 and np.std(y_that) > 0 and np.std(y_du_doan) > 0:
        rho = float(spearmanr(y_that, y_du_doan).statistic)

    auroc: float | None = None
    if n > 1 and 0 < beneficial.sum() < n:
        auroc = float(roc_auc_score(beneficial, y_du_doan))

    return BaoCaoNhomCon(
        ten=ten,
        so_mau=n,
        spearman=rho,
        auroc=auroc,
        u_trung_vi=float(np.median(y_that)) if n else float("nan"),
        ty_le_beneficial=float(beneficial.mean()) if n else float("nan"),
    )


def danh_gia(rung: RandomForestRegressor, bang: pd.DataFrame) -> dict[str, Any]:
    """WI-7.3 — đo khả năng dự báo trên tập hiệu chỉnh.

    **Luôn tách hai nhóm con** theo việc bên nhận có track hay không. Lý do
    ở cảnh báo 3 của docstring module: nhóm không có track chiếm 15,5% nhưng
    mang nhãn lớn gấp ~360 lần và tách rời hẳn, nên nó một mình kéo tương
    quan tổng thể lên. Con số gộp **đúng về số học nhưng gây hiểu nhầm về
    khoa học**; nhóm CÓ track mới là nơi luận điểm bản thảo (mục 7.1) được
    kiểm chứng thật.

    Phân biệt hai nhóm bằng `track_age > 0` — không dùng ground truth. Ứng
    viên không có track receiver luôn nhận `track_age = 0` (WI-3.4).

    Tham số:
        rung: Rừng đã fit.
        bang: Bảng candidate đầy đủ.

    Trả về:
        Dict chỉ số, gồm khoá `tong_the` và `nhom_con`.

    Ràng buộc:
        Chỉ để **báo cáo**. Bản thảo mục 4.2 nói AUROC *"is used only to
        report validation AUROC"* — không được dùng để chọn siêu tham số.
    """
    phan = bang[bang["split"] == SPLIT_CALIBRATION]
    X = phan[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y = phan["utility"].to_numpy(dtype=np.float64)
    du_doan = rung.predict(X)
    beneficial = phan["beneficial"].to_numpy(dtype=bool)

    co_track = phan["track_age"].to_numpy(dtype=np.float64) > 0.0

    nhom = [
        _chi_so_mot_nhom("tong_the", y, du_doan, beneficial),
        _chi_so_mot_nhom(
            "co_track_receiver", y[co_track], du_doan[co_track], beneficial[co_track]
        ),
        _chi_so_mot_nhom(
            "khong_co_track", y[~co_track], du_doan[~co_track], beneficial[~co_track]
        ),
    ]

    return {
        "tong_the": nhom[0].__dict__,
        "nhom_con": [n.__dict__ for n in nhom[1:]],
        "rmse": float(np.sqrt(np.mean((y - du_doan) ** 2))),
        "feature_importance": {
            ten: float(gia_tri)
            for ten, gia_tri in zip(
                FEATURE_COLUMNS, rung.feature_importances_, strict=True
            )
        },
    }


def dong_bang(
    rung: RandomForestRegressor, tau: float, bao_cao: dict[str, Any]
) -> UtilityModel:
    """WI-7.4 — gói rừng, ngưỡng và chữ ký cấu hình thành một artefact.

    Chữ ký cấu hình đi kèm để Nhóm 8-11 kiểm được rằng mình đang dùng đúng
    mô hình ứng với bảng đã dựng, thay vì một artefact cũ còn sót lại.

    Tham số:
        rung: Rừng đã fit.
        tau: Ngưỡng đã chọn.
        bao_cao: Kết quả `danh_gia`, nhúng vào cấu hình để đọc lại được.

    Trả về:
        `UtilityModel` bất biến.
    """
    return UtilityModel(
        rung=rung,
        tau=float(tau),
        feature_columns=FEATURE_COLUMNS,
        cau_hinh={
            "n_estimators": RF_N_ESTIMATORS,
            "max_depth": RF_MAX_DEPTH,
            "min_samples_leaf": RF_MIN_SAMPLES_LEAF,
            "n_jobs": RF_N_JOBS,
            "random_state": EXPERIMENT_SEED,
            "threshold_quantile": THRESHOLD_QUANTILE,
            "split_fit": SPLIT_FIT,
            "split_calibration": SPLIT_CALIBRATION,
            "bao_cao": bao_cao,
        },
    )


def luu_model(model: UtilityModel, thu_muc: Path | None = None) -> Path:
    """Ghi artefact ra đĩa (WI-7.4).

    Tham số:
        model: Artefact đã đóng băng.
        thu_muc: Thư mục đích. Mặc định `work/`.

    Trả về:
        Đường dẫn file `.joblib`.

    Tác dụng phụ:
        Ghi hai file: artefact nhị phân và một bản báo cáo JSON đọc được
        bằng mắt (để xem kết quả mà không cần nạp lại rừng).
    """
    thu_muc = thu_muc if thu_muc is not None else WORK_DIR
    thu_muc.mkdir(parents=True, exist_ok=True)

    duong_dan = thu_muc / MODEL_FILENAME
    tam = duong_dan.with_suffix(".joblib.tmp")
    # ⚠️ KHÔNG pickle thẳng `UtilityModel`. Khi module này chạy bằng
    # `python -m main_code.model.utility_model`, Python đăng ký nó dưới tên
    # `__main__`, nên lớp bị ghi vào file với tham chiếu `__main__.UtilityModel`
    # và **không module nào khác nạp lại được** (AttributeError). Lỗi này chỉ
    # lộ ra khi nạp từ tiến trình khác — tức sẽ nổ ở Nhóm 8 chứ không nổ ở
    # Nhóm 7. Ghi thành dict phẳng để artefact không phụ thuộc vào việc module
    # đã được nạp dưới tên nào; riêng `RandomForestRegressor` thuộc sklearn
    # nên luôn có tên module ổn định.
    joblib.dump(
        {
            "rung": model.rung,
            "tau": model.tau,
            "feature_columns": list(model.feature_columns),
            "cau_hinh": model.cau_hinh,
        },
        tam,
    )
    tam.replace(duong_dan)

    bao_cao = {
        "tau": model.tau,
        "feature_columns": list(model.feature_columns),
        **{k: v for k, v in model.cau_hinh.items()},
    }
    (thu_muc / REPORT_FILENAME).write_text(
        json.dumps(bao_cao, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return duong_dan


def load_model(thu_muc: Path | None = None) -> UtilityModel:
    """Nạp artefact đã đóng băng.

    Tham số:
        thu_muc: Thư mục chứa. Mặc định `work/`.

    Trả về:
        `UtilityModel`.

    Ngoại lệ:
        FileNotFoundError: nếu chưa huấn luyện.
    """
    thu_muc = thu_muc if thu_muc is not None else WORK_DIR
    duong_dan = thu_muc / MODEL_FILENAME
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có mô hình tại {duong_dan}. "
            "Chạy `python -m main_code.model.utility_model` (Nhóm 7) trước."
        )
    noi_dung = joblib.load(duong_dan)
    return UtilityModel(
        rung=noi_dung["rung"],
        tau=float(noi_dung["tau"]),
        feature_columns=tuple(noi_dung["feature_columns"]),
        cau_hinh=dict(noi_dung["cau_hinh"]),
    )


def huan_luyen_va_dong_bang(bang: pd.DataFrame | None = None) -> UtilityModel:
    """Chạy trọn WI-7.1 -> WI-7.4.

    Tham số:
        bang: Bảng candidate. None thì tự đọc từ `work/`.

    Trả về:
        `UtilityModel` đã đóng băng và đã ghi ra đĩa.
    """
    if bang is None:
        from main_code.dataset.candidate_dataset import load_candidate_dataset

        bang = load_candidate_dataset()

    rung = fit_rung(bang)
    tau = chon_nguong(rung, bang)
    bao_cao = danh_gia(rung, bang)
    model = dong_bang(rung, tau, bao_cao)
    luu_model(model)
    return model


def main() -> None:
    """Điểm vào dòng lệnh cho Nhóm 7."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    model = huan_luyen_va_dong_bang()
    bao_cao = model.cau_hinh["bao_cao"]

    print(f"\ntau = {model.tau:.6f}\n")
    print(f"{'Nhóm':<22}{'n':>7}{'Spearman':>11}{'AUROC':>9}{'u trung vị':>13}")
    for nhom in [bao_cao["tong_the"], *bao_cao["nhom_con"]]:
        rho = "—" if nhom["spearman"] is None else f"{nhom['spearman']:.4f}"
        auc = "—" if nhom["auroc"] is None else f"{nhom['auroc']:.4f}"
        print(
            f"{nhom['ten']:<22}{nhom['so_mau']:>7}{rho:>11}{auc:>9}"
            f"{nhom['u_trung_vi']:>13.4f}"
        )

    print("\nfeature_importance (giảm dần):")
    for ten, gia_tri in sorted(
        bao_cao["feature_importance"].items(), key=lambda kv: -kv[1]
    ):
        print(f"  {ten:<28}{gia_tri:.4f}")


if __name__ == "__main__":
    main()
