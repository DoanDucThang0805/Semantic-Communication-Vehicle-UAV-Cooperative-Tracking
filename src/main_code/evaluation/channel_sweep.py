"""channel_sweep.py — Quét lưới kịch bản kênh để trả lời RQ3.

Thuộc: Nhóm 10, WI-10.3 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 5.4 (lưới quét) và mục 6.3 (RQ3 — *"whether the
decision remains useful as delay and packet loss increase"*).

Vai trò:
    Chạy lại replay + đo chỉ số cho **từng điểm** trong lưới 5 mức trễ × 3
    mức mất gói, với mô hình đã **đóng băng**.

⚠️ **TUYỆT ĐỐI KHÔNG fit lại Random Forest ở đây.** Bản thảo mục 5.4 nói rõ
sweep *"is disabled during pilot development and enabled only after the base
configuration is locked"*. Huấn luyện lại cho từng điểm sweep sẽ biến phép
đo độ nhạy thành phép chọn siêu tham số trên chính tập đánh giá.

⚠️ **Ngưỡng `tau` cũng giữ nguyên.** Hiệu chỉnh lại `tau` cho mỗi điểm sweep
sẽ che mất đúng thứ RQ3 hỏi: chính sách **đã khoá** còn dùng được không khi
kênh xấu đi.

Dự đoán kiểm chứng được trước khi chạy:
    Ba mức trễ 300/500/1000 ms đều vượt `d_max` = 120 ms, nên theo eq. 4
    **không gói nào tới nơi**. Vì vậy mọi chính sách phải cho **đúng cùng**
    kết quả bám ở ba mức đó, và bằng đúng kết quả của `no_coop`. Nếu không,
    có lỗi ở đâu đó — đây là phép tự kiểm tra mạnh, và module này in ra để
    đối chiếu.

Phụ thuộc module nội bộ:
    main_code.channel.channel_scenario, main_code.policy.replay,
    main_code.evaluation.tracking_metrics.

Ràng buộc dữ liệu:
    Ghi `work/channel_sweep.parquet`.

Tác dụng phụ:
    Chạy lại replay nhiều lần (tốn thời gian); ghi Parquet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from main_code.channel.channel_scenario import luoi_quet_kich_ban
from main_code.core.paths import WORK_DIR

logger = logging.getLogger(__name__)

SWEEP_FILENAME = "channel_sweep.parquet"

CHINH_SACH_QUET: tuple[str, ...] = ("no_coop", "all", "learned")
"""Chính sách đưa vào sweep.

Kế hoạch WI-10.3 chỉ yêu cầu `learned`, nhưng giữ thêm `no_coop` và `all`
làm hai mốc biên: không có chúng thì không diễn giải được `learned` ở mỗi
điểm là tốt hay xấu."""


def chay_sweep(
    chinh_sach: tuple[str, ...] = CHINH_SACH_QUET,
    ghi_dia: bool = True,
) -> pd.DataFrame:
    """Chạy toàn bộ lưới quét và đo chỉ số cho từng điểm.

    Tham số:
        chinh_sach: Các chính sách cần quét.
        ghi_dia: Có ghi Parquet không.

    Trả về:
        Một dòng cho mỗi `(delay_ms, p_loss, policy)`, kèm `Q`, recall,
        RMSE_p, tổng bit và tỉ lệ tới nơi.

    Tác dụng phụ:
        Nạp artefact mô hình một lần rồi dùng lại cho mọi điểm — bảo đảm
        không có chỗ nào vô tình fit lại.
    """
    from main_code.evaluation.tracking_metrics import do_toan_bo, gop_theo_policy
    from main_code.model.utility_model import load_model
    from main_code.policy.replay import chay_toan_bo

    model = load_model() if "learned" in chinh_sach else None
    luoi = luoi_quet_kich_ban()

    cac_dong: list[dict] = []
    for i, kb in enumerate(luoi, start=1):
        quy_dao, thong_ke = chay_toan_bo(
            policies=chinh_sach, scenario=kb, model=model, ghi_dia=False
        )
        chi_so = do_toan_bo(quy_dao=quy_dao, ghi_dia=False)
        # `do_toan_bo` ghép thống kê truyền tin từ file cũ trên đĩa, nên phải
        # thay bằng thống kê của chính điểm sweep này.
        chi_so = chi_so.drop(
            columns=[
                c
                for c in chi_so.columns
                if c in thong_ke.columns and c not in ("sequence_id", "policy")
            ],
            errors="ignore",
        ).merge(thong_ke, on=["sequence_id", "policy"], how="left")
        gop = gop_theo_policy(chi_so)

        for _, dong in gop.iterrows():
            cac_dong.append(
                {
                    "delay_ms": kb.delay_ms,
                    "p_loss": kb.p_loss,
                    "snr_db": kb.snr_db,
                    "qua_han": kb.qua_han,
                    "policy": dong["policy"],
                    "recall": dong["recall"],
                    "precision": dong["precision"],
                    "rmse_p": dong["rmse_p"],
                    "q": dong["q"],
                    "so_gui": dong.get("so_gui"),
                    "so_toi_noi": dong.get("so_toi_noi"),
                    "tong_bit": dong.get("tong_bit"),
                    "delivery_rate": dong.get("delivery_rate"),
                }
            )
        logger.info(
            "[%d/%d] trễ %.0f ms, p_loss %.1f", i, len(luoi), kb.delay_ms, kb.p_loss
        )

    bang = pd.DataFrame(cac_dong)
    if ghi_dia:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        bang.to_parquet(WORK_DIR / SWEEP_FILENAME, index=False)
    return bang


def kiem_tra_tu_nhat_quan(bang: pd.DataFrame) -> dict[str, bool]:
    """Kiểm hai tính chất phải đúng theo eq. 4, dùng làm phép tự kiểm tra.

    Tham số:
        bang: Kết quả `chay_sweep`.

    Trả về:
        Dict hai phép kiểm:

        - `qua_han_moi_policy_giong_nhau`: ở các mức trễ vượt `d_max`, mọi
          chính sách phải cho cùng `Q` (không gói nào tới nơi).
        - `qua_han_khong_toi_noi`: số gói tới nơi phải bằng 0 ở các mức đó.
    """
    qh = bang[bang["qua_han"]]
    if qh.empty:
        return {"qua_han_moi_policy_giong_nhau": True, "qua_han_khong_toi_noi": True}

    giong_nhau = bool(qh.groupby(["delay_ms", "p_loss"])["q"].nunique().eq(1).all())
    khong_toi = bool((qh["so_toi_noi"].fillna(0) == 0).all())
    return {
        "qua_han_moi_policy_giong_nhau": giong_nhau,
        "qua_han_khong_toi_noi": khong_toi,
    }


def load_sweep(path: Path | None = None) -> pd.DataFrame:
    """Đọc lại kết quả sweep.

    Tham số:
        path: Đường dẫn Parquet. None = `work/channel_sweep.parquet`.

    Trả về:
        Bảng sweep.

    Ngoại lệ:
        FileNotFoundError: nếu chưa chạy sweep.
    """
    duong_dan = path if path is not None else WORK_DIR / SWEEP_FILENAME
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có kết quả sweep tại {duong_dan}. "
            "Chạy `python -m main_code.evaluation.channel_sweep` trước."
        )
    return pd.read_parquet(duong_dan)


def main() -> None:
    """Điểm vào dòng lệnh cho WI-10.3."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    bang = chay_sweep()

    print("\nQ theo từng điểm sweep (hàng = trễ, cột = p_loss):")
    for policy in bang["policy"].unique():
        p = bang[bang["policy"] == policy]
        print(f"\n  {policy}")
        print(
            p.pivot(index="delay_ms", columns="p_loss", values="q").to_string(
                float_format=lambda v: f"{v:.4f}"
            )
        )

    print("\nTự kiểm tra:")
    for ten, dat in kiem_tra_tu_nhat_quan(bang).items():
        print(f"  {ten}: {'OK' if dat else 'SAI'}")


if __name__ == "__main__":
    main()
