"""g0_audit.py — Kiểm tra ràng buộc G0 trên bảng candidate ĐÃ DỰNG XONG.

Thuộc: Nhóm 6, WI-6.2 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.1 — *"The vector excludes ground-truth
identity, ground-truth state, oracle gain, and the beneficial-update
label."* — và mục 3.2 — *"Ground-truth identities are not used in this
online tracker."*

Vai trò:
    Lớp kiểm tra **độc lập và sau cùng**. WI-6.0 đã chặn rò rỉ split trước
    khi build, và các subpackage đã có ranh giới import; module này kiểm lại
    trên **sản phẩm cuối** — thứ thực sự đi vào Random Forest.

    Vì sao vẫn cần dù đã kiểm ở nhiều tầng: ba tầng trước kiểm **mã nguồn**
    và **cấu hình**, tầng này kiểm **dữ liệu**. Một lỗi ghi bảng (thêm nhầm
    cột, ghi đè nhãn vào ô đặc trưng) sẽ lọt qua cả ba tầng kia. Bản thảo
    mục 6.1 cũng liệt kê *"ground-truth leakage rejection"* như một phép
    kiểm riêng chứ không gộp vào các phép kiểm khác.

Bốn điều được kiểm:
    1. Không cột cấm nào lọt vào **vùng đặc trưng**, và bảng không chứa cột
       ground truth thô. (Bốn cột nhãn thì PHẢI có — xem docstring hàm.)
    2. Đúng 16 cột đặc trưng, đúng thứ tự `FEATURE_COLUMNS`.
    3. Không sequence nào xuất hiện ở hai vai trò split khác nhau.
    4. Vai trò không được phép tính nhãn thì 4 cột nhãn phải **toàn None**;
       vai trò được phép thì phải **có** nhãn.

Phụ thuộc module nội bộ:
    main_code.core.schema, main_code.dataset.run_signature.

Ràng buộc dữ liệu:
    Chỉ đọc bảng đã có trong bộ nhớ — không đọc đĩa.

Tác dụng phụ:
    Không có. Ném `ValueError` khi phát hiện vi phạm, không tự sửa gì.
"""

from __future__ import annotations

import pandas as pd

from main_code.core.schema import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    UTILITY_TRAINING_SPLITS,
    validate_feature_columns,
)

LABEL_COLUMNS: tuple[str, ...] = (
    "loss_before",
    "loss_after",
    "utility",
    "beneficial",
)


def kiem_tra_khong_co_cot_cam(bang: pd.DataFrame) -> None:
    """Kiểm điều 1: không có cột cấm nào lọt vào **vùng đặc trưng**.

    ⚠️ **Phân biệt hai chuyện dễ nhầm** (đã suýt cài sai chỗ này):

    `FORBIDDEN_FEATURE_COLUMNS` là danh sách cột không được làm **đặc
    trưng**, chứ không phải danh sách cột bị cấm khỏi bảng. Bốn cột nhãn
    (`loss_before`, `loss_after`, `utility`, `beneficial`) nằm trong danh
    sách đó **và cũng phải có mặt trong bảng** — bảng candidate chính là nơi
    lưu nhãn để Nhóm 7 fit. Cấm chúng khỏi bảng thì không còn gì để học.

    Ranh giới thật nằm ở chỗ khác: chúng không được nằm trong 16 cột mà
    Random Forest nhận làm `X`. Vì vậy phép kiểm ở đây tách làm hai:

    1. Vùng đặc trưng (`FEATURE_COLUMNS`) không giao với danh sách cấm.
    2. Bảng không chứa cột ground truth **thô** (`ground_truth_*`,
       `oracle_gain`) — những thứ không có lý do gì để tồn tại ở đây, kể cả
       làm nhãn.

    Tham số:
        bang: Bảng candidate.

    Ngoại lệ:
        ValueError: nếu vi phạm một trong hai điều trên.
    """
    lot_vao_dac_trung = sorted(set(FEATURE_COLUMNS) & set(FORBIDDEN_FEATURE_COLUMNS))
    if lot_vao_dac_trung:
        raise ValueError(
            f"VI PHẠM G0: cột {lot_vao_dac_trung} nằm trong vùng đặc trưng. "
            "Bản thảo mục 4.1 cấm tuyệt đối."
        )

    cot_gt_tho = sorted(
        c
        for c in bang.columns
        if c in FORBIDDEN_FEATURE_COLUMNS and c not in LABEL_COLUMNS
    )
    if cot_gt_tho:
        raise ValueError(
            f"VI PHẠM G0: bảng candidate chứa cột ground truth thô {cot_gt_tho}. "
            "Chỉ 4 cột nhãn utility được phép tồn tại ngoài vùng đặc trưng."
        )


def kiem_tra_du_16_dac_trung(bang: pd.DataFrame) -> None:
    """Kiểm điều 2: đúng 16 cột đặc trưng, đúng thứ tự.

    Thứ tự quan trọng vì Random Forest nhận mảng vị trí, không nhận tên cột:
    đảo hai cột sẽ khiến mô hình học sai hoàn toàn mà không có gì báo lỗi.

    Tham số:
        bang: Bảng candidate.

    Ngoại lệ:
        ValueError: nếu thiếu, thừa, hoặc sai thứ tự cột đặc trưng.
    """
    co_mat = tuple(c for c in bang.columns if c in set(FEATURE_COLUMNS))
    # `validate_feature_columns` (WI-0.2) đã kiểm CẢ tập lẫn THỨ TỰ, nên
    # không thêm phép so sánh thứ hai ở đây — hai chỗ cùng kiểm một điều là
    # hai chỗ có thể trôi lệch nhau.
    validate_feature_columns(co_mat)


def kiem_tra_split_khong_chong_lan(bang: pd.DataFrame) -> None:
    """Kiểm điều 3: một sequence chỉ thuộc đúng một vai trò split.

    Bản thảo mục 5.1: *"Individual frames are never randomly split because
    adjacent frames share objects and tracker state."* Nếu một sequence lọt
    vào hai vai trò, ngưỡng sẽ được hiệu chỉnh trên chính dữ liệu đã fit.

    Tham số:
        bang: Bảng candidate.

    Ngoại lệ:
        ValueError: nếu có sequence thuộc nhiều vai trò.
    """
    so_vai_tro = bang.groupby("sequence_id")["split"].nunique()
    chong_lan = sorted(so_vai_tro[so_vai_tro > 1].index.tolist())
    if chong_lan:
        raise ValueError(
            f"VI PHẠM tách split: sequence {chong_lan} xuất hiện ở nhiều vai trò."
        )


def kiem_tra_nhan_dung_pham_vi(bang: pd.DataFrame) -> None:
    """Kiểm điều 4: nhãn chỉ tồn tại ở đúng những vai trò được phép.

    Hai chiều đều phải đúng:

    - Vai trò **không** thuộc `UTILITY_TRAINING_SPLITS` mà **có** nhãn
      nghĩa là ground truth đã bị đọc ở nơi không được phép.
    - Vai trò **thuộc** `UTILITY_TRAINING_SPLITS` mà **thiếu** nhãn nghĩa là
      bước tính nhãn đã bị bỏ sót, và bảng sẽ không fit được.

    Tham số:
        bang: Bảng candidate.

    Ngoại lệ:
        ValueError: nếu vi phạm một trong hai chiều.
    """
    for vai_tro, phan in bang.groupby("split"):
        co_nhan = phan[list(LABEL_COLUMNS)].notna().any().any()
        duoc_phep = vai_tro in UTILITY_TRAINING_SPLITS

        if co_nhan and not duoc_phep:
            raise ValueError(
                f"VI PHẠM G0: vai trò '{vai_tro}' KHÔNG được phép có nhãn "
                "utility (bản thảo mục 4.2: chỉ tính khi dựng mô hình "
                "utility), nhưng bảng lại có giá trị ở cột nhãn."
            )
        if duoc_phep and not co_nhan:
            raise ValueError(
                f"Vai trò '{vai_tro}' phải có nhãn utility nhưng cả 4 cột "
                "nhãn đều rỗng — bước tính nhãn đã bị bỏ sót."
            )


def audit_bang_candidate(bang: pd.DataFrame) -> dict[str, int]:
    """Chạy trọn bốn phép kiểm của WI-6.2.

    Tham số:
        bang: Bảng candidate do WI-6.1 sinh ra.

    Trả về:
        Thống kê tóm tắt để ghi log: số hàng theo từng vai trò, và số hàng
        có nhãn.

    Ngoại lệ:
        ValueError: ngay tại phép kiểm đầu tiên thất bại, kèm mô tả cụ thể.
    """
    kiem_tra_khong_co_cot_cam(bang)
    kiem_tra_du_16_dac_trung(bang)
    kiem_tra_split_khong_chong_lan(bang)
    kiem_tra_nhan_dung_pham_vi(bang)

    thong_ke = {f"so_hang_{k}": int(v) for k, v in bang["split"].value_counts().items()}
    thong_ke["so_hang_co_nhan"] = int(bang["utility"].notna().sum())
    thong_ke["so_hang_tong"] = len(bang)
    return thong_ke
