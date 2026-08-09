#!/usr/bin/env python3
"""Huấn luyện mô hình dự đoán giá trị của một tin, và kiểm tra nó có học được gì không.

Mô hình học ánh xạ *đặc trưng xe quan sát được* -> *utility thật*, nhờ đó lúc
chạy thật xe ước lượng được giá trị của tin mà không cần biết đáp án.

Dùng ``RandomForestRegressor``: dữ liệu dạng bảng, ít chiều, quan hệ phi tuyến
và có ngưỡng -- đúng thế mạnh của rừng cây. Mạng nơ-ron ở quy mô này không có
lợi thế mà lại khó giải thích.

Hai chỉ số quyết định (**gate G4** của bản thảo), đo trên tập validation:

* **Spearman** >= 0,20 -- mô hình có xếp hạng đúng tin nào giá trị hơn tin nào?
* **AUROC**    >= 0,62 -- mô hình có phân biệt được tin có ích với tin vô ích?

Nếu G4 trượt thì vấn đề nằm ở cách mô tả đặc trưng hoặc cách định nghĩa nhãn,
**không phải** ở chỗ mô hình quá nhỏ. Bản thảo nói rõ điều này: trượt G4 thì
phải xem lại biểu diễn, đừng vội tăng kích thước mô hình.

Ngưỡng gửi lấy ở phân vị 70 của utility dự đoán **trên tập validation**. Chọn
trên validation chứ không phải test, để test giữ nguyên vai trò đánh giá độc lập.

Ví dụ::

    python src/thangcode/scripts/train_policy.py
    python src/thangcode/scripts/train_policy.py --belief-source ego_only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.core import FEATURE_COLUMNS, assert_no_leakage  # noqa: E402
from thangcode.dataset import OUTPUT_ROOT  # noqa: E402

OUT = OUTPUT_ROOT / "policy"
CANDIDATES_DIR = OUTPUT_ROOT / "utility"

# Ngưỡng khoá trước theo bản thảo -- không được nới sau khi nhìn kết quả.
MIN_SPEARMAN = 0.20
MIN_AUROC = 0.62

# Phân vị dùng làm ngưỡng gửi: giữ lại 30% tin được dự đoán giá trị nhất.
SEND_QUANTILE = 0.70


def load_candidates(split: str, belief_source: str) -> pd.DataFrame:
    """Đọc bảng ứng viên do ``build_utility_dataset.py`` sinh ra."""
    path = CANDIDATES_DIR / f"candidates_{split}_{belief_source}.csv"
    if not path.is_file():
        raise SystemExit(
            f"Chưa có {path}.\n"
            f"Chạy trước: python src/thangcode/scripts/build_utility_dataset.py "
            f"--split {split} --belief-source {belief_source}"
        )
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--belief-source", choices=("ego_uav", "ego_only"), default="ego_uav")
    parser.add_argument("--n-estimators", type=int, default=80)
    parser.add_argument("--max-depth", type=int, default=9)
    parser.add_argument("--min-samples-leaf", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20260728)
    args = parser.parse_args()

    # Chặn rò rỉ ngay từ đầu: nếu danh sách đặc trưng có vấn đề thì dừng luôn,
    # không huấn luyện ra một mô hình vô nghĩa.
    assert_no_leakage(FEATURE_COLUMNS)

    table = load_candidates(args.split, args.belief_source)
    train = table[table.role == "train"]
    validation = table[table.role == "val"]
    if train.empty or validation.empty:
        raise SystemExit("Cần cả sequence train lẫn val; hãy sinh lại dữ liệu.")

    print(f"Huấn luyện trên {len(train):,} ứng viên "
          f"({train.sequence_id.nunique()} sequence)")
    print(f"Kiểm định trên {len(validation):,} ứng viên "
          f"({validation.sequence_id.nunique()} sequence)")

    model = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(train[FEATURE_COLUMNS], train["utility"])

    predicted = model.predict(validation[FEATURE_COLUMNS])
    actual = validation["utility"].to_numpy()
    labels = validation["beneficial"].to_numpy()

    spearman = float(spearmanr(actual, predicted).statistic)
    auroc = (
        float(roc_auc_score(labels, predicted)) if len(np.unique(labels)) == 2 else None
    )
    threshold = float(np.quantile(predicted, SEND_QUANTILE))

    importance = sorted(
        zip(FEATURE_COLUMNS, model.feature_importances_),
        key=lambda pair: pair[1],
        reverse=True,
    )

    passed_spearman = spearman >= MIN_SPEARMAN
    passed_auroc = auroc is not None and auroc >= MIN_AUROC

    print("\n=== Gate G4: mô hình có học được gì không? ===")
    print(f"Spearman: {spearman:.4f}  (cần >= {MIN_SPEARMAN})  "
          f"{'ĐẠT' if passed_spearman else 'TRƯỢT'}")
    print(f"AUROC:    {auroc:.4f}  (cần >= {MIN_AUROC})  "
          f"{'ĐẠT' if passed_auroc else 'TRƯỢT'}"
          if auroc is not None else "AUROC:    không tính được (nhãn chỉ có một lớp)")
    print(f"\nNgưỡng gửi (phân vị {SEND_QUANTILE:.0%} trên validation): {threshold:.4f} m")

    print("\n=== Đặc trưng quan trọng nhất ===")
    for name, weight in importance[:8]:
        print(f"  {name:<24} {weight:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / f"utility_model_{args.belief_source}.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "threshold": threshold,
            "belief_source": args.belief_source,
        },
        model_path,
    )

    report = {
        "split": args.split,
        "belief_source": args.belief_source,
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "sequences_train": sorted(train.sequence_id.unique().tolist()),
        "sequences_validation": sorted(validation.sequence_id.unique().tolist()),
        "spearman": round(spearman, 4),
        "auroc": None if auroc is None else round(auroc, 4),
        "send_threshold_m": round(threshold, 4),
        "G4_spearman_pass": bool(passed_spearman),
        "G4_auroc_pass": bool(passed_auroc),
        "G4_pass": bool(passed_spearman and passed_auroc),
        "feature_importance": {name: round(float(w), 4) for name, w in importance},
        "model_path": str(model_path.relative_to(OUTPUT_ROOT.parent)),
    }
    (OUT / f"training_report_{args.belief_source}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(f"\nĐã lưu mô hình: {model_path}")
    if not report["G4_pass"]:
        print(
            "\nG4 TRƯỢT. Theo bản thảo, đây là dấu hiệu phải xem lại cách mô tả"
            "\nđặc trưng hoặc định nghĩa nhãn -- không phải lý do để tăng kích"
            "\nthước mô hình."
        )


if __name__ == "__main__":
    main()
