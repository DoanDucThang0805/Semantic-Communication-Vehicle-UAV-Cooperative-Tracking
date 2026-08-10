#!/usr/bin/env bash
#
# Quan sát kết quả đầu việc 1: chuyển hệ toạ độ UAV (agent 2) về xe (agent 1).
# Mô tả đầy đủ đầu việc này ở docs/01_chuyen_he_toa_do.md
#
# Cách dùng:
#   ./run/01_chuyen_he_toa_do.sh              # chạy cả 3 phần
#   ./run/01_chuyen_he_toa_do.sh 1            # chỉ phần 1 (nhanh, có hình)
#   ./run/01_chuyen_he_toa_do.sh 2            # chỉ phần 2 (đo trên toàn dataset)
#   ./run/01_chuyen_he_toa_do.sh 3            # chỉ phần 3 (tác động lên point cloud)
#
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="$PROJECT_ROOT/venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"

# --- Kiểm tra điều kiện trước, để lỗi hiện ra ngay thay vì giữa chừng --------
[[ -d data/v2u4real_dataset/val ]] || {
    echo "LỖI: chưa có data/v2u4real_dataset/val" >&2
    echo "Cần tải dataset trước (xem README)." >&2
    exit 1
}
"$PYTHON" -c "import numpy, pandas, scipy, yaml" 2>/dev/null || {
    echo "LỖI: thiếu thư viện. Chạy: pip install -r requirements.txt" >&2
    exit 1
}

PART="${1:-all}"
header() { printf '\n\033[1m=== %s ===\033[0m\n\n' "$1"; }

# --- Phần 1: script sẵn có, in ma trận + sai lệch + lưu hình overlay ---------
part_1() {
    header "PHẦN 1 — Kiểm chứng một frame (có hình overlay)"
    echo "Chạy: src/thangcode/scripts/check_transform.py"
    echo
    "$PYTHON" src/thangcode/scripts/check_transform.py \
        --split val --sequence 2025-07-17-16-12_7
    echo
    echo "Đọc kết quả: dòng 'lệch ... m' là khoảng cách giữa vị trí mà 2 agent"
    echo "đo được cho CÙNG một vật thể, sau khi đã quy về chung hệ toạ độ."
    echo "Dưới ~1 m là đúng; sai transform sẽ lệch hàng chục mét."
}

# --- Phần 2: đo trên toàn bộ 9 sequence, dùng nhãn, không cần GPU -----------
part_2() {
    header "PHẦN 2 — Đo định lượng trên toàn bộ 9 sequence val"
    "$PYTHON" - <<'PYEOF'
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from thangcode.core import pose_to_pose, transform_points, associate_objects
from thangcode.dataset import (paired_frames, sequences, load_yaml,
                               parse_objects, object_centers)

# Cùng một vật thể được 2 agent gắn nhãn độc lập. Sau transform, 2 vị trí đó
# phải trùng nhau -- khoảng cách còn lại chính là sai số của phép chuyển hệ.
rows = []
for sequence in sequences("val"):
    errors = []
    for frame in paired_frames("val", sequence, limit=60):
        ego_content, uav_content = load_yaml(frame.ego_yaml), load_yaml(frame.uav_yaml)
        ego_objects, uav_objects = parse_objects(ego_content), parse_objects(uav_content)
        if not ego_objects or not uav_objects:
            continue
        transform = pose_to_pose(uav_content["lidar_pose"], ego_content["lidar_pose"])
        result = associate_objects(
            object_centers(ego_objects),
            transform_points(object_centers(uav_objects), transform),
            gate_m=5.0,
        )
        errors += [distance for _, _, distance in result.matches]
    if errors:
        rows.append({
            "sequence": sequence,
            "số_cặp": len(errors),
            "lệch_TB_m": round(float(np.mean(errors)), 3),
            "lệch_p95_m": round(float(np.percentile(errors, 95)), 3),
            "lệch_max_m": round(float(np.max(errors)), 3),
        })

table = pd.DataFrame(rows)
print(table.to_string(index=False))
overall = np.average(table["lệch_TB_m"], weights=table["số_cặp"])
print(f"\nToàn cục: {table['số_cặp'].sum()} cặp, lệch trung bình {overall:.3f} m")
print("\nNhất quán trên mọi sequence => phép chuyển hệ đúng, không phải may mắn"
      "\ntrên một frame riêng lẻ.")
PYEOF
}

# --- Phần 3: vì sao bước này bắt buộc với đường đi detector -----------------
part_3() {
    header "PHẦN 3 — Tác động lên point cloud đưa vào detector"
    "$PYTHON" - <<'PYEOF'
import sys; sys.path.insert(0, "src")
import pandas as pd
from thangcode.core import pose_to_pose
from thangcode.dataset import paired_frames, sequences, load_yaml
from thangcode.detector import (load_points_xyzi, transform_cloud_to_ego,
                                count_points_in_range)

# Detector chỉ nhận điểm có z trong [-4, 4] m. UAV bay cao nên trong hệ toạ độ
# riêng của nó, mặt đất nằm ở z ~ -50 m -- nằm ngoài hẳn miền này.
LIDAR_RANGE = [-100.8, -80, -4, 100.8, 80, 4]

rows = []
for sequence in sequences("val"):
    before = after = total = 0
    for frame in paired_frames("val", sequence, limit=3):
        points = load_points_xyzi(frame.uav_pcd)
        transform = pose_to_pose(
            load_yaml(frame.uav_yaml)["lidar_pose"],
            load_yaml(frame.ego_yaml)["lidar_pose"],
        )
        before += count_points_in_range(points, LIDAR_RANGE)
        after += count_points_in_range(
            transform_cloud_to_ego(points, transform), LIDAR_RANGE
        )
        total += len(points)
    rows.append({
        "sequence": sequence,
        "tổng_điểm": total,
        "dùng_được_TRƯỚC": before,
        "dùng_được_SAU": after,
        "tỷ_lệ_SAU": f"{after / total * 100:.1f}%",
    })

print(pd.DataFrame(rows).to_string(index=False))
print("\nTRƯỚC transform gần như 0 điểm dùng được => detector không nhận được gì"
      "\ntừ UAV và trả về rỗng MÀ KHÔNG BÁO LỖI. Đây là lý do bước chuyển hệ"
      "\nphải làm TRƯỚC khi đưa vào detector, không phải sau.")
PYEOF
}

case "$PART" in
    1) part_1 ;;
    2) part_2 ;;
    3) part_3 ;;
    all) part_1; part_2; part_3 ;;
    *) echo "Tham số không hợp lệ: $PART (chọn 1, 2, 3 hoặc bỏ trống)" >&2; exit 1 ;;
esac

header "XONG"
echo "Hình đã lưu ở: data_exploration/transform/"
echo "Mô tả đầu việc:  docs/01_chuyen_he_toa_do.md"
