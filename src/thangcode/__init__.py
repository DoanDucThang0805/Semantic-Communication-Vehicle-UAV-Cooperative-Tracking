"""Mã nguồn tự viết cho đề tài truyền tin ngữ nghĩa xe--UAV trên V2U4Real.

Gói được chia thành 3 tầng, phụ thuộc theo một chiều
``scripts -> {core, dataset}``:

``thangcode.core``
    Logic của bài toán, thuần tính toán, **không đọc đĩa**: chuyển hệ tọa độ
    (``geometry``), ghép cặp object giữa 2 agent (``association``), theo dõi
    vật thể qua thời gian bằng Kalman (``tracking``). Dễ kiểm thử vì chỉ nhận
    mảng số vào và trả mảng số ra.

``thangcode.dataset``
    Mọi thứ liên quan tới dữ liệu V2U4Real trên đĩa: đọc point cloud
    (``pcd``), đọc annotation YAML (``annotation``), và biết cấu trúc thư mục
    để tìm/ghép frame giữa 2 agent (``layout``).

``thangcode.scripts``
    Các chương trình chạy được từ dòng lệnh, mỗi file một mục đích. Đây là
    tầng duy nhất được phép in ra màn hình, vẽ hình và ghi file kết quả.

Nguyên tắc: script import từ thư viện, **không script nào import script khác**.
"""
