# Smoke test v1.4

Ngày kiểm tra: 31/08/2026.

- `python -m unittest discover -s tests -v`: **27/27 PASS**.
- `py_compile` cho `temporal_learning.py`, `run_temporal_lock_pipeline.py`, `tracker.py`, `task_experiment.py`: PASS.
- Synthetic T0 -> T7: PASS về đường chạy, checkpoint, model serialization, replay, paired bootstrap, cross-fit, channel stress, paper CSV và completion marker.
- Synthetic `--resume`: PASS; lượt chạy lại không thay output chính và hoàn tất khoảng 2 s trong môi trường kiểm tra.
- PDF hướng dẫn: compile PASS; render 5 trang bằng PDF renderer, không thấy text bị cắt/chồng.

Synthetic fixture không phải dữ liệu khoa học. Trạng thái `METHOD_NOT_LOCKED` trên fixture là bình thường và không được dùng để đánh giá phương pháp.
