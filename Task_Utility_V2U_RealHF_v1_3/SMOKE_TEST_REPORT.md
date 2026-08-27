# Smoke-test report - Real-HF v1.3

Ngày kiểm tra: 22/08/2026.

- `python -m py_compile src/rba_v2u/*.py tools/*.py tests/*.py`: PASS.
- 24 unit tests hiện có, gồm extraction, protocol split, 208-bit codec, batch-Hungarian, D1/D2, D3/D4 và tracking evaluator: PASS.
- Synthetic D3/D4 full decision flow với 1 rate, H=2 và 50 bootstrap: PASS; tạo R5-R7 và `REALHF_DIAGNOSTICS_COMPLETE.json`.
- Staged checkpoint `R5 -> --resume R6 -> --resume R7` và resume sau completion: PASS; chữ ký config/input/code được giữ và checkpoint đã hoàn tất không bị tính lại.
- PDF hướng dẫn IEEE một cột: compile PASS; render 5 trang và kiểm tra trực quan, không thấy chữ/bảng bị cắt hoặc chồng.
- Container đóng gói không có Internet nên không tải 95.2 GB dữ liệu V2U4Real và không tạo kết quả khoa học mới. R0 trên máy nghiên cứu sinh sẽ audit trực tiếp kho Hugging Face và khóa revision trước khi tải.
