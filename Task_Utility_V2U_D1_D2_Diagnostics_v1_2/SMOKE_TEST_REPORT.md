# Smoke-test report - D1/D2 v1.2

Ngày kiểm tra: 21/08/2026.

- 10 targeted unit tests liên quan task utility, tracking evaluator và D1/D2: PASS.
- `python -m compileall -q src tools tests`: PASS.
- Synthetic base run CP1-CP8: PASS.
- Synthetic D1/D2 run: PASS; tạo CPD0-CPD4 và `DIAGNOSTICS_COMPLETE.json`.
- Resume của D1/D2: PASS trên fixture.
- PDF hướng dẫn: compile PASS; render 3 trang và kiểm tra trực quan, không có text bị cắt/chồng.

Lưu ý: full `test_core.py` cần dependency `zstandard` theo `requirements-lite.txt`. Container đóng gói không có package này và không có Internet để cài thêm; lỗi import này không liên quan phần D1/D2.
