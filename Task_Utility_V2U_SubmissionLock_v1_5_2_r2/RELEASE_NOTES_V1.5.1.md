# Release v1.5.1

Đọc README và IMPROVEMENT_PLAN_V1.5.1.md để biết thiết kế và phạm vi bằng chứng.

Thay đổi chính: predictor ba trạng thái; original-unit weighted leaf means; weighted fallback; reset khi refit; 11 relative box features; feature pipeline chung; batch inference; kiểm tra label provenance và hash checkpoint; báo frontier exclusions; không nuốt lỗi evaluator.

Các file tracker.py, tracking_evaluation.py, codec.py giữ nguyên so với v1.5. Không hạ threshold hoặc đổi operating point. Không có model selection theo kết quả validation/OOF. Kết quả thực nghiệm v1.5.1 cần được chạy riêng trước khi kết luận hiệu quả.
