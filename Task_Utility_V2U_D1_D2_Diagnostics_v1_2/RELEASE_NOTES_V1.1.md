# Task-Utility V2U - release 1.1

## Phần đã bổ sung/fix

- Đổi target từ position-only sang counterfactual tracking utility gồm FN, FP, IDS và 3-D IoU localization.
- Khóa `lambda_ID` bằng validation-only sensitivity; held-out không tham gia chọn trọng số.
- Giữ codec 208 bit và dùng token bucket cho mọi rank policy; so sánh matched-resource.
- Bổ sung KLD/ECD, uncertainty, innovation, confidence, random, periodic/time-only và legacy-position baselines.
- Bổ sung evaluator AMOTA/AMOTP/sAMOTA/MOTA/MOTP/MT/ML/IDS/FRAG và paired bootstrap theo sequence.
- Bổ sung utility reliability/calibration CSV, low/medium/high tracking table và bootstrap của frontier AMOTA/MOTA trên toàn lưới rate.
- `--resume` kiểm tra hash của input + config + source code, tránh tái sử dụng checkpoint sau khi code thay đổi.
- CP1-CP8 tách riêng; mỗi policy/rate có replay/tracking checkpoint.

## Trạng thái kiểm tra

- 8 unit tests của task-utility + tracking evaluator: PASS.
- Synthetic fixture CP1-CP8: PASS; chỉ kiểm tra phần mềm, không phải kết quả khoa học.
- Resume trên fixture và checkpoint CP7 theo từng kịch bản loss/deadline: PASS.
- Chưa tạo kết quả TU-Update trên V2U4Real thật trong gói này vì source-code upload không kèm canonical CP3 observations/ground-truth. Các FACT của paper chỉ được thay sau real-data run.
