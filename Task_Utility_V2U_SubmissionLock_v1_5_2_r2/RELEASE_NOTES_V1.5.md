# Release notes v1.5 - Submission Lock

## Nguyên nhân sửa
Kết quả v1.4 cho thấy temporal target đã có giá trị trên frontier, nhưng predictor chưa đạt gate tổng quát hóa: OOF Spearman đạt 0.268 trong khi AUROC chỉ 0.597 (<0.62); paired CI tại 140 bit/s chưa dương với bốn baseline, dù achieved-frontier AMOTA CI dương với cả bốn baseline. Feature importance còn bị chi phối bởi `candidate_y` và hình học scene.

## Sửa đổi duy nhất của phương pháp
- Giữ nguyên temporal target `H=5`, `gamma=0.9`.
- Giữ nguyên 208 bit/object, token bucket, rate grid, primary rate 140 bit/s, tracker, evaluator và baselines.
- Loại `candidate_x`, `candidate_y`, `candidate_z` khỏi predictor.
- Cân bằng tổng trọng số huấn luyện theo sequence.
- Dùng predictor hai phần cố định: Extra-Trees classifier cho dấu utility và hai Extra-Trees regressors cho độ lớn lợi ích/tác hại; score online là kỳ vọng temporal utility có điều kiện.
- Không model selection và không dùng AMOTA để fit/chọn predictor.

## Gate giữ nguyên
- OOF Spearman >= 0.20.
- OOF AUROC >= 0.62.
- 95% CI của `Temporal-TU - baseline` tại 140 bit/s phải có cận dưới > 0 cho AMOTA với uncertainty, innovation, KLD, ECD.
- 95% CI của normalized achieved-bitrate AMOTA frontier phải có cận dưới > 0 với cả bốn baseline.

Nếu một gate FAIL, không hạ ngưỡng, không đổi rate, không đổi model sau khi xem OOF.
