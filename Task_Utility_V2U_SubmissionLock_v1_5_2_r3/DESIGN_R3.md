# Phương pháp r3 và kế hoạch đánh giá trước khi chạy

Ngày thiết kế: 11/09/2026. Bản riêng: `Task_Utility_V2U_SubmissionLock_v1_5_2_r3`.

## 1. Vấn đề cần giải quyết

Ở r2, validation cố định cho T2 FAIL, T3 FAIL, T4 PASS; kết quả OOF tổng hợp cho T5, T6, T7 PASS. Điều này không chứng minh rằng chia fold tự làm mô hình tốt hơn: tập được đánh giá và phần dữ liệu huấn luyện khác nhau. Mục tiêu r3 là kiểm tra cùng một công thức học ở cả hai cách đánh giá, giữ nguyên split và ngưỡng.

Ngoài vấn đề khái quát hóa, converter trước đó dùng `np.gradient(x,t)` để suy ra vận tốc. Tại nhiều frame, công thức dùng vị trí của frame tiếp theo. Đây là lỗi đối với điều kiện đặc trưng phải có tại thời điểm quyết định. Sửa lỗi này cần tạo lại observations và nhãn temporal utility, kể cả baseline tracking; không thể chỉ tái sử dụng nhãn/kết quả r2 rồi gọi là thí nghiệm r3.

## 2. Vận tốc chỉ dùng hiện tại và quá khứ

Với hai detection liên tiếp cùng sequence, agent và sender-track, tại frame hiện tại \(t_i\):

\[
\hat{v}_{i} = \frac{p_i-p_{i-1}}{(t_i-t_{i-1})\Delta t},\qquad \Delta t=0.1\;s.
\]

Detection đầu track có \(\hat v_0=0\). Không dùng GT ID, không nối track qua sequence/agent. Tính cả khoảng cách frame nếu track có frame trống. Kết quả giữ nguyên thứ tự hàng đầu vào.

Đây vẫn là sai phân vị trí detector trong hệ tọa độ receiver hiện tại theo converter hiện có; r3 chưa bổ sung bù chuyển động ego giữa các frame. Việc sửa sai phân đảm bảo riêng bước vận tốc không nhìn tương lai, không phải bằng chứng rằng mọi nguồn sai số cảm biến đã được giải quyết.

Nguồn box: observations v1.3/R4 đã có. Không chạy lại detector PointPillar. Chỉ sửa `vx`, `vy`; sao chép nguyên byte GT và giữ nguyên role. Ghi SHA-256 nguồn, đầu ra và code tiền xử lý. T0 kiểm tra trực tiếp vận tốc bằng cách tính lại sai phân lùi; dữ liệu vận tốc cũ bị từ chối.

## 3. Những phần giữ nguyên

- 25 sequence từ official train: 15 role train, 10 role val.
- 9 sequence official val có role test; không tham gia development fit.
- Target temporal utility: giảm task loss trong H=5 frame, hệ số giảm \(\gamma=0.9\), receiver-only roll-in; không có future UAV updates.
- Packet 208 bit, ngân sách chính 140 bit/s, bốn baseline uncertainty/innovation/KLD/ECD, token bucket và ngưỡng chọn utility > 0.
- Bộ đặc trưng receiver/candidate tương đối: core 23 và bản mở rộng 34; không dùng tọa độ tuyệt đối hoặc GT làm đặc trưng online.
- Năm outer fold theo sequence, paired bootstrap theo sequence 2.000 lần, CI 95%; các mức rate giữ nguyên.

## 4. Công thức predictor

Ký hiệu \(y_i\) là temporal utility, có thể âm, bằng 0 hoặc dương. Với tập đang được phép huấn luyện \(D\), trọng số mỗi hàng thuộc sequence \(s\):

\[
q_i=\frac{|D|}{S n_s},
\]

trong đó \(S\) là số sequence trong \(D\), \(n_s\) là số hàng của sequence đó. Mỗi sequence có tổng trọng số bằng nhau. Các mô hình bên trong từng fold tính lại trọng số trên chính phần train của fold.

Hai đầu hurdle từ r2 được huấn luyện mới:

\[
f_R(x)=p_{R,+}(x)m_{R,+}^{log}(x)-p_{R,-}(x)m_{R,-}^{log}(x),
\]
\[
f_A(x)=p_{A,+}(x)m_{A,+}^{arith}(x)-p_{A,-}(x)m_{A,-}^{arith}(x).
\]

`R` dùng 23 đặc trưng và proxy độ lớn học trong miền log. `A` dùng 34 đặc trưng và trung bình utility gốc có trọng số trong lá. Cả hai phân biệt ba trạng thái âm/0/dương; trạng thái 0 không bị tính thành gây hại.

Đầu mới \(f_D(x)\) là HistGradientBoostingRegressor học trực tiếp utility có dấu, với squared-error loss và trọng số \(q_i\). Cấu hình thật cố định: 160 vòng boosting, learning rate 0,05, tối đa 15 lá, tối thiểu 30 hàng/lá, L2=10, không early stopping. Các đầu ExtraTrees giữ 400 cây, max depth=10, min leaf=20, max features=0,65.

Đầu prior:

\[
f_P(x)=\bar p_+(x)\mu_+-\bar p_-(x)\mu_-,\quad
\bar p_k=\tfrac12(p_{R,k}+p_{A,k}),
\]

với \(\mu_+\) và \(\mu_-\) là trung bình có trọng số của utility dương và độ lớn utility âm trong **train hiện tại**; không có mẫu tương ứng thì dùng 0.

Điểm cuối:

\[
\hat u(x)=w_R f_R(x)+w_A f_A(x)+w_D f_D(x)+w_P f_P(x),\quad
w_j\ge0,\quad\sum_j w_j=1.
\]

Khác r2: r2 chỉ co một blend 50/50 về prior bằng một hệ số \(\beta\) học qua squared error. R3 thêm đầu dự đoán trực tiếp và học bốn trọng số bằng mục tiêu kết hợp sai số độ lớn và dấu. Trọng số là hằng số cho mỗi mô hình đã fit, không thay theo sequence đánh giá hoặc kết quả tracking.

## 5. Học trọng số không dùng nhãn phần đánh giá

Chia **phần train hiện tại** thành ba fold theo sequence. Mỗi lượt khởi tạo hai đầu hurdle và đầu direct mới trên hai fold, dự đoán fold còn lại. Các prior và median imputation cũng chỉ dùng hai fold huấn luyện. Mỗi mẫu train có một vector dự đoán nội bộ \(z_i=(f_R,f_A,f_D,f_P)\) từ mô hình chưa học sequence của nó.

Học trọng số trên các vector này. Đặt \(\tilde q_i=q_i/\sum q_i\), \(I=\{i:y_i\ne0\}\), và \(\tau\) là max(0,05, weighted median của \(|y_i|\) trên \(I\)). Nếu mọi nhãn đều 0, \(\tau=0,05\) và bỏ hạng sign loss.

\[
\min_{w\in\Delta_4}
\sum_i\tilde q_i H\!\left(\frac{z_i^T w-y_i}{\tau}\right)
+0.25\sum_{i\in I}\frac{q_i}{\sum_{k\in I}q_k}
\log\!\left(1+\exp\!\left[-\operatorname{sign}(y_i)\frac{z_i^T w}{\tau}\right]\right)
+0.05\|w-(0.5,0.5,0,0)\|_2^2.
\]

\(H(r)=r^2/2\) nếu \(|r|\le1\), còn lại \(H(r)=|r|-1/2\). \(\Delta_4\) là miền trọng số không âm, tổng bằng 1. Giải SLSQP với gradient giải tích; lỗi tối ưu hóa làm dừng fit thay vì âm thầm thay mô hình. Các hằng số 0,25 và 0,05 được xác định trước kết quả r3, không dò bằng validation/AMOTA/test.

Sau khi có \(w\), huấn luyện lại ba đầu dự đoán trên **toàn bộ train hiện tại**, tính prior từ train đó, lưu cùng \(w\) và median. Không dùng mô hình đã học ở phiên bản trước.

Đây là score utility có mục tiêu kết hợp, không được tuyên bố là ước lượng trung bình có điều kiện không chệch. Cột xác suất trong CSV là chẩn đoán hai đầu hurdle; AUROC dùng để xét gate vẫn tính từ **score cuối \(\hat u\)**. Feature importance là chẩn đoán hai đầu ExtraTrees, không đại diện cho toàn bộ ensemble có boosting.

## 6. Chuẩn hóa và dữ liệu thiếu

Cả ba đầu là mô hình cây nên r3 không thêm StandardScaler. Giá trị vô hạn được chuyển thành missing; median được fit riêng trên phần train của từng đầu/fold, cột toàn missing được điền 0. Inference chỉ dùng median đã lưu, không fit lại trên val/test. Biến đổi log của đầu R và scale \(\tau\) của hàm mục tiêu không phải chuẩn hóa đặc trưng bằng dữ liệu đánh giá.

## 7. Hai phép đánh giá mục tiêu

| Nhánh | Dữ liệu fit | Dữ liệu đánh giá | Gate |
|---|---|---|---|
| Validation cố định | 15 sequence role train | 10 sequence role val | T2 predictor, T3 primary AMOTA, T4 frontier |
| OOF ngoài 5 fold | 20 sequence/lượt, mô hình mới cho mỗi lượt | 5 sequence còn lại/lượt; gộp dự đoán của đủ 25 sequence | T5 predictor, T6 primary AMOTA, T7 frontier |
| Mô hình cuối | 25 sequence development sau đánh giá | Nếu chạy thêm: 9 sequence official val role test | Đánh giá bổ sung; không fit trên test |

Ba fold nội bộ ở mục 5 chỉ là cơ chế học trọng số **bên trong train**. Nhánh validation cố định vẫn chỉ đánh giá trên 10 sequence val một lần với mô hình học từ 15 sequence train; không trộn 10 sequence này vào inner folds. Vì vậy “không OOF” trong mục tiêu người dùng chỉ nhánh đánh giá cố định, không có nghĩa cấm cross-validation nội bộ để học tham số.

T2/T5: Spearman ≥ 0,20 **và** AUROC ≥ 0,62. T3/T6: cận dưới CI 95% của chênh lệch AMOTA tại 140 bit/s > 0 với **cả bốn** baseline. T4/T7: điều kiện tương tự cho frontier chuẩn hóa trên khoảng rate đạt được chung. Không làm tròn số trước khi xét PASS. Không loại thêm sequence khó để cải thiện điểm.

`fixed_validation_and_oof_pass` chỉ true khi T2–T7 cùng PASS. `pdf_OOF_gates_pass` báo riêng T5–T7 theo PDF. `method_locked` r3 yêu cầu T0–T7 cùng PASS, nghiêm hơn điều kiện ba OOF gate trong hướng dẫn. T8 vẫn cần dữ liệu xác nhận độc lập thực sự mới; official val đã xem không đáp ứng điều kiện này.

## 8. Giới hạn và cách đọc kết quả

Các sequence development đã được xem ở r2 và các bản trước. R3 là vòng phát triển mới do người dùng yêu cầu, không phải tiếp tục một đăng ký xác nhận chưa từng nhìn dữ liệu. Không kết luận trước rằng cả hai nhánh sẽ PASS.

Sửa vận tốc làm thay đổi cả feature, nhãn và trajectory baseline, nên chênh lệch điểm r3–r2 không thể quy hết cho ensemble mới. Các bảng branch metrics r3 là chẩn đoán trên cùng nhãn đã sửa; nếu muốn tách đóng góp nhân quả của từng thay đổi cần ablation riêng được xác định trước, không lấy nhánh đẹp nhất từ kết quả để thay mô hình đã đăng ký.

Pipeline T0–T7 và số thứ tự gate là hai khái niệm khác nhau: stage T5 sinh phần lớn bằng chứng OOF cho gate T5–T7; stage T6 kiểm tra kênh truyền; stage T7 fit mô hình cuối và tổng hợp. Pipeline hoàn tất không đồng nghĩa mọi gate PASS.
