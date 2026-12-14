# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604111
- **Họ và tên:** Phạm Ngọc Long
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng cao giả tạo** so với thực tế, vì các khung hình trong cùng một cảnh video rất giống nhau; chia ngẫu nhiên khiến train và val có nhiều khung gần trùng, model dễ "học vẹt" bối cảnh cũ. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Mình đoán Recall đêm mưa có thể **tăng nhẹ** nhờ có thêm ảnh đêm mưa nhưng không ổn định (hoặc thậm chí giảm nếu nhãn sai quá nhiều), còn Recall ban ngày có thể **giảm nhẹ** vì model bị nhiễu bởi các nhãn ảo giác. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không**. Nhân bản chỉ lặp lại đúng 24 mẫu cũ nên không tạo ra thông tin hay biến thể mới nào, chỉ làm tăng nguy cơ model học thuộc (overfit) 24 khung hình đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Cách **thêm nhiễu khớp thống kê của log đêm mưa thật** sẽ tốt hơn, vì nhiễu quá rộng (±340 %, rớt 78 %) có thể làm méo hoàn toàn đặc trưng vật thể, trong khi bám theo thống kê thật giúp dữ liệu mô phỏng gần với môi trường thực tế hơn. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | **Recall / F1 của nhóm ban ngày (`day_clear`)** trên tập kiểm định thật sẽ giảm rõ rệt, cảnh báo model đang quên dữ liệu ban ngày vì bị áp đảo bởi dữ liệu tổng hợp đêm mưa. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = `0.988889` (`98,89 %`), đêm mưa `night_rain` = `0.533333` (`53,33 %`), `macro_recall` = `0.863889` (`86,39 %`).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = `0.863636` (`86,36 %`), độ thổi phồng `optimism_gap` = `+0.330303` (`+33,03 %`).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Trong `honest_split`, `day_clear` chiếm đa số (360/612 mẫu) với recall 98,89 % nên kéo `overall` recall lên `0.8954`, che khuất việc `night_rain` (120 mẫu) chỉ đạt `0.5333`. Còn ở `leaky_split`, 100 % khung kiểm định (432/432 khung thuộc 216 cảnh) bị rò rỉ từ tập train nên `night_rain` bị thổi phồng giả tạo lên `0.8636`.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | `640` | Nguồn AI sinh có điều kiện cho ca đêm mưa |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | `221` bị loại (`73` thiếu vật + `73` lệch hộp + `75` vật ma) / còn `419` (`65,47 %`) | Precision mẫu sạch trên tập kiểm tay = `1.0` (`100 %`, 42/42 mẫu giữ đều sạch, loại 100 % mẫu bẩn) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | `130` bị loại (`25` rò rỉ val + `105` trùng lặp) / còn `289` | Tiếp tục lọc theo ngân sách thông tin còn `140` mẫu hữu ích nhất |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `215.27` | So với số lượt danh nghĩa = `852.0` (chỉ tương đương ~`25,3 %` thông tin độc lập) |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = `0.191964` (`19,20 %`), khoảng cách chuẩn L2 `mean_l2_gap` = `9.705142`.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): `real_only` chỉ đạt `night_rain` `0.5333` (`day_clear` `0.9889`); `raw_sim` kéo `night_rain` lên `0.7333` nhưng làm `day_clear` sập còn `0.6111` (F1 `0.6647`) do lệch miền; `wide_dr` giữ `day_clear` `0.9778` nhưng `night_rain` chỉ đạt `0.7000` vì nhiễu quá rộng; `targeted_dr` đạt `night_rain` `0.9833` và giữ `day_clear` `0.9778` (F1 `0.9724`, `macro_recall` `0.9667`).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = `0.45`; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): `[0.85]` (tại `α = 0.85`, `day_clear_f1` tụt xuống `0.89011 < 0.943425` và `day_clear_recall` tụt còn `0.9000`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = `0.5` (FPR ban ngày = `0.05`), sai số hiệu chuẩn `ECE` = `0.047369`.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = `0.533333` (`53,33 %`), F1 ban ngày = `0.983425`.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = `0.633333` (`63,33 %`), F1 ban ngày = `0.796703`.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = `1.0` (`100 %`), F1 ban ngày = `0.961538`.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì `corrupted_synth_test_recall` tăng liên tục tới `0.9805` ở `α = 0.85` do tập kiểm tra bị lẫn dữ liệu tổng hợp cùng phân phối với tập train; nếu tin theo đường này sẽ chọn `α = 0.85` và làm model quên nặng nhóm ban ngày thật (`day_clear_f1` tụt còn `0.8901`).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? `B1` (`optimism_gap` trong `starter/audit.py`) trừ ngược `honest - leaky` làm đảo dấu độ thổi phồng; `B2` (`box_area` trong `starter/label_trust.py`) không kẹp `x2 <= x1` / `y2 <= y1` về `0.0` khiến hộp suy biến hai chiều âm nhân nhau thành dương; `B3` (`channel_mean_std` trong `starter/sim_adapt.py`) tính mean/std gộp toàn ma trận thay vì từng kênh làm sai lệch chuẩn hóa miền; `B4` (`expected_calibration_error` trong `starter/mixing.py`) trung bình cộng đều các bin thay vì nhân trọng số `n_b / N` làm méo ECE khi có bin thưa.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): Các dự đoán 1, 3, 4 và 5 đều đúng hướng: chia sai theo khung thổi phồng `night_rain` thêm `+0.3303` (53,33 % → 86,36 %); oversample ×15 từ 24 khung chỉ đạt `ESS = 215.27` so với `852.0` lượt danh nghĩa; `targeted_dr` vượt xa `wide_dr` trên `night_rain` (`0.9833` vs `0.7000`); và ở `α = 0.85`, `day_clear_f1` tụt mạnh xuống `0.8901` và bị loại. Riêng dự đoán 2 lệch ở mức độ ảnh hưởng: trộn bừa `gen_pool` chưa lọc (`α = 0,30`) không chỉ làm ban ngày giảm nhẹ mà làm `day_clear_f1` sập mạnh từ `0.9834` xuống `0.7967` do nhãn ảo giác kéo lệch ranh giới quyết định.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Đưa `results/candidate_v2.json` vào kiểm thử vòng kín / phát lại nhật ký (log replay) trên luồng video thật độc lập, đặc biệt theo dõi sát tỷ lệ báo động giả `day_clear_fpr` (đang chạm mốc `0.05`) và hiệu năng nhóm `night_clear` (`0.8667`) trước khi duyệt phát hành.
