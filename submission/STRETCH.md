# Phần mở rộng (Stretch) · Lab Day 27 (`t4d27`)

- **MSHV:** `2A202604111`
- **Mã nguồn:** [stretch/tune_trust.py](../stretch/tune_trust.py), [stretch/hard_mining.py](../stretch/hard_mining.py)

## ST1 · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay

Chạy `.venv/bin/python stretch/tune_trust.py`, quét lưới `min_iou` trong `[0.40, 0.75]` (bước `0.05`) và `min_score` trong `[0.35, 0.70]` (bước `0.05`) trên 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) với điều kiện `clean_precision_kept >= 0.98`:

| Cấu hình | `kept` (sau Trust) | `kept` (sau Dedup) | `clean_precision_kept` | `selected_alpha` | `night_rain_recall` | `day_clear_f1` |
|---|---|---|---|---|---|---|
| Mặc định `(0.60, 0.55)` | `419` | `289` | `1.0000` | `0.45` | `1.0000` | `0.9615` |
| Tối ưu trên lưới `(0.70, 0.70)` | `419` | `289` | `1.0000` | `0.45` | `1.0000` | `0.9615` |

- **Nhận xét:** Có 64 tổ hợp trên lưới đều đạt `clean_precision_kept = 1.0000` và giữ tối đa `419` mẫu. Trên gói dữ liệu `2A202604111`, ranh giới giữa mẫu sạch và mẫu ảo giác tách biệt đủ rõ nên ngưỡng mặc định `(0.60, 0.55)` đã nằm đúng vùng tối ưu (`Δ night_rain_recall = +0.0000`).

## ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm 50 % ngân sách

Chạy `.venv/bin/python stretch/hard_mining.py`, từ `696` mẫu tổng hợp đã làm sạch (`289` `gen_pool` + `407` `sim_dr`), giữ lại `50 %` (`348` mẫu) theo hai cách: **chọn ngẫu nhiên 50 %** (`seed=42`) và **hard-mining 50 %** (`|p_v1 - 0.5|` nhỏ nhất):

| `alpha` | Random 50 % `night_rain_recall` | Hard-mining 50 % `night_rain_recall` | Random 50 % `day_clear_f1` | Hard-mining 50 % `day_clear_f1` |
|---|---|---|---|---|
| `0.00` | `0.5333` | `0.5333` | `0.9834` | `0.9834` |
| `0.10` | `0.8833` | `0.8667` | `0.9778` | `0.9778` |
| `0.20` | `0.9667` | `0.9000` | `0.9751` | `0.9806` |
| `0.30` | `0.9833` | `0.9667` | `0.9724` | `0.9749` |
| `0.45` | `0.9833` | `0.9833` | `0.9642` | `0.9778` |
| `0.65` | `1.0000` | `1.0000` | `0.9418` | `0.9638` |
| `0.85` | `1.0000` | `1.0000` | `0.8876` | `0.9337` |

- **Nhận xét:**
  - Ở `α` thấp (`0.10–0.30`), chọn ngẫu nhiên nhỉnh hơn nhẹ về `night_rain_recall` (`0.9667` vs `0.9000` tại `α = 0.20`) vì hard-mining chỉ tập trung vào vùng biên `p ≈ 0.5`, thiếu bớt mẫu đặc trưng rõ của ca đêm mưa.
  - Ở `α` trung bình đến cao (`0.45–0.85`), **hard-mining 50 % đạt `night_rain_recall` tương đương (`0.9833`–`1.0000`) nhưng bảo vệ `day_clear_f1` tốt hơn rõ rệt** (`0.9778` vs `0.9642` tại `α = 0.45`, và `0.9337` vs `0.8876` tại `α = 0.85`), giúp giảm hiện tượng quên nhóm ban ngày khi tăng tỷ lệ dữ liệu tổng hợp.
