# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Giải thích các khái niệm và hàm (như `_binary_prf`, `box_area`, Sim2Real), hỗ trợ cài đặt pipeline trong `starter/*.py`, thiết kế hàm `build_v2_recipe` và tổng hợp số liệu báo cáo.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): Đã đọc và kiểm tra trực tiếp logic xử lý ca biên `x2 <= x1` hoặc `y2 <= y1` của `box_area` trong `starter/label_trust.py`, yêu cầu viết tường minh điều kiện kiểm tra theo đúng docstring và tự kiểm chứng toàn bộ bằng `python run.py check CP1..CP5`, `python evaluate.py` (đạt 70.0/70.0 điểm public) và `python run.py all`.
