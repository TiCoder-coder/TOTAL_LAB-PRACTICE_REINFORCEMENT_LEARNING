# Mã nguồn dự kiến

- `environments/` Tạo FrozenLake và kiểm tra không gian state, action.
- `policies/` Chọn hành động ε-greedy và xử lý các giá trị Q bằng nhau.
- `algorithms/` Tách Q-learning và SARSA để kiểm tra từng quy tắc cập nhật.
- `experiments/` Điều phối episode, lịch ε, seed và các lượt so sánh.
- `evaluation/` Đánh giá greedy với Q cố định, đếm thắng, hố và hết giờ.
- `visualization/` Tổng hợp dữ liệu theo seed và vẽ learning curve.

Các module dùng hợp đồng dữ liệu chung. Notebook gọi các hàm thực nghiệm. Thuật toán không phụ thuộc notebook hoặc biểu đồ.
