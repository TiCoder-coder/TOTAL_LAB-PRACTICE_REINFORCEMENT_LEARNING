# Lab 2 · Source

- **Motivation/Background**: Lab 2 chia code thành các module bàn giao tuần tự.
- **Purpose**: Mô tả source M01 và các mốc sau.
- **Overview Pipeline**: Contracts → config → environment.
- **Detailed Plan**: API hiện có và phần kế tiếp.
- **References**: [Master Plan](../../../../docs/plan/plan_overview/lab/lab2/plan_overview.md)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-27T16:11:21+07:00

[contracts.py](contracts.py) định nghĩa D01–D13. [factory.py](environments/factory.py) cung cấp `make_env`, `inspect_env` và `get_runtime_report`. Bên gọi đóng môi trường sau khi dùng. Các module bên dưới được phân công cho M02–M05.

[html_visualize](html_visualize/README.md) chứa theme, bảng, chú thích và renderer HTML cho notebook N01–N02. Phần trình bày gọi trên runtime và metadata đã thu thập.

- `environments/` Tạo FrozenLake và kiểm tra không gian state, action.
- `policies/` Chọn hành động ε-greedy và xử lý các giá trị Q bằng nhau.
- `algorithms/` Tách Q-learning và SARSA để kiểm tra từng quy tắc cập nhật.
- `experiments/` Điều phối episode, lịch ε, seed và các lượt so sánh.
- `evaluation/` Đánh giá greedy với Q cố định, đếm thắng, hố và hết giờ.
- `visualization/` Tổng hợp dữ liệu theo seed và vẽ learning curve.

Các module dùng hợp đồng dữ liệu chung. Notebook gọi các hàm thực nghiệm. Thuật toán không phụ thuộc notebook hoặc biểu đồ.
