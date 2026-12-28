# Lab 2 · Notebook FrozenLake

- **Motivation/Background**: N00–N15 trình bày ví dụ một bước, hai lần training minh họa và thực nghiệm so sánh E01.
- **Purpose**: Đọc báo cáo và xác minh các kết quả đã lưu.
- **Overview Pipeline**: N00–N05 thiết lập → N06–N09 thuật toán → N10–N15 so sánh và replay.
- **Detailed Plan**: Chọn kernel, xác minh các phiên dữ liệu và xử lý lỗi.
- **References**: [Cài đặt kernel](../README.md) · [Notebook](lab2_frozenlake.ipynb) · [Loader](../src/experiments/results.py) · [Bảng tương tác](policy.html)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-28T19:52:35+07:00

## Dữ liệu đầu vào

Giữ nguyên cấu trúc repository khi sao chép. Kernel có thể bắt đầu ở thư mục gốc hoặc thư mục notebook. N01 xác định `project_root` bằng cách tìm `src/lab/lab_2` trong các thư mục cha.

| Mục | Nguồn | Phạm vi |
|---|---|---|
| N07 | [Q-learning](../../../../experiments/runs/20261228_000310_961760_q_learning_demo/metrics/manifest.json) | 20.000 episode, seed 0, decay 0.999 |
| N09 | [SARSA](../../../../experiments/runs/20261228_035435_688472_sarsa_demo/metrics/manifest.json) | 20.000 episode, seed 0, decay 0.999 |
| N10–N15 | [E01](../../../../experiments/runs/20261228_160001_715441_m05_comparison/manifest.json) | 20 run, 400.000 episode training, 20.000 episode greedy evaluation |

E01 gồm một manifest và 20 bộ dữ liệu. Mỗi bộ có `q_table.npz`, `history.jsonl`, `diagnostics.jsonl` và `evaluation.jsonl`. N10 đối chiếu SHA-256 của manifest với phiên đã phân tích, sau đó kiểm tra đủ khóa, kích thước và checksum từng file. Đọc phiên hoàn chỉnh dùng thông tin nguồn ghi trong manifest. Khi tạo hoặc tiếp tục một phiên training, chương trình kiểm tra trạng thái Git và runtime hiện tại.

## Chạy lại và xử lý lỗi

**Run All** không chạy lại training. N15 đối chiếu số bước, reward và kết cục của episode đầu tiên từng run. Replay minh họa policy đã học trên băng trơn. Slippery OFF chỉ mô phỏng chuyển động.

| Triệu chứng | Cách xử lý |
|---|---|
| N01 hiển thị Python 3.11 hoặc thiếu thư viện | Chọn lại kernel `rl-lab2-312` theo [hướng dẫn](../README.md) rồi khởi động lại kernel. |
| N10 báo lệch phiên bản | Dùng đúng bản Gymnasium, NumPy, Matplotlib và ipykernel trong [requirements.txt](../requirements.txt). Khác bản vá Python 3.12 chỉ phát cảnh báo. Python 3.12.7 là bản dùng cho E01. |
| N07 hoặc N09 chỉ hiển thị hướng dẫn | Kiểm tra thư mục demo tương ứng và đường dẫn trong cell. |
| Thiếu manifest hoặc sai checksum | Đối chiếu với phiên gốc trong Git. Khôi phục đúng bộ dữ liệu vào một bản sao riêng trước khi chạy lại. Giữ nguyên checksum tham chiếu. |
| Hình 7 bị chặn bởi trình xem | Mở [policy.html](policy.html) trực tiếp trong trình duyệt. |

Các lệnh tạo run minh họa riêng nằm trong Phụ lục B của notebook. Một phiên training mới có manifest riêng và cần được phân tích riêng trước khi dùng để viết kết luận.
