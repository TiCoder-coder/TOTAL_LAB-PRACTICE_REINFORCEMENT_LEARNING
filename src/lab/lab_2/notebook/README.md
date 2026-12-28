# Lab 2 · Notebook

- **Motivation/Background**: Một notebook chung trình bày bài Lab 2.
- **Purpose**: Hướng dẫn đọc notebook N00–N07 và chạy demo M03 theo lệnh tường minh của người dùng.
- **Overview Pipeline**: N00 → N01 → N02 → N03 → N04 → N05 → N06 → N07.
- **Detailed Plan**: Kernel, khảo sát môi trường, policy, epsilon decay, phép cập nhật Q-learning và đọc artifact demo.
- **References**: [M01 Detail](../../../../docs/plan/plan_detail/lab/lab2/plan_detail_nhat_m01.md), [M03 Detail](../../../../docs/plan/plan_detail/lab/lab2/plan_detail_vien_m03.md), [CLI demo](../src/algorithms/run_q_learning_demo.py)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-28T07:28:37+07:00

[Notebook](lab2_frozenlake.ipynb) có N00–N09. Chọn kernel Python với [requirements](../requirements.txt), chạy các cell theo thứ tự. Source N00–N05 của Nhật/Minh và N06–N07 của Viên giữ nguyên; N08–N09 thuộc Lạc (M04 SARSA: kiểm chứng V04 bằng `sarsa_renderer.py`, N09 đọc artifact run 20.000 episode `experiments/runs/20261228_035435_688472_sarsa_demo/` kèm bản đồ lưới 4×4 mũi tên policy, trace 2 bước và phân tích C02).

N01–N02 dùng [HTML visualization](../src/html_visualize/README.md). N06–N07 dùng [renderer Q-learning riêng](../src/algorithms/q_learning_renderer.py), kế thừa stylesheet và hàm bảng chung. N06 trình bày V03; N07 đọc run qua [loader](../src/algorithms/run_q_learning_demo.py), hiển thị K10/K11, Q-table, bản đồ greedy, goal rate và trace C01 nếu có. Jupyter có thể cần Trust Notebook để hiển thị CSS đã lưu.

`RUN_DIR` tương đối được giải từ `project_root` do N01 tìm ra; dùng được khi kernel bắt đầu ở root hoặc thư mục notebook. Khi run chưa có trên máy, N07 hiện hướng dẫn. Khi artifact có dữ liệu sai/thiếu hoặc chưa hoàn tất, loader báo lỗi thay vì hiển thị số liệu không đáng tin.

[Run v2 đang chọn](../../../../experiments/runs/20261228_000310_961760_q_learning_demo/) được chia sẻ trên nhánh `lab2.v4`: 20.000 episode, checkpoint mỗi episode, log và trace C01. Sau khi pull, N07 đọc run này mà không cần huấn luyện lại; dùng kernel Python 3.11 có đúng dependency. History, Q và diagnostics trùng run cũ cùng config/seed. Khi tạo run khác trong terminal, thay RUN_DIR bằng thư mục script in ra; không ghi đè run mẫu. Run All chỉ đọc kết quả. N00–N07 đã clean-run từ root và thư mục notebook, mỗi code cell có một HTML output, không có error output. Xem [cách chạy và resume](../src/algorithms/README.md), [hồ sơ M03](../../../../docs/plan/plan_before_process/lab/lab2/pre_process_vien_m03.md).
