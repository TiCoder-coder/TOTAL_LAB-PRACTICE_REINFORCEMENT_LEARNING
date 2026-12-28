# Lab 2 · Tests

- **Motivation/Background**: H01 cần kiểm chứng trước khi chuyển M02.
- **Purpose**: Liệt kê test M01.
- **Overview Pipeline**: Configuration → contracts → environment.
- **Detailed Plan**: Test và lệnh chạy.
- **References**: [M01 Detail](../../../../docs/plan/plan_detail/lab/lab2/plan_detail_nhat_m01.md)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-28T07:01:58+07:00

[Configuration tests](test_configuration.py) kiểm tra TC04 và seed-v1. [Contract tests](test_contracts.py) kiểm tra TC33. [Environment tests](test_environment.py) kiểm tra TC01, map 8×8 và runtime. Chạy `python -m pytest -q src/lab/lab_2/__tests__` từ root với môi trường Lab 2.

[HTML tests](test_html_visualize.py) kiểm tra escape dữ liệu động, bảng runtime và config, số ô bản đồ cùng các trường transition.

Bổ sung M02: [policies/tests/test_epsilon_greedy.py](../src/policies/tests/test_epsilon_greedy.py) (TC02, TC03, TC05–TC09) và [experiments/tests/test_history.py](../src/experiments/tests/test_history.py) (TC26, TC27). Chạy toàn bộ `python -m pytest -q src/lab/lab_2` từ root repo.

Bổ sung M03: [test Q-learning](test_q_learning.py) kiểm tra V03, self-loop, gamma 0, terminal/timeout, epsilon, Q qua reset và snapshot; [test workflow](test_q_learning_workflow.py) kiểm tra checkpoint/resume (kể cả ngắt giữa episode và lỗi ghi file), khóa writer, run hoàn tất, trace thật, artifact hỏng và tương thích history cũ nếu artifact local tồn tại. Các lượt train trong test chỉ dùng ngân sách ngắn, không phải lượt demo 20.000 episode.

Bổ sung M04: [test SARSA](test_sarsa.py) kiểm tra đầy đủ `TC14–TC20` và `TC25` (fixture V04 với `a'=1` → `0.19` và `a'=2` → `0.46`, không chọn lại `a'`, self-loop đọc Q trước khi ghi, action mới sau reset, đích/hố, timeout có/không bootstrap và tính tái lập). Chạy: `python -m pytest -q -p no:cacheprovider src/lab/lab_2/__tests__/test_sarsa.py --import-mode=importlib`.

Kết quả review hiện tại: **72 passed, 1 failed** cho toàn Lab 2 với `--import-mode=importlib`. Lỗi kế thừa ở [test cấu hình H01](../config/tests/test_experiment_config.py) gọi `ExperimentConfig.seed` trong khi config có `base_seeds`; chưa sửa ngoài phạm vi Viên.
