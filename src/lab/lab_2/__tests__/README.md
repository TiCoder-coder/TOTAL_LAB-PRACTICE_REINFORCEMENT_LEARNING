# Lab 2 · Tests

- **Motivation/Background**: H01 cần kiểm chứng trước khi chuyển M02.
- **Purpose**: Liệt kê test M01.
- **Overview Pipeline**: Configuration → contracts → environment.
- **Detailed Plan**: Test và lệnh chạy.
- **References**: [M01 Detail](../../../../docs/plan/plan_detail/lab/lab2/plan_detail_nhat_m01.md)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-27T16:11:21+07:00

[Configuration tests](test_configuration.py) kiểm tra TC04 và seed-v1. [Contract tests](test_contracts.py) kiểm tra TC33. [Environment tests](test_environment.py) kiểm tra TC01, map 8×8 và runtime. Chạy `python -m pytest -q src/lab/lab_2/__tests__` từ root với môi trường Lab 2.

[HTML tests](test_html_visualize.py) kiểm tra escape dữ liệu động, bảng runtime và config, số ô bản đồ cùng các trường transition.

Bổ sung M02: [policies/tests/test_epsilon_greedy.py](../src/policies/tests/test_epsilon_greedy.py) (TC02, TC03, TC05–TC09) và [experiments/tests/test_history.py](../src/experiments/tests/test_history.py) (TC26, TC27). Chạy toàn bộ `python -m pytest -q src/lab/lab_2` từ root repo.
