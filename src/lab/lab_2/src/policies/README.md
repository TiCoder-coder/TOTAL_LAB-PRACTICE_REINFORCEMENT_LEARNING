# Policies — Action selection

- **Motivation/Background**: Policy quyết định exploration/exploitation trong FrozenLake.
- **Purpose**: Khởi tạo Q-table, chọn action ε-greedy với uniform_max và lịch ε-decay.
- **Overview Pipeline**: Observation/state → policy distribution → action → environment step.
- **Detailed Plan**: init_q cấp phát ma trận S × A float64 toàn 0; choose_action dùng RNG bên gọi, u < ε bốc đều trên toàn bộ action, ngược lại bốc đều trong tập cực đại; next_epsilon áp dụng max(floor, ε × decay).
- **References**: [`../README.md`](../README.md), [`../algorithms/README.md`](../algorithms/README.md), [`../../config/README.md`](../../config/README.md).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27


[epsilon_greedy.py](epsilon_greedy.py) triển khai `init_q`, `choose_action`, `next_epsilon` (TC02, TC03, TC05–TC09). Kiểm chứng tại [tests/test_epsilon_greedy.py](tests/test_epsilon_greedy.py).
