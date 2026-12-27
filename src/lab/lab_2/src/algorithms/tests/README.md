# Algorithm Tests — TD learning invariants

- **Motivation/Background**: Sai TD target làm sai toàn bộ kết quả học.
- **Purpose**: Định nghĩa fixture nhỏ để kiểm tra Q-learning/SARSA.
- **Overview Pipeline**: Fixture transition → target calculation → Q update → episode history.
- **Detailed Plan**: Terminal target, non-terminal target, alpha/gamma bounds và deterministic seed.
- **References**: [`../README.md`](../README.md), [`../../contracts.py`](../../contracts.py).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

