# Experiment Tests — Episode lifecycle

- **Motivation/Background**: Một episode phải phân biệt terminated và truncated.
- **Purpose**: Ghi test contract cho training orchestration.
- **Overview Pipeline**: Reset → action loop → transition → stop flag → history.
- **Detailed Plan**: max steps, terminal reward, truncation, history length và reproducibility.
- **References**: [`../README.md`](../README.md), [`../../src/contracts.py`](../../contracts.py).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

