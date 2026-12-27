# Environments — FrozenLake factory

- **Motivation/Background**: Environment là boundary giữa agent và dynamics của FrozenLake.
- **Purpose**: Chuẩn hóa creation, metadata, reset và step semantics.
- **Overview Pipeline**: Config → `gym.make` → metadata inspection → reset(seed) → step(action).
- **Detailed Plan**: Map id, observation/action spaces, slippery mode, termination/truncation và close lifecycle.
- **References**: [`../README.md`](../README.md), [`./factory.py`](./factory.py), [`../../notebook/lab2_frozenlake.ipynb`](../../notebook/lab2_frozenlake.ipynb).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

