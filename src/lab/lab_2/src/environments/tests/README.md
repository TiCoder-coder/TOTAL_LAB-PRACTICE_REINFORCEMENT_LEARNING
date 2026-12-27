# Environment Tests — FrozenLake boundary

- **Motivation/Background**: Gymnasium API trả về tuple và flags cần được giữ nguyên.
- **Purpose**: Mô tả test cho metadata, reset determinism và step contract.
- **Overview Pipeline**: Factory → inspect → reset → step → close.
- **Detailed Plan**: Space types, map size, seed reproducibility, reward và terminated/truncated flags.
- **References**: [`../README.md`](../README.md), [`../factory.py`](../factory.py).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

