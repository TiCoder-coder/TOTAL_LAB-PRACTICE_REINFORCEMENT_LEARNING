# Policy Tests — Action selection invariants

- **Motivation/Background**: Policy test sai có thể làm sai training dù Q update đúng.
- **Purpose**: Kiểm tra action hợp lệ, seed và epsilon behavior.
- **Overview Pipeline**: Fixed Q row → policy selection → repeated samples → assertions.
- **Detailed Plan**: Greedy argmax, tie-breaking, epsilon bounds, valid action space và reproducibility.
- **References**: [`../README.md`](../README.md), [`../../algorithms/README.md`](../../algorithms/README.md).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

