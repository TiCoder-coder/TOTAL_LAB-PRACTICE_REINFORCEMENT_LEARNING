# Source Tests — Shared contracts

- **Motivation/Background**: Source modules communicate through stable records and protocols.
- **Purpose**: Kiểm tra invariant chung trước khi kiểm tra từng module.
- **Overview Pipeline**: Contract → module producer → consumer → evaluation.
- **Detailed Plan**: Dataclass equality, required fields, transition semantics và seed identity.
- **References**: [`../README.md`](../README.md), [`../contracts.py`](../contracts.py).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

