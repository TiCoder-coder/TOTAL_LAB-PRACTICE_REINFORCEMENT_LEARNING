# Experiments — Training orchestration

- **Motivation/Background**: Experiment loop cần lưu đủ state để tái lập và phân tích.
- **Purpose**: Điều phối episodes, training history và run metadata.
- **Overview Pipeline**: Config → environment → policy → training loop → history → evaluation.
- **Detailed Plan**: Episode lifecycle, seed streams, stopping criteria, checkpoint schema và provenance.
- **References**: [`../README.md`](../README.md), [`../algorithms/README.md`](../algorithms/README.md), [`../../notebook/README.md`](../../notebook/README.md).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

