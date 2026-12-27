# Notebook Tests — Kiểm tra cấu trúc notebook

- **Motivation/Background**: Notebook là lớp orchestration, cần giữ đúng section và thứ tự thực thi.
- **Purpose**: Kiểm tra tĩnh các section N00–N02 và metadata notebook.
- **Overview Pipeline**: Đọc JSON notebook → kiểm tra cells/labels → xác nhận source references.
- **Detailed Plan**: N00 introduction, N01 runtime/dependencies, N02 FrozenLake reset/step.
- **References**: [`../README.md`](../README.md), [`../lab2_frozenlake.ipynb`](../lab2_frozenlake.ipynb).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-27

