# Notebook Tests — Kiểm tra cấu trúc notebook

- **Motivation/Background**: Notebook là lớp orchestration, cần giữ đúng section và thứ tự thực thi.
- **Purpose**: Kiểm tra tĩnh các section N00–N15 và metadata notebook.
- **Overview Pipeline**: Đọc JSON notebook → kiểm tra cells/labels → xác nhận source references.
- **Detailed Plan**: N00 introduction, N01 runtime/dependencies, N02 FrozenLake và báo cáo E01 N10–N15.
- **References**: [`../README.md`](../README.md), [`../lab2_frozenlake.ipynb`](../lab2_frozenlake.ipynb).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-28T20:26:56+07:00

Chạy `python -m pytest -q src/lab/lab_2/notebook/tests` từ root. [Test tĩnh](test_notebook_sections.py) đọc output đã lưu. Kiểm tra thực thi riêng bằng cách khởi động lại kernel và chạy tất cả cell theo thứ tự.
