# Experiments — Training orchestration

- **Motivation/Background**: Experiment loop cần lưu đủ state để tái lập và phân tích.
- **Purpose**: Kiểm chứng training history và tổng hợp tỉ lệ về đích trượt theo cửa sổ.
- **Overview Pipeline**: Config → environment → policy → training loop → history → evaluation.
- **Detailed Plan**: validate_history từ chối sai RunKey hoặc episode không liên tục từ 1; summarize trả CurveSeries với E − W + 1 điểm, từ chối W > E.
- **References**: [`../README.md`](../README.md), [`../algorithms/README.md`](../algorithms/README.md), [`../../notebook/README.md`](../../notebook/README.md).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-28T20:26:56+07:00


[history.py](history.py) triển khai `validate_history` và `summarize` (TC26, TC27). Kiểm chứng tại [tests/test_history.py](tests/test_history.py).

[comparison.py](comparison.py) điều phối từng khóa và [results.py](results.py) đọc, ghi, xác minh artifact. Từ root, chạy `python -m src.lab.lab_2.src.experiments.comparison --workers 4` để tạo phiên mới. Thêm `--benchmark` để chạy thử bốn khóa hoặc `--resume <thư_mục_phiên>` để tiếp tục phiên dở cùng cấu hình. Để xem lại E01, mở notebook theo hướng dẫn ở trên.
