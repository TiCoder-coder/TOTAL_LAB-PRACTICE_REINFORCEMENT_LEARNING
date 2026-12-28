# Visualization — Learning curves và diagnostics

- **Motivation/Background**: Learning curves giúp đọc convergence và variance của training.
- **Purpose**: Tách plotting/diagnostic presentation khỏi algorithm và notebook.
- **Overview Pipeline**: History/metrics → figure/table → HTML or report asset.
- **Detailed Plan**: Return curve, rolling mean, success rate, episode length, labels và reproducible styling.
- **References**: [`../README.md`](../README.md), [`../html_visualize/README.md`](../html_visualize/README.md), [`../../reports/README.md`](../../reports/README.md).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-28T20:26:56+07:00

[learning_curves.py](learning_curves.py) vẽ so sánh thuật toán và decay. [report.py](report.py) trình bày số liệu E01. [terminal.py](terminal.py) hiển thị tiến độ theo worker. Xem [test](../../__tests__/test_visualization.py).
