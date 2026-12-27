# Lab 2 · HTML visualization

- **Motivation/Background**: Notebook cần trình bày dữ liệu môi trường bằng HTML thống nhất.
- **Purpose**: Tập trung theme, bảng và chú thích cho N01–N02.
- **Overview Pipeline**: Dữ liệu Python → renderer → HTML → notebook display.
- **Detailed Plan**: Theme, API và cách mở rộng.
- **References**: [Notebook](../../notebook/lab2_frozenlake.ipynb)
- **Created**: 2026-12-27T16:30:00+07:00
- **Last Updated**: 2026-12-27T16:30:00+07:00

[theme.py](theme.py) chứa CSS giới hạn trong `.rl2`, gradient xanh dương–trắng, layout responsive và hover có hỗ trợ reduced motion. [renderers.py](renderers.py) chứa bảng dùng chung, metric cards, chú thích, bản đồ và các hàm `render_runtime`, `render_environment`. Hàm trả chuỗi HTML, bên notebook gọi `display(HTML(...))`. Giá trị động được escape trước khi đưa vào HTML.

N01 hiển thị runtime, toàn bộ config và seed. N02 hiển thị metadata, bản đồ theo kích thước thật và transition do notebook thu thập. Thêm bảng hoặc section mới qua renderer dùng chung và theme, giữ phần tính toán dữ liệu ở module nghiệp vụ hoặc cell điều phối. Các bảng hỗ trợ cuộn ngang, tiêu đề cột và caption. Jupyter có thể yêu cầu Trust Notebook để hiển thị CSS của output lưu sẵn.
