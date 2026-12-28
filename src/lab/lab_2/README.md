# Lab 2 · Q-learning và SARSA trên FrozenLake

- **Motivation/Background**: Nhóm so sánh hai thuật toán trên FrozenLake-v1 với Slippery bật.
- **Purpose**: Cài đặt kernel, đọc dữ liệu đã lưu và tái hiện báo cáo E01.
- **Overview Pipeline**: Cài đặt → N00–N09 → Kiểm tra E01 → N10–N15.
- **Detailed Plan**: Môi trường Python, lệnh cài đặt, kiểm thử và xử lý lỗi.
- **References**: [Notebook](notebook/lab2_frozenlake.ipynb) · [Dữ liệu và replay](notebook/README.md) · [Dependencies](requirements.txt) · [Master Plan](../../../docs/plan/plan_overview/lab/lab2/plan_overview.md)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-28T19:52:35+07:00

## Môi trường thực nghiệm

E01 dùng **Python 3.12.7**. Để đọc kết quả, chọn Python 3.12.x và cài các phiên bản trong `requirements.txt`. Tệp này ghim các thư viện trực tiếp. Phiên bản của thư viện phụ thuộc gián tiếp có thể khác giữa các máy.

Chạy các lệnh bên dưới từ thư mục gốc repository. Dùng thư mục `.venv-lab2` riêng cho bài thực hành. Nếu đã có môi trường Python 3.11 ở đường dẫn đó, chọn một tên thư mục mới trong các lệnh. Kernel `rl-lab2-312` được đăng ký riêng với kernel cũ `rl-lab2`.

### macOS và Linux

```bash
python3.12 -m venv .venv-lab2
.venv-lab2/bin/python -m pip install -r src/lab/lab_2/requirements.txt
.venv-lab2/bin/python -m pip check
.venv-lab2/bin/python -m ipykernel install --user --name rl-lab2-312 --display-name "Python 3.12 (RL Lab 2)"
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv-lab2
.venv-lab2\Scripts\python.exe -m pip install -r src/lab/lab_2/requirements.txt
.venv-lab2\Scripts\python.exe -m pip check
.venv-lab2\Scripts\python.exe -m ipykernel install --user --name rl-lab2-312 --display-name "Python 3.12 (RL Lab 2)"
```

### Môi trường tạo bằng uv

Nếu dùng uv thay cho venv và pip, có thể tạo môi trường bằng `uv venv --python 3.12.7 .venv-lab2`. Trên macOS và Linux, cài bằng `uv pip install --python .venv-lab2/bin/python -r src/lab/lab_2/requirements.txt`, kiểm tra bằng `uv pip check --python .venv-lab2/bin/python`, rồi đăng ký kernel như trên.

## Chạy và kiểm thử

1. Mở [lab2_frozenlake.ipynb](notebook/lab2_frozenlake.ipynb) trong VS Code có hỗ trợ Jupyter hoặc trong Jupyter đã cài sẵn. Chọn **Python 3.12 (RL Lab 2)**. Nếu VS Code hiển thị danh sách interpreter, chọn Python trong môi trường vừa tạo.
2. Khởi động lại kernel, chọn **Run All**. N01 hiển thị Python và thư viện thực tế. N10 so sánh với runtime gốc và kiểm tra dữ liệu. N15 tái hiện episode greedy đầu tiên của mỗi run.
3. Để chạy bộ test từ root trên macOS và Linux, dùng `.venv-lab2/bin/python -m pytest -q -rs src/lab/lab_2`. Trên Windows thay đường dẫn executable bằng `.venv-lab2\Scripts\python.exe`. Các test tạo phiên training mới cần Git và một repository có HEAD.

[Hướng dẫn notebook](notebook/README.md) mô tả ba phiên dữ liệu, các bước xử lý lỗi và giới hạn của replay.
