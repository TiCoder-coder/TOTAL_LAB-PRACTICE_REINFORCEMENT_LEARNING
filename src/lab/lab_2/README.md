# Lab 2 · FrozenLake

- **Motivation/Background**: Lab 2 học tabular TD control trên FrozenLake.
- **Purpose**: Hướng dẫn tái lập phần H01.
- **Overview Pipeline**: Config → contracts → environment → notebook N00–N02.
- **Detailed Plan**: Cài đặt, chạy test, đọc notebook và giới hạn hiện tại.
- **References**: [Master Plan](../../../docs/plan/plan_overview/lab/lab2/plan_overview.md) · [M01](../../../docs/plan/plan_detail/lab/lab2/plan_detail_nhat_m01.md)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-27T16:11:21+07:00

M01 hiện có [ExperimentConfig](config/experiment_config.py), [contracts](src/contracts.py), [factory](src/environments/factory.py), [test](./__tests__/README.md) và [notebook](notebook/lab2_frozenlake.ipynb) N00–N02. M02–M05 sẽ bổ sung policy, trainer, evaluation và hình.

Từ root repo, dùng Python 3.11 và tạo virtualenv. Trên macOS/Linux:

```sh
python3.11 -m venv .venv-lab2
.venv-lab2/bin/python -m pip install -r src/lab/lab_2/requirements.txt
.venv-lab2/bin/python -m pytest -q src/lab/lab_2/__tests__
.venv-lab2/bin/python -m ipykernel install --user --name rl-lab2 --display-name 'Python 3.11 (RL Lab 2)'
```

Trên Windows, dùng `py -3.11 -m venv .venv-lab2` và thay `.venv-lab2/bin/python` bằng `.venv-lab2\\Scripts\\python.exe`.

Mở notebook từ root bằng kernel vừa tạo, chạy N00–N02 theo thứ tự. N01 in interpreter và phiên bản thật. N02 đọc bản đồ 4×4, 16 state, 4 action, horizon 100 và ba ví dụ reset/step. Các output này là bằng chứng khảo sát môi trường, chưa có training hay policy evaluation.
