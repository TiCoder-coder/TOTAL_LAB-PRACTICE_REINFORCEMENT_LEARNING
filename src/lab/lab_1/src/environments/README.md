# environments/ — Tạo và khám phá Gymnasium Environment

- **Motivation/Background**: Mọi tầng khác (episode runner, sampling, evaluation, visualization) đều cần một Gymnasium environment được tạo nhất quán với cấu hình. Gom việc tạo và introspection vào một chỗ duy nhất tránh mỗi module tự gọi `gym.make` với tham số khác nhau.
- **Purpose**: Định nghĩa điểm vào duy nhất để tạo environment (`factory.py`) và đọc thuộc tính của environment cùng runtime report (`inspection.py`).
- **Overview Pipeline**: `EnvironmentConfig` → `make_environment` → `gym.Env` → `inspect_environment` → `EnvironmentInfo`.
- **Detailed Plan**: Trách nhiệm; file; API; kiểu dữ liệu; validation; lỗi; mở rộng.
- **References**: [`factory.py`](factory.py), [`inspection.py`](inspection.py), [`contracts.py`](../contracts.py), [`environment_config.py`](../../config/environment_config.py).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Trách nhiệm

Package này là **chủ sở hữu duy nhất** của việc tạo Gymnasium environment trong Lab 1. Không module nào khác được gọi `gym.make` trực tiếp cho luồng thí nghiệm canonical.

Ranh giới:

- Được: import `gymnasium`, `EnvironmentConfig`, shared contracts.
- Không được: import solver, evaluation, visualization hay notebook.
- Không được: chứa vòng lặp episode (thuộc `experiments/episode_runner.py`).

## 2. Danh sách file

| File | Vai trò |
|---|---|
| [`factory.py`](factory.py) | Tạo `gym.Env` từ `env_id` và `EnvironmentConfig` |
| [`inspection.py`](inspection.py) | Runtime report và metadata của environment |

## 3. factory.py

### `make_environment(env_id: str, config: EnvironmentConfig) -> gym.Env`

Cách làm, theo thứ tự kiểm tra:

1. `env_id` phải nằm trong `config.env_ids`, nếu không ném `ValueError`.
2. Đọc `max_episode_steps` từ `config.max_episode_steps_by_env[env_id]`; thiếu key thì ném `ValueError`.
3. Lấy `environment_kwargs` riêng của env (mặc định `{}`).
4. Từ chối nếu kwargs chứa `render_mode` hoặc `max_episode_steps` (factory đã quản lý hai tham số này) để tránh truyền trùng.
5. Gọi `gym.make(env_id, render_mode=..., max_episode_steps=..., **options)`.

Hàm này không đóng environment; người gọi chịu trách nhiệm `env.close()` (thường trong `finally`).

## 4. inspection.py

| Hàm | Input | Output | Việc làm |
|---|---|---|---|
| `get_runtime_report()` | — | `RuntimeReport` | Đọc exact pins trong `requirements.txt`, so với phiên bản package đang cài, liệt kê mismatch |
| `inspect_environment(env_id, config)` | `env_id`, `EnvironmentConfig` | `EnvironmentInfo` | Tạo env headless (`render_mode=None`) rồi đọc metadata, luôn `close()` trong `finally` |
| `collect_environment_infos(config)` | `EnvironmentConfig` | `tuple[EnvironmentInfo, ...]` | Gọi `inspect_environment` cho mọi env trong `config.env_ids` |
| `_read_environment_info(env_id, env)` | `env_id`, env đã tạo | `EnvironmentInfo` | Đọc spaces, tên/đơn vị observation, action, reward/termination/truncation rule |

### 4.1 get_runtime_report

- Đường dẫn pin: `Path(__file__).resolve().parents[2] / "requirements.txt"` (tức `src/lab/lab_1/requirements.txt`).
- Mỗi dòng bỏ comment, parse `name==version`. Dòng không có pin exact sẽ ném `ValueError` thay vì đoán.
- Package thiếu khi cài đặt được ghi `None` trong `observed_versions`.
- `version_mismatches` là tuple tên package có phiên bản thực khác pin.

### 4.2 _read_environment_info

- Đi ngược chuỗi `gym.Wrapper` để thu `wrapper_names` và env gốc.
- Hỗ trợ metadata chi tiết cho `CartPole-v1` và `MountainCar-v0`; env khác ném `ValueError`.
- CartPole: tên/đơn vị 4 chiều, 2 action, đọc `_sutton_barto_reward`, `x_threshold`, `theta_threshold_radians`, mô tả reward và termination rule.
- MountainCar: 2 chiều, 3 action, `goal_velocity`, `goal_position`, reward `-1` mỗi step.
- Truncation rule dựa trên `max_episode_steps` của `env.spec`.

## 5. Kiểu dữ liệu liên quan

Định nghĩa trong [`contracts.py`](../contracts.py):

- `EnvironmentInfo`: `env_id`, `gymnasium_version`, observation shape/dtype/low/high/names/units, action count/descriptions, reward/termination/truncation rule, `max_episode_steps`, `wrapper_names`, `environment_options`.
- `RuntimeReport`: `python_version`, `python_executable`, `expected_versions`, `observed_versions`, `version_mismatches`.

## 6. Lỗi và validation

| Tình huống | Kết quả |
|---|---|
| `env_id` không được cấu hình | `ValueError` |
| Thiếu horizon cho `env_id` | `ValueError` |
| `environment_kwargs` chứa key do factory quản lý | `ValueError` |
| Pin không phải exact version trong requirements | `ValueError` |
| Inspect env chưa hỗ trợ metadata | `ValueError` |

## 7. Mở rộng

- Thêm environment mới: bổ sung `env_ids`, horizon và kwargs trong `EnvironmentConfig`, đồng thời thêm nhánh metadata trong `_read_environment_info`.
- Không thêm logic episode hay solver vào package này.
