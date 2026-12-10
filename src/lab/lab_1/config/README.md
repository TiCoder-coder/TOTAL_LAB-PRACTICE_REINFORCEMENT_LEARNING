# Lab 1 Configuration — Cấu hình thực nghiệm

- **Motivation/Background**: Các thí nghiệm Lab 1 dùng Python dataclasses bất biến làm nguồn giá trị mặc định; cấu hình cần được giải thích chính xác để bảo toàn seed, phạm vi state và semantics khi tái lập.
- **Purpose**: Liệt kê class, giá trị mặc định, validation, tác động khi thay đổi và quan hệ cấu hình với source consumers.
- **Overview Pipeline**: Khởi tạo config dataclass → truyền vào environment, sampling, solver hoặc evaluation API → ghi cấu hình/fingerprint vào metadata khi module hỗ trợ.
- **Detailed Plan**: Vai trò; module map; environment, baseline, discretization, DP và evaluation parameters; dependency/invalidation; ví dụ và tài liệu liên quan.
- **References**: [`lab_1/README.md`](../README.md), [`src/README.md`](../src/README.md), [`requirements.txt`](../requirements.txt), [`official notebook`](../notebook/lab1_reinforcement_learning_baseline.ipynb).
- **Created**: 2026-12-10T15:34:29+07:00
- **Last Updated**: 2026-12-10T15:49:15+07:00

---

<div align="center"><strong>⚙️ CONFIGURATION LAYER · DETERMINISTIC INPUTS · REPRODUCIBLE EXPERIMENTS</strong></div>

## Mục lục

- [1. Vai trò và cách dùng](#1-vai-trò-và-cách-dùng)
- [2. Configuration modules](#2-configuration-modules)
- [3. EnvironmentConfig](#3-environmentconfig)
- [4. BaselineConfig](#4-baselineconfig)
- [5. DiscretizationConfig](#5-discretizationconfig)
- [6. DPConfig](#6-dpconfig)
- [7. EvaluationConfig](#7-evaluationconfig)
- [8. Tác động và invalidation](#8-tác-động-và-invalidation)
- [9. Mở rộng và liên kết](#9-mở-rộng-và-liên-kết)

## 1. Vai trò và cách dùng

Thư mục `config/` khai báo các giá trị đầu vào cho source; không chứa environment creation, sampling, backup hay rollout algorithm. Các config chính là `@dataclass(frozen=True)`, được notebook tạo trực tiếp theo constructor. Lab 1 hiện không có YAML/JSON config loader.

`baseline_config.py` chỉ re-export `BaselineConfig`, vốn được định nghĩa trong [`src/contracts.py`](../src/contracts.py). Đây là một module bridge để giữ import path dưới `config/`; không có config test tại `config/__tests__/` (thư mục có `.gitkeep` và README mà thôi).

## 2. Configuration modules

| File | Class / export | Consumer chính | Fingerprint |
|---|---|---|---|
| [`environment_config.py`](./environment_config.py) | `EnvironmentConfig` | environment factory, inspection, episode/baseline/sampling/evaluation | Không có method fingerprint; một số consumers đưa các field vào metadata fingerprint |
| [`baseline_config.py`](./baseline_config.py) | Re-export `BaselineConfig` | random baseline | Được tuần tự hóa cùng environment settings trong baseline run fingerprint |
| [`discretization_config.py`](./discretization_config.py) | `DiscretizationConfig` | `build_discretizer` | `fingerprint()` SHA-256 của config |
| [`dynamic_programming_config.py`](./dynamic_programming_config.py) | `DPConfig` | transition sampling, VI, PI | `fingerprint()` SHA-256; gắn vào result metadata |
| [`evaluation_config.py`](./evaluation_config.py) | `EvaluationConfig` | final CartPole policy comparison | `fingerprint()` SHA-256; tham gia protocol/config metadata |

Các value dưới đây là defaults đang có trong source, không phải số liệu được chọn lại để tối ưu kết quả.

## 3. EnvironmentConfig

Khai báo trong [`environment_config.py`](./environment_config.py):

| Parameter | Default | Type | Ý nghĩa / validation |
|---|---|---|---|
| `env_ids` | `("CartPole-v1", "MountainCar-v0")` | tuple[str, ...] | Danh sách environment factory cho phép |
| `render_mode` | `None` | `"human"`, `"rgb_array"` hoặc `None` | Default headless; chỉ nhận ba giá trị được hỗ trợ |
| `master_seed` | `42` | int | Seed gốc không âm cho các seed stream |
| `max_episode_steps_by_env` | CartPole `500`, MountainCar `200` | Mapping[str, int] | Horizon wrapper; mỗi giá trị phải là int dương |
| `environment_kwargs` | MountainCar `{"goal_velocity": 0.0}` | Mapping | Options được chuyển tiếp cho `gym.make`; không được trùng render mode/horizon |
| `expected_versions` | `{}` | Mapping[str, str] | Field được khai báo; runtime report hiện đọc exact pins trực tiếp từ `requirements.txt`, không dùng field này |

`EnvironmentConfig` không kiểm tra rằng mọi env id có horizon ngay lúc khởi tạo; `make_environment` báo `ValueError` nếu env không được cho phép hoặc thiếu horizon. `inspect_environment` chỉ có metadata cho CartPole-v1 và MountainCar-v0.

## 4. BaselineConfig

`BaselineConfig` định nghĩa trong [`src/contracts.py`](../src/contracts.py), được export qua [`baseline_config.py`](./baseline_config.py):

| Parameter | Default | Type | Ý nghĩa / validation |
|---|---|---|---|
| `episodes_per_environment` | `100` | int | Số episode cho mỗi env; phải ≥2 để tính sample SD |
| `rolling_window` | `10` | int | Cửa sổ rolling mean; phải là int dương |
| `seed_stream_name` | `"baseline"` | str | Tên stream độc lập theo environment |
| `policy_id` | `"random"` | str | Identity ghi trong `EpisodeResult`; không rỗng |

`run_random_baseline` kết hợp các trường này với `EnvironmentConfig` để tạo run metadata và configuration fingerprint. Episodes sử dụng reset seed và action seed riêng.

## 5. DiscretizationConfig

Khai báo trong [`discretization_config.py`](./discretization_config.py), dành cho CartPole 4 chiều:

| Parameter | Default | Type | Tác động |
|---|---|---|---|
| `dimension_names` | `cart_position`, `cart_velocity`, `pole_angle`, `pole_angular_velocity` | tuple[str, str, str, str] | Ý nghĩa/thứ tự các chiều |
| `units` | `m`, `m/s`, `rad`, `rad/s` | tuple[str, str, str, str] | Đơn vị hiển thị |
| `bins` | `(10, 10, 10, 10)` | tuple[int, ...] | Cardinality ordinary states là tích các bin: `10,000` |
| `ranges` | `(-2.4,2.4)`, `(-3,3)`, `(-π/15,π/15)`, `(-3.5,3.5)` | 4 cặp float | Biên bin; observation finite ngoài khoảng được clip khi encode |
| `index_order` | `"C"` | str | Chỉ C-order được hỗ trợ |
| `overflow_strategy` | `"clip_and_report"` | str | Mô tả policy clipping được đóng vào spec fingerprint |
| `schema_version` | `"1.0.0"` | str | Phiên bản schema trong fingerprint |

Validation yêu cầu đủ bốn chiều, bins là positive integers, range hữu hạn với `low < high`, index order C. Tăng số bins làm state cardinality tăng theo tích, không theo tổng: với `k` bins mỗi chiều, `N=k⁴`.

## 6. DPConfig

Khai báo trong [`dynamic_programming_config.py`](./dynamic_programming_config.py):

| Parameter | Default | Type | Purpose |
|---|---:|---|---|
| `gamma` | `0.99` | float | Discount factor; `0 ≤ gamma < 1` |
| `vi_tolerance` | `1e-6` | float | Ngưỡng thay đổi giá trị mỗi VI sweep |
| `pi_evaluation_tolerance` | `1e-8` | float | Ngưỡng thay đổi value trong iterative policy evaluation |
| `optimality_residual_tolerance` | `1e-6` | float | Điều kiện residual để đánh dấu convergence |
| `vi_max_sweeps` | `5000` | int | Giới hạn VI sweeps |
| `pi_max_outer_iterations` | `100` | int | Giới hạn policy improvement rounds |
| `pi_max_inner_sweeps` | `5000` | int | Giới hạn evaluation sweeps trong một policy |
| `sampling_checkpoints` | `(10_000, 50_000, 100_000)` | tuple[int, ...] | Mốc coverage; phải tăng nghiêm ngặt |
| `sampling_hard_cap` | `200_000` | int | Giới hạn tổng sample transitions |
| `validation_budget` | `10_000` | int | Budget khai báo cho model validation; notebook validation run dùng collector config hiện tại với cap mặc định 200,000 |
| `planning_wall_time_cap_seconds` | `120.0` | float | Cap thời gian planning |
| `sampling_seed_stream_name` | `"sampling"` | str | Seed stream để thu model samples |
| `validation_seed_stream_name` | `"validation"` | str | Tên stream độc lập cho predictive validation |
| `tie_break` | `"lowest_valid_action_index"` | str | Tên tie-break policy trong config |
| `unknown_action_strategy` | `"mask"` | str | Chỉ action có model row được đưa vào backup |
| `unknown_state_strategy` | `"fixed_zero_planning_boundary"` | str | Unknown states giữ zero boundary trong backup |
| `terminal_strategy` | `"separate_absorbing_sentinel"` | str | Terminal index riêng, value zero, không có action rows |

Các tolerance phải dương; budget/cap là int dương; checkpoint không rỗng, tăng nghiêm ngặt và không vượt hard cap. Các policy strategy là chuỗi không rỗng nhưng source hiện chỉ hỗ trợ đúng semantics đã mô tả.

## 7. EvaluationConfig

Khai báo trong [`evaluation_config.py`](./evaluation_config.py):

| Parameter | Default | Type | Ý nghĩa / validation |
|---|---|---|---|
| `env_id` | `"CartPole-v1"` | str | `compare_policies` hiện từ chối env khác CartPole |
| `episodes_per_policy` | `100` | int | ≥2 để sample SD; dùng cho từng policy |
| `seed_stream_name` | `"evaluation"` | str | Reset seeds chung cho ordered comparisons |
| `action_seed_prefix` | `"evaluation-action"` | str | Namespace tách action RNG giữa policy |
| `policy_ids` | `("random", "value_iteration", "policy_iteration")` | tuple[str, str, str] | Ba identity khác nhau, đúng thứ tự bảng |
| `fallback_strategy` | `"uniform_random"` | str | Hiện adapter chỉ chấp nhận giá trị này |
| `rolling_window` | `10` | int | Cửa sổ plot; dương và không vượt số episode |
| `comparison_tolerance` | `1e-6` | float | Tolerance cấu hình comparison |

Các string phải không rỗng; `policy_ids` phải có ba giá trị distinct. Protocol fingerprint còn kết hợp config, environment horizon và model/policy fingerprints.

## 8. Tác động và invalidation

| Thay đổi | Cần tạo lại / xem xét lại |
|---|---|
| Discretization ranges, bins, dimensions hoặc index schema | Specification fingerprint khác; thu samples và build empirical model mới; chạy lại VI/PI; policy adapter cũ không tương thích |
| Sampling seed stream hoặc sample cap | Sample set và empirical model thay đổi; validation/planning/evaluation cần provenance mới |
| `gamma`, solver tolerance hoặc algorithm budgets | Solver configuration fingerprint và planning output thay đổi; model transitions có thể giữ nguyên nếu sampling config không đổi |
| Environment ID, reward/horizon/options | Environment semantics thay đổi; baseline/model/evaluation cũ không nên gộp như cùng protocol |
| Baseline episodes/window/seed | Baseline run và summary thay đổi; không làm thay đổi model-based policy |
| Evaluation seeds/count/policy IDs/fallback | Chỉ comparison protocol/rollouts và summary thay đổi; không tự động làm thay đổi empirical model |

Giữ nguyên default khi cần tái lập notebook outputs hiện có. Không điều chỉnh bins, seeds, tolerance hay budgets chỉ để tạo kết quả hấp dẫn hơn.

## 9. Mở rộng và liên kết

Khi thêm tham số, đặt nó cạnh chức năng sở hữu trong dataclass tương ứng, thêm validation và fingerprint nếu giá trị ảnh hưởng provenance. Algorithm không thuộc configuration module. Nếu tham số thay đổi schema, phải cập nhật hướng dẫn và xem lại artifact compatibility; documentation task hiện không thay đổi bất kỳ config nào.

Ví dụ khởi tạo theo API thật:

```python
from src.lab.lab_1.config.dynamic_programming_config import DPConfig
from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.src.mdp.discretization import build_discretizer

dp_config = DPConfig()
discretizer = build_discretizer(DiscretizationConfig())
print(dp_config.gamma, discretizer.num_states)
```

**Tài liệu liên quan:** [Source architecture](../src/README.md) · [Notebook guide](../notebook/README.md) · [main Lab report](../README.md) · [testing guide](../__tests__/README.md).
