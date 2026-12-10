# Lab 1 Source Layer — Kiến trúc và API

- **Motivation/Background**: Tài liệu hóa implementation thực tế của Lab 1 cho developer và người đọc notebook; thuật toán và hợp đồng dữ liệu được mô tả theo source hiện tại.
- **Purpose**: Giải thích trách nhiệm module, luồng phụ thuộc, public API chính và cách mở rộng source mà không đưa logic vào notebook.
- **Overview Pipeline**: Cấu hình → tạo/khám phá environment → chạy episode → rời rạc hóa và ước lượng model → planning → rollout evaluation → visualization.
- **Detailed Plan**: Tổng quan; module map; contracts; environment/experiment APIs; MDP/DP APIs; evaluation/visualization; examples; extension và liên kết.
- **References**: [`lab_1/README.md`](../README.md), [`config/README.md`](../config/README.md), [`notebook/README.md`](../notebook/README.md), [test guide](../__tests__/README.md).
- **Created**: 2026-12-10T15:34:29+07:00
- **Last Updated**: 2026-12-10T15:49:15+07:00

---

<div align="center">
  <strong>🧠 SOURCE ARCHITECTURE · ENVIRONMENT · EMPIRICAL MDP · DYNAMIC PROGRAMMING</strong>
</div>

> Tài liệu này phản ánh các module đang có trong [`src/`](./). `CartPole-v1` có đường đi đầy đủ đến empirical MDP, Value Iteration, Policy Iteration và evaluation. `MountainCar-v0` được tạo/khám phá và chạy Random baseline; source hiện không triển khai discretization hay DP policy cho MountainCar.

## Mục lục

- [1. Trách nhiệm và cấu trúc](#1-trách-nhiệm-và-cấu-trúc)
- [2. Sơ đồ phụ thuộc](#2-sơ-đồ-phụ-thuộc)
- [3. Shared contracts](#3-shared-contracts)
- [4. Environment và runtime](#4-environment-và-runtime)
- [5. Policy và episode execution](#5-policy-và-episode-execution)
- [6. MDP, discretization và empirical model](#6-mdp-discretization-và-empirical-model)
- [7. Bellman, Value Iteration và Policy Iteration](#7-bellman-value-iteration-và-policy-iteration)
- [8. Evaluation và metrics](#8-evaluation-và-metrics)
- [9. Visualization](#9-visualization)
- [10. Luồng orchestration và ví dụ](#10-luồng-orchestration-và-ví-dụ)
- [11. Validation, giới hạn và mở rộng](#11-validation-giới-hạn-và-mở-rộng)

## 1. Trách nhiệm và cấu trúc

Source là nơi chứa thuật toán, kiểm tra đầu vào, episode lifecycle, metrics và plotting helpers. Notebook gọi các API này để điều phối thí nghiệm và giải thích kết quả; nó không phải nơi lưu canonical algorithm implementation.

```text
src/
├── contracts.py
├── agents/random_agent.py
├── environments/{factory,inspection}.py
├── experiments/{episode_runner,random_baseline}.py
├── mdp/{specification,discretization,sampling,empirical_model}.py
├── dynamic_programming/{bellman,value_iteration,policy_iteration}.py
├── evaluation/{metrics,policy_adapter,evaluate_rollouts}.py
└── visualization/{baseline_plots,discretization_plots,dp_plots,comparison_plots}.py
```

| Module | Trách nhiệm và đầu vào chính | Kết quả / consumer |
|---|---|---|
| [`contracts.py`](./contracts.py) | Kiểu dữ liệu dùng chung: policy protocol, seed schedule, episode/transition records, run metadata, MDP và solver results | Ràng buộc dữ liệu giữa environment, experiment, MDP, DP và evaluation |
| [`environments/factory.py`](./environments/factory.py) | `make_environment(env_id, config)` tạo Gymnasium env với render mode, horizon và env-specific options | Gymnasium `Env`; được dùng bởi inspection và episode runner |
| [`environments/inspection.py`](./environments/inspection.py) | `get_runtime_report`, `inspect_environment`, `collect_environment_infos` | `RuntimeReport`, `EnvironmentInfo`; đọc version pin từ `requirements.txt` |
| [`agents/random_agent.py`](./agents/random_agent.py) | `RandomPolicy` chọn uniform action bằng NumPy `Generator` và bỏ qua observation | Policy baseline; được gọi bởi episode runner và sampler |
| [`experiments/episode_runner.py`](./experiments/episode_runner.py) | `run_episode`/`run_episodes`: reset, policy call, step, reward accumulation, termination/truncation và transition sink tùy chọn | `EpisodeResult` tuple; resource `env.close()` nằm trong `finally` |
| [`experiments/random_baseline.py`](./experiments/random_baseline.py) | Tạo baseline trên các environment cấu hình, seed stream riêng, metadata/config fingerprint | `BaselineResult` với records, summaries, rolling means và run metadata |
| [`mdp/specification.py`](./mdp/specification.py) | `describe_cartpole_mdp(info, gamma)` mô tả state components, actions, reward, dừng và mục tiêu | `MDPSpecification`; hiện chỉ mô tả CartPole |
| [`mdp/discretization.py`](./mdp/discretization.py) | Xây `StateDiscretizer`, encode/decode C-order, clip finite overflow và báo clipping | `DiscretizationSpec`, `DiscretizationReport`, terminal sentinel `N` |
| [`mdp/sampling.py`](./mdp/sampling.py) | Thu raw transitions bằng Random Agent, seed stream và budget; encode transition, coverage/checkpoints | `SamplingResult`; natural termination ánh xạ tới terminal index, truncation giữ next state thường |
| [`mdp/empirical_model.py`](./mdp/empirical_model.py) | Ước lượng sparse counts/probabilities/rewards, kiểm tra cấu trúc và đánh giá samples validation | `EmpiricalMDP`, `ModelValidationReport`, `ModelPredictionReport` |
| [`dynamic_programming/bellman.py`](./dynamic_programming/bellman.py) | Expected action values, optimality/policy backup, greedy policy và optimality residual | Core dùng chung bởi cả hai solver |
| [`dynamic_programming/value_iteration.py`](./dynamic_programming/value_iteration.py) | Bellman optimality sweeps có giới hạn, lưu residual, stop reason, counters và planning time | `DPResult` với `algorithm_id="value_iteration"` |
| [`dynamic_programming/policy_iteration.py`](./dynamic_programming/policy_iteration.py) | Khởi tạo policy trên action đã biết, iterative policy evaluation, improvement và giữ action hòa | `DPResult` với `algorithm_id="policy_iteration"` |
| [`evaluation/policy_adapter.py`](./evaluation/policy_adapter.py) | Chuyển observation liên tục sang state rời rạc; kiểm tra fingerprint; fallback uniform-random ở state không hỗ trợ | `DiscretePolicyAdapter`, fallback counter và policy fingerprint |
| [`evaluation/evaluate_rollouts.py`](./evaluation/evaluate_rollouts.py) | `compare_policies` đánh giá Random/VI/PI trên CartPole với ordered reset seeds chung và action seeds riêng | `ComparisonResult`, protocol fingerprint, run metadata |
| [`evaluation/metrics.py`](./evaluation/metrics.py) | Summary sample SD (`ddof=1`), rolling mean, so sánh planning, bảng metrics và comparison summary | `EpisodeSummary`, `PlanningComparison`, `EvaluationResult`, `ComparisonResult` |
| [`visualization/`](./visualization/) | Vẽ baseline, discretization, residual/cost, return comparison/distribution/traces | Matplotlib `Figure`; inputs là report/result objects thay vì chạy experiment |

## 2. Sơ đồ phụ thuộc

Mũi tên dưới đây biểu diễn hướng gọi chính. Notebook import source; source không cần import notebook.

```mermaid
flowchart LR
  CFG["config/"] --> ENV["environments"]
  C["contracts.py"] --> EXP["agents + experiments"]
  C --> MDP["mdp"]
  C --> DP["dynamic_programming"]
  C --> EVAL["evaluation"]
  ENV --> EXP
  EXP --> SAMP["mdp/sampling"]
  MDP --> MODEL["empirical_model"]
  SAMP --> MODEL
  MODEL --> DP
  DP --> EVAL
  ENV --> EVAL
  EVAL --> VIZ["visualization"]
  EXP --> VIZ
  MDP --> VIZ
  DP --> VIZ
  NB["official notebook"] --> ENV
  NB --> EXP
  NB --> MDP
  NB --> DP
  NB --> EVAL
  NB --> VIZ
```

Các config object là immutable dataclasses. `contracts.py` giữ result/data records dùng chung, còn computation nằm trong module chức năng. Chữ “layer” ở sơ đồ là cách nhóm trách nhiệm để đọc code, không phải một bộ container/DI framework riêng.

## 3. Shared contracts

Các kiểu quan trọng được khai báo tại [`contracts.py`](./contracts.py):

| Nhóm | Types tiêu biểu | Nội dung |
|---|---|---|
| Policy và seed | `Policy`, `EpisodeSeeds`, `SeedSchedule` | Callable policy nhận observation và RNG; tách reset seed khỏi action seed |
| Episode | `EpisodeResult`, `EpisodeSummary`, `RawTransition` | Return/length, cờ `terminated` và `truncated`, seed provenance; transition sink có thể nhận từng bước |
| Run | `RunMetadata`, `RuntimeReport`, `EnvironmentInfo` | Python/library versions, config fingerprint, environment properties, execution/stop information |
| Baseline | `BaselineConfig`, `BaselineResult` | Episodes, per-env summaries, rolling means và config fingerprint |
| Model | `TransitionRecord`, `CoverageDiagnostics`, `SamplingResult`, `EmpiricalMDP` | Chỉ số rời rạc, sparse successor rows, probability, reward estimate, known-action mask và fingerprint |
| Chẩn đoán | `ModelValidationReport`, `ModelPredictionReport` | Row normalization/count consistency và predictive support/reward diagnostics |
| Planning/evaluation | `DPResult`, `PlanningComparison`, `EvaluationResult`, `ComparisonResult` | Policy/value arrays, convergence, residuals, operation counts, rollout summaries và protocol fingerprints |

Unknown state-action row không được gán xác suất hoặc reward giả: mask là false và reward estimate là `NaN`. Policy sử dụng `-1` cho state không được hỗ trợ; adapter không truyền action sentinel đó tới `env.step`.

## 4. Environment và runtime

`make_environment` chỉ nhận `env_id` thuộc `EnvironmentConfig.env_ids`, yêu cầu cấu hình horizon, từ chối `render_mode`/`max_episode_steps` bị truyền lặp trong `environment_kwargs`, rồi gọi `gym.make`. Cấu hình mặc định có CartPole-v1 (500 bước) và MountainCar-v0 (200 bước, `goal_velocity=0.0`).

`inspect_environment` tạo env headless bằng bản thay thế `render_mode=None`, đọc spaces, action descriptions, reward, termination/truncation, wrapper và options, rồi đóng env trong `finally`. `get_runtime_report` đọc exact pins trong [`requirements.txt`](../requirements.txt), đối chiếu phiên bản package đang cài và trả mismatch list; nó không xác nhận một phiên bản Python được pin trong manifest.

Validation đáng chú ý:

- `EnvironmentConfig`: render mode thuộc `{None, "human", "rgb_array"}`, master seed không âm, horizon là số nguyên dương.
- Factory: environment phải được cho phép, có horizon và không lặp keyword được factory quản lý.
- Inspection hiện có metadata đặc thù cho `CartPole-v1` và `MountainCar-v0`; env khác báo `ValueError`.

## 5. Policy và episode execution

`RandomPolicy(action_count, policy_id="random")` kiểm tra action count dương và policy id không rỗng. `__call__(observation, rng)` bỏ qua observation và trả action nguyên được lấy uniform từ `[0, action_count)`.

`run_episode(env, policy, seeds, episode_index, transition_sink=None)` reset theo `reset_seed`, tạo NumPy RNG theo `action_seed`, kiểm tra output action thuộc action space, tích lũy reward hữu hạn và tiếp tục đến `terminated or truncated`. Quan sát gửi policy là snapshot read-only; nếu có sink, mỗi transition chứa observation trước/sau cùng cờ dừng và seed. `run_episodes(env_id, policy, environment_config, seeds, transition_sink=None)` kiểm tra khớp env/policy trong `SeedSchedule`, chạy episode theo thứ tự và luôn đóng environment.

`run_random_baseline(environment_config, config)` chạy policy ngẫu nhiên cho từng configured env, dùng stream riêng theo env, tính `EpisodeSummary` và rolling mean từ `metrics.py`, rồi trả `BaselineResult`. `BaselineConfig` được export qua [`config/baseline_config.py`](../config/baseline_config.py) nhưng class được định nghĩa trong contracts.

## 6. MDP, discretization và empirical model

### MDP specification và state mapping

`describe_cartpole_mdp(info, gamma)` yêu cầu observation shape `(4,)` và `0 ≤ gamma < 1`. Bốn state components là position, velocity, pole angle và angular velocity; actions là `(0, 1)`. Nó ghi riêng discounted planning objective với undiscounted episode-return evaluation objective.

`DiscretizationConfig` mặc định dùng 10 bins mỗi chiều trên ranges `[-2.4,2.4]`, `[-3,3]`, `[-π/15,π/15]`, `[-3.5,3.5]`, C-order. Vì vậy `N=10^4` ordinary states; index `N` dành riêng cho terminal sentinel. `StateDiscretizer.encode` kiểm tra shape `(4,)` và finite values, clip out-of-range values, ghi diagnostic, rồi flatten; `encode_readonly` dùng adapter và không làm thay đổi clipping counters. `flatten`/`unflatten` ánh xạ tuple bin-index hai chiều tương ứng. Mọi thay đổi bins, ranges, thứ tự index hoặc schema làm thay đổi specification fingerprint; model/policy đã được tạo trước đó không còn tương thích nếu fingerprints lệch.

### Sampling và model estimation

`collect_transitions(environment_config, discretizer, config, env_id=None, episodes_per_environment=100)` mặc định lấy env đầu tiên, tạo Random policy, thu tối đa `sampling_hard_cap`, ghi coverage checkpoints, clipping và run metadata. Khi natural termination, next state thành terminal sentinel; truncation đơn thuần giữ next observation đã encode. `SamplingResult.collection_cutoff` và `stop_reason` phân biệt sample-cap cutoff.

`estimate_empirical_mdp(samples, discretizer)` đếm visits theo `state × action`, lưu successor rows ở dạng sparse CSR-like arrays (`row_offsets`, `successor_indices`, `probabilities`, `transition_counts`), tính mean reward trên known pair và tạo model fingerprint. `validate_empirical_mdp(model)` kiểm tra shapes, bounds, row sums, counts, masks và reward estimates. `assess_model_predictions(model, heldout_samples)` tính pair coverage, successor support, mean assigned probability, reward absolute error và unsupported observations. Đây là diagnostics theo phân phối validation, không phải chứng minh xác suất mô phỏng đúng trên mọi state.

## 7. Bellman, Value Iteration và Policy Iteration

Với tập action quan sát được `A_known(s)`, implementation dùng:

$$Q_V(s,a)=\hat R(s,a)+\gamma\sum_{s'}\hat P(s'\mid s,a)V(s')$$

$$V_{k+1}(s)=\max_{a\in A_{known}(s)}Q_{V_k}(s,a)$$

Unknown ordinary states và terminal sentinel nhận boundary value 0 trong backup; unknown actions bị mask khỏi `max`. Terminal sentinel là index ngoài ordinary state range, không có action row.

`value_iteration(model, config)` lặp `optimality_backup` tới `vi_tolerance`, `vi_max_sweeps` hoặc planning wall-time cap; sau đó tính final optimality residual riêng và đặt `converged` dựa trên `optimality_residual_tolerance`. Vì vậy stop reason `TOLERANCE_REACHED` và `converged` là hai trường riêng.

`policy_iteration(model, config)` khởi tạo action supported đầu tiên (index thấp nhất), đánh giá policy bằng sweeps đến `pi_evaluation_tolerance`, cải thiện theo action value và giữ action hiện tại nếu vẫn hòa trong tolerance. Có budget cho inner sweeps, outer iterations và wall time. `DPResult` ghi counts và stop reason, gồm budget exhaustion, wall cap, policy stability và residual status.

Với `N` ordinary states, `A` actions và `E` observed successor edges, Bellman sweep hiện tại có chi phí tuyến tính theo các row/action và stored edges, xấp xỉ `O(NA + E)`; VI với `K` sweeps có `O(K(NA+E))`. PI còn phụ thuộc tổng số inner evaluation sweeps và outer improvements. Đây là complexity phân tích từ sparse implementation; thời gian notebook là measurement riêng trên một lần chạy.

## 8. Evaluation và metrics

`make_dp_policy` tạo `DiscretePolicyAdapter` sau khi kiểm tra model/spec fingerprints, terminal index, shape policy và supported actions. Policy encode observation bằng `encode_readonly`; nếu action chưa được model hỗ trợ, adapter dùng uniform-random fallback và tăng `fallback_steps`.

`compare_policies(model, vi_result, pi_result, discretizer, environment_config, dp_config, evaluation_config)` hiện chỉ chấp nhận `CartPole-v1`; nó xác minh fingerprint/gamma, chạy Random/VI/PI với cùng ordered reset seeds nhưng action seeds riêng theo policy, và tổng hợp `ComparisonResult`. Random fallback count là `None` (không áp dụng); DP policy count được đo trong adapter.

Các API metrics chính: `summarize_episodes`, `rolling_mean`, `compare_planning_results`, `summarize_evaluation`, `build_comparison_table`, `comparison_summary`, `assemble_comparison`, `format_metric`. Summary dùng sample standard deviation (`ddof=1`) và cần ít nhất hai episodes. Rolling mean ở đầu dãy dùng số quan sát đang có, không padding. Planning comparison yêu cầu cùng model/spec fingerprint và gamma.

## 9. Visualization

| Hàm | Input | Hình |
|---|---|---|
| `plot_random_baseline(result, env_id)` | `BaselineResult` | episode return và rolling mean |
| `plot_discretization(report)` | `DiscretizationReport` | 2D position-angle grid, bin edges, cardinality growth |
| `plot_planning_convergence(comparison)` | `PlanningComparison` | residual, computation counters, metrics table |
| `plot_mean_return_comparison(result)` | `ComparisonResult` | mean return với error bars là sample SD |
| `plot_return_distribution(result)` | `ComparisonResult` | distribution/median/mean của returns |
| `plot_return_traces(result)` | `ComparisonResult` | returns theo evaluation episode và rolling means |
| `plot_policy_comparison(result)` | `ComparisonResult` | trả về ba Figures so sánh |

Plotting không chạy policy hoặc solver; hình minh họa kết quả truyền vào. `baseline_plots` và các plot module khác có thể tạo Figure ở memory mà không tự ghi artifact ra disk.

## 10. Luồng orchestration và ví dụ

Notebook là consumer trung tâm và gọi từng nhóm API theo thứ tự: runtime/env inspection → baseline → CartPole MDP/discretizer → sampling → empirical model validation → VI/PI → planning comparison → rollout evaluation → plots và interpretation. Dữ liệu trung gian là `EnvironmentInfo`, `BaselineResult`, `StateDiscretizer`, `SamplingResult`, `EmpiricalMDP`, `DPResult` và cuối cùng `ComparisonResult`.

Ví dụ dưới đây là cách gọi source API đã được notebook dùng; chạy từ repository root trong kernel/môi trường đã cài dependencies:

```python
from src.lab.lab_1.config.baseline_config import BaselineConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.experiments.random_baseline import run_random_baseline

baseline = run_random_baseline(EnvironmentConfig(), BaselineConfig())
cartpole_summary = baseline.summaries["CartPole-v1"]
print(cartpole_summary.mean_return, cartpole_summary.std_return)
```

Ví dụ này mô tả contract, không khẳng định rằng source vừa được chạy trong phiên documentation.

## 11. Validation, giới hạn và mở rộng

- Input/config constructors kiểm tra các invariant cục bộ và ném `ValueError` khi cấu hình sai; Episode Runner kiểm tra seed, policy id/action, observation, reward và termination flags.
- Model validation là structural check. Predictive diagnostics là empirical theo validation seed stream; coverage chưa đồng nghĩa toàn bộ state space được mô hình hóa.
- Discretization và empirical model xấp xỉ dynamics liên tục. Convergence của solver áp dụng cho model đã xây dựng, không chứng minh optimality trên environment continuous ban đầu.
- Thêm algorithm mới vào `dynamic_programming/`, kiểu chia sẻ vào `contracts.py`, evaluator vào `evaluation/`, plotting vào `visualization/`, và test tại vị trí testing được governance cho phép. Không đặt vòng lặp thực nghiệm/algorithm canonical trong notebook.
- Hai file test thực tế hiện ở [`../__tests__/test_discretization.py`](../__tests__/test_discretization.py) và [`../__tests__/test_dynamic_programming.py`](../__tests__/test_dynamic_programming.py). Test suites không được chạy trong documentation task: `NOT_RUN_IN_CURRENT_TASK`.

**Tài liệu liên quan:** [Lab report](../README.md) · [Configuration guide](../config/README.md) · [Notebook guide](../notebook/README.md) · [Lab tests](../__tests__/README.md) · [official notebook](../notebook/lab1_reinforcement_learning_baseline.ipynb).
