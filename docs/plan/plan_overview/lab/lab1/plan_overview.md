# LAB 1 — TEAM IMPLEMENTATION MASTER PLAN

## 00. DOCUMENT METADATA & EXECUTION GOVERNANCE

| Field | Value |
|---|---|
| Document ID | RL-LAB1-PLAN-OVERVIEW |
| Version | V0.1-DRAFT |
| Date | 09/12/2026 |
| Project | REINFORCEMENT_LEARNING |
| Repository | LAB&PARACTICE_REINFORCEMENT_LEARNING |
| Team size | 5 |
| Source authority | Lab1.pdf — 3 pages |
| Execution mode | PLANNING_ONLY |
| Architecture status | PROPOSED |
| Contract status | PROPOSED — NOT FROZEN |
| Implementation status | NOT_STARTED |
| Experiment status | NOT_RUN |
| Approval status | PENDING_OWNER_REVIEW |

**Canonical output path:**

`LAB&PARACTICE_REINFORCEMENT_LEARNING/docs/plan/plan_overview/lab/lab1/plan_overview.md`

**Canonical development root:**

`LAB&PARACTICE_REINFORCEMENT_LEARNING/src/lab/lab_1/`

**Canonical notebook:**

`LAB&PARACTICE_REINFORCEMENT_LEARNING/src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb`

### 00.1. Scope

Xây dựng một hệ thống thực hành Reinforcement Learning thống nhất, bao gồm:

- Environment initialization và inspection.
- Random Agent.
- Reusable Episode Runner.
- CartPole MDP formulation.
- State Discretization.
- Transition Sampling.
- Empirical MDP Estimation.
- Value Iteration.
- Policy Iteration.
- Policy Evaluation và Scientific Comparison.
- Notebook orchestration và technical documentation.

### 00.2. Non-scope

Không triển khai Q-Learning, SARSA, DQN, PPO hoặc những thuật toán ngoài đề Lab 1.

Không phát triển frontend, backend, database, API server hoặc hệ thống lưu trữ dữ liệu chuyên biệt khi chưa có nhu cầu.

Không tạo năm notebook độc lập làm sản phẩm cuối cùng.

Không thực hiện source implementation, dependency installation, notebook execution, experiments hoặc tests trong nhiệm vụ lập kế hoạch này.

### 00.3. Source authority

| Authority | Phạm vi quyết định |
|---|---|
| Lab1.pdf | Nội dung học thuật và yêu cầu bài tập |
| Owner assignment | Phân công thành viên |
| Actual repository rules | Architecture, code style, workflow |
| Installed dependencies | Runtime compatibility |
| Official documentation | Environment semantics và API |
| Chapter1.pdf, Chapter2.pdf | Nền tảng lý thuyết môn học |
| Owner approval | Chấp thuận các proposal kỹ thuật |

Khi các nguồn có khác biệt, phải ghi nhận cả hai nguồn, phạm vi khác biệt và phương án giải quyết. Không tự thay thế nội dung đề bài.

---

## 01. LAB OBJECTIVES & REQUIREMENT BASELINE

### 01.1. Learning objectives

Sau Lab 1, nhóm cần hiểu được mối liên hệ giữa:

Agent–Environment → Sequential Decision-Making → Random Policy → Markov Decision Process → State Abstraction → Environment Model Estimation → Dynamic Programming → Policy Evaluation.

Trọng tâm không chỉ là tạo được biểu đồ hoặc policy có reward cao, mà phải giải thích được vì sao Dynamic Programming cần một environment model, vì sao CartPole cần xấp xỉ không gian trạng thái và chất lượng empirical model ảnh hưởng như thế nào đến policy được tạo ra.

### 01.2. Official assignment

| Member ID | Thành viên | Requirement | Phạm vi |
|---|---|---|---|
| M01 | Thường | Q01, Q02 | Environment foundation |
| M02 | Viên | Q03 | Random Agent và episode runner |
| M03 | Lạc | Q04A, Q04B | MDP và State Discretization |
| M04 | Minh | Q04C, Q04D | Empirical MDP, VI, PI |
| M05 | Nhật | Q04E, Q05 | Evaluation, comparison và bản chất thuật toán |

Phân công chính thức không được thay đổi.

Nhật được đề xuất đảm nhiệm thêm vai trò Shared Contract Coordinator và Notebook Integration Owner. Đây là trách nhiệm phối hợp bổ sung, không phải chuyển ownership nội dung bài tập.

### 01.3. Requirement inventory

| ID | PDF location | Yêu cầu |
|---|---|---|
| Q01 | Trang 1, câu 1 | Cài đặt gymnasium, numpy, matplotlib |
| Q02 | Trang 1, câu 2 | Khởi tạo và phân tích CartPole, MountainCar |
| Q03 | Trang 1, câu 3 | Random Agent, ít nhất 100 episodes, learning curve |
| Q04A | Trang 1–2 | Mô hình hóa CartPole thành MDP |
| Q04B | Trang 2 | State Discretization và indexing |
| Q04C | Trang 2 | Thu samples và ước lượng MDP |
| Q04D | Trang 2 | Value Iteration, Policy Iteration |
| Q04E | Trang 2–3 | Đánh giá DP policy so với Random Agent |
| Q05 | Trang 3 | Phân tích bản chất Dynamic Programming |

Toàn bộ câu hỏi nhỏ và bằng chứng nghiệm thu tương ứng được quản lý trong Requirement Traceability Matrix tại mục 17.

---

## 02. REPOSITORY & GOVERNANCE AUDIT

### 02.1. Current source inspection

Không xác định được repository root thực tế trong môi trường lập kế hoạch hiện tại. Cấu trúc bên dưới được lấy từ thông tin owner cung cấp, chưa phải filesystem inspection result.

| Source | Status |
|---|---|
| Lab1.pdf | SOURCE_INSPECTED — 3/3 pages |
| Master Prompt Lab 1 | SOURCE_INSPECTED |
| Owner assignment | OWNER_PROVIDED |
| Actual repository root | SOURCE_NOT_ACCESSIBLE |
| Actual Git branch và working tree | UNVERIFIED |
| Existing source implementation | UNVERIFIED |
| Existing notebook contents | UNVERIFIED |
| Dependency manifest | UNVERIFIED |
| Existing plan_overview.md | UNVERIFIED |

### 02.2. Mandatory governance inspection

Trước khi ghi bản kế hoạch vào repository, Cursor Agent phải kiểm tra lần lượt:

| ID | Repository-relative path | Status |
|---|---|---|
| GOV01 | `docs/rule_for_human&AI/architecture_rule/architecture_rule.md` | SOURCE_NOT_ACCESSIBLE |
| GOV02 | `docs/rule_for_human&AI/architecture_rule/flow_to_code_architecture.md` | SOURCE_NOT_ACCESSIBLE |
| GOV03 | `docs/rule_for_human&AI/rule_code/rule_code.md` | SOURCE_NOT_ACCESSIBLE |
| GOV04 | `docs/rule_for_human&AI/rule_for_agent_write_test_case/workflow&rule_to_write&run_test_case.md` | SOURCE_NOT_ACCESSIBLE |
| GOV05 | `docs/rule_for_human&AI/working_rule_between_human&Agent/working_rule.md` | SOURCE_NOT_ACCESSIBLE |
| GOV06 | `docs/agent-signatures/CURSOR_AGENT_ACKNOWLEDGEMENT.md` | SOURCE_NOT_ACCESSIBLE |
| GOV07 | Root README và toàn bộ README thuộc Lab 1 | SOURCE_NOT_ACCESSIBLE |
| GOV08 | Existing Lab 1 plans, descriptions, ADRs, bug records | SOURCE_NOT_ACCESSIBLE |
| GOV09 | Canonical dependency/environment definition | SOURCE_NOT_ACCESSIBLE |

Mỗi bản ghi inspection sau này phải có actual path, version hoặc Git reference nếu có, phạm vi đọc, rule quan trọng và conflicts.

Không tự ký acknowledgement thay cho agent khác.

### 02.3. Owner-provided as-is source tree

```text
src/lab/lab_1/
├── __tests__/
│   ├── .gitkeep
│   └── README.md
├── config/
│   ├── __tests__/
│   │   ├── .gitkeep
│   │   └── README.md
│   └── README.md
├── notebook/
│   ├── __tests__/
│   │   └── .gitkeep
│   ├── README.md
│   └── lab1_reinforcement_learning_baseline.ipynb
├── src/
│   ├── __tests__/
│   │   ├── .gitkeep
│   │   └── README.md
│   └── README.md
└── README.md
```

Trạng thái: OWNER_PROVIDED.

Không có căn cứ xác nhận tree này trùng hoàn toàn với working tree hiện tại.

### 02.4. Pre-write gate

Trước khi ghi plan_overview.md:

1. Xác định working directory và Git root thực tế.
2. Đối chiếu repository identity.
3. Đọc toàn bộ governance files liên quan.
4. Kiểm tra target path và nội dung file nếu đã tồn tại.
5. Reconcile nội dung draft với existing architecture.
6. Giữ nguyên owner changes.
7. Chỉ ghi file overview nếu governance cho phép.
8. Readback và kiểm tra write set.

Không tự tạo directory hierarchy khi chưa được phép.

---

## 03. TARGET SOURCE ARCHITECTURE

### 03.1. Architectural principle

Source code sở hữu computational logic.

Configuration sở hữu experiment parameters.

Notebook sở hữu narrative, orchestration và presentation.

Documentation sở hữu decisions, traceability và workflow.

Một responsibility chỉ có một canonical implementation.

### 03.2. Proposed target tree

Các file dưới đây đều là proposal. Không có file nào được xác nhận đã tồn tại chỉ vì xuất hiện trong tree.

```text
lab_1/
├── config/
│   ├── environment_config.py
│   ├── baseline_config.py
│   ├── discretization_config.py
│   ├── dynamic_programming_config.py
│   └── evaluation_config.py
├── src/
│   ├── contracts.py
│   ├── environments/
│   │   ├── factory.py
│   │   └── inspection.py
│   ├── agents/
│   │   └── random_agent.py
│   ├── experiments/
│   │   ├── episode_runner.py
│   │   └── random_baseline.py
│   ├── mdp/
│   │   ├── specification.py
│   │   ├── discretization.py
│   │   ├── sampling.py
│   │   └── empirical_model.py
│   ├── dynamic_programming/
│   │   ├── bellman.py
│   │   ├── value_iteration.py
│   │   └── policy_iteration.py
│   ├── evaluation/
│   │   ├── policy_adapter.py
│   │   ├── evaluate_rollouts.py
│   │   └── metrics.py
│   └── visualization/
│       ├── baseline_plots.py
│       ├── discretization_plots.py
│       ├── dp_plots.py
│       └── comparison_plots.py
└── notebook/
    └── lab1_reinforcement_learning_baseline.ipynb
```

Tree chỉ hiển thị file đề xuất và notebook chính để tập trung vào architecture. Toàn bộ README, .gitkeep và __tests__ hiện có phải được bảo toàn.

### 03.3. File ownership matrix

| File/module | Canonical owner | Responsibility | Reviewer/consumer |
|---|---|---|---|
| environment_config.py | Thường | Environment IDs, runtime options, master seed | Tất cả |
| baseline_config.py | Viên | Baseline budgets, rolling window | Nhật |
| discretization_config.py | Lạc | Bins, ranges, encoding conventions | Minh, Nhật |
| dynamic_programming_config.py | Minh | Sampling, gamma, tolerances, planning limits | Lạc, Nhật |
| evaluation_config.py | Nhật | Evaluation protocol, seeds, timing scope | Viên, Minh |
| contracts.py | Nhật, đề xuất | Shared schemas và interfaces | Cả nhóm |
| environments/factory.py | Thường | Environment construction | Viên, Minh, Nhật |
| environments/inspection.py | Thường | Environment metadata | Lạc, Nhật |
| agents/random_agent.py | Viên | Uniform random policy | Minh, Nhật |
| experiments/episode_runner.py | Viên | Generic rollout lifecycle | Minh, Nhật |
| experiments/random_baseline.py | Viên | Baseline orchestration | Nhật |
| mdp/specification.py | Lạc | MDP description, state semantics | Minh, Nhật |
| mdp/discretization.py | Lạc | Encode, flatten, unflatten | Minh, Nhật |
| mdp/sampling.py | Minh | Transition collection | Lạc, Nhật |
| mdp/empirical_model.py | Minh | Sparse model estimation, validation | Nhật |
| dynamic_programming/bellman.py | Minh | Shared Bellman computations | Nhật |
| dynamic_programming/value_iteration.py | Minh | Value Iteration | Nhật |
| dynamic_programming/policy_iteration.py | Minh | Policy Iteration | Nhật |
| evaluation/policy_adapter.py | Nhật | Discrete policy to raw-observation interface | Lạc, Minh |
| evaluation/evaluate_rollouts.py | Nhật | Fair policy comparison | Viên |
| evaluation/metrics.py | Nhật | Shared statistical aggregation | Viên, Minh |
| visualization/baseline_plots.py | Viên | Random Agent figures | Nhật |
| visualization/discretization_plots.py | Lạc | Bin and state-space illustrations | Minh |
| visualization/dp_plots.py | Minh | Planning diagnostics | Nhật |
| visualization/comparison_plots.py | Nhật | Final performance comparison | Cả nhóm |
| Official notebook | Nhật, đề xuất | Serial integration | Cả nhóm |

Việc tách policy_adapter.py là proposal bổ sung để không đưa CartPole-specific discretization logic vào generic Episode Runner.

Nếu repository có module tương đương, phải ưu tiên tái sử dụng.

### 03.4. Dependency direction

```text
Configuration / Leaf Contracts
                 |
                 v
       Environment Factory
                 |
                 v
        Generic Episode Runner
          |              |
          v              v
    Random Baseline   Transition Collection
                             ^
                             |
                    State Discretizer
                             |
                             v
                       Empirical MDP
                             |
                    Shared Bellman Core
                      |             |
                      v             v
               Value Iteration  Policy Iteration
                      |             |
                      +------+------+
                             v
                       Policy Adapter
                             |
                             v
                   Real-env Evaluation
                             |
                             v
                     Metrics / Figures
                             |
                             v
                    Official Notebook
```

Shared metrics phải là leaf utility, chỉ nhận records và arrays. Không import Episode Runner, baseline orchestration hoặc DP solvers, nhằm tránh circular dependencies.

Visualization chỉ nhận result objects và configuration trình bày.

Configuration không import algorithm modules. Notebook không được import từ source.

### 03.5. Packaging and import strategy

Chưa chọn absolute import path vì chưa kiểm tra actual package hierarchy, __init__.py, project installation và kernel CWD.

Ưu tiên cơ chế packaging hiện có của repository.

Không sử dụng sys.path.append tùy tiện, không phụ thuộc machine-local absolute path và không tạo hai package cùng tên gây import ambiguity.

Nếu contracts.py chứa cả data schemas và interfaces, file này không được import algorithm hoặc configuration implementation.

### 03.6. Coding conventions

Sử dụng snake_case cho Python modules, functions và variables; PascalCase cho types/classes; UPPER_SNAKE_CASE cho constants thực sự.

Không thêm source comments, explanatory docstrings, decorative icons, emoji, ASCII banners hoặc commented-out code. Nếu governance thực tế bắt buộc docstrings, ghi nhận conflict trước khi triển khai.

Sử dụng Markdown documentation để giải thích toán học và thuật toán.

---

## 04. SHARED CONFIGURATION & API CONTRACTS

### 04.1. Configuration registry

Mỗi parameter chỉ được định nghĩa tại một canonical configuration owner. Giá trị sau đây là proposed defaults, trừ những yêu cầu được đánh dấu PDF_REQUIRED hoặc OWNER_REQUIRED.

| Key | Proposed value | Owner | Authority |
|---|---|---|---|
| cartpole_env_id | CartPole-v1 | Thường | NEEDS_VERIFICATION |
| mountaincar_env_id | MountainCar-v0 | Thường | NEEDS_VERIFICATION |
| render_mode | None | Thường | PROPOSED_DEFAULT |
| environment_horizon | Registered default | Thường | NEEDS_VERIFICATION |
| master_seed | 42 | Thường | PROPOSED_DEFAULT |
| seed_streams | baseline, sampling, validation, evaluation | Thường | PROPOSED_DEFAULT |
| baseline_episodes | At least 100 | Viên | PDF_REQUIRED minimum |
| baseline_scope | 100 episodes per environment | Viên | PROPOSED_DEFAULT |
| rolling_window | 10 episodes | Viên | PROPOSED_DEFAULT |
| bins_per_dimension | (10,10,10,10) | Lạc | PROPOSED_DEFAULT, PDF example |
| cart_position_range | [-2.4,2.4] | Lạc | NEEDS_VERIFICATION |
| cart_velocity_range | [-3,3] | Lạc | PROPOSED_DEFAULT |
| pole_angle_range | ±12 degrees, converted to radians | Lạc | NEEDS_VERIFICATION |
| pole_velocity_range | [-3.5,3.5] | Lạc | PROPOSED_DEFAULT |
| overflow_strategy | Clip and report | Lạc | PROPOSED_DEFAULT |
| index_order | C-order | Lạc | PROPOSED_DEFAULT |
| terminal_index | N | Lạc | PROPOSED_DEFAULT |
| sampling_checkpoints | 10k, 50k, 100k transitions | Minh | PROPOSED_DEFAULT |
| sampling_hard_cap | 200k transitions | Minh | PROPOSED_DEFAULT |
| validation_budget | 10k separate transitions | Minh | PROPOSED_DEFAULT |
| sampling_policy | Uniform random | Minh | PROPOSED_DEFAULT |
| gamma | 0.99 | Minh | PROPOSED_DEFAULT |
| vi_tolerance | 1e-6 | Minh | PROPOSED_DEFAULT |
| pi_evaluation_tolerance | 1e-8 | Minh | PROPOSED_DEFAULT |
| optimality_residual_tolerance | 1e-6 | Minh | PROPOSED_DEFAULT |
| vi_max_sweeps | 5000 | Minh | PROPOSED_DEFAULT |
| pi_max_outer_iterations | 100 | Minh | PROPOSED_DEFAULT |
| pi_max_inner_sweeps | 5000 | Minh | PROPOSED_DEFAULT |
| unknown_action_strategy | Mask | Minh | PROPOSED_DEFAULT |
| unknown_state_strategy | Fixed zero planning boundary | Minh | PROPOSED_DEFAULT |
| terminal_strategy | Separate absorbing sentinel | Minh | PROPOSED_DEFAULT |
| truncation_strategy | Bootstrap, external cutoff | Minh | PROPOSED_DEFAULT |
| tie_break | Lowest valid action index | Minh | PROPOSED_DEFAULT |
| evaluation_episodes | 100 per policy | Nhật | PROPOSED_DEFAULT |
| evaluation_policies | Random, VI, PI | Nhật | PROPOSED_DEFAULT |
| rollout_fallback | Uniform random | Nhật | PROPOSED_DEFAULT |
| timing_repetitions | 3, if resource budget permits | Nhật | PROPOSED_DEFAULT |
| planning_wall_time_cap | 120 seconds per solver run | Minh | PROPOSED_DEFAULT |
| model_memory_budget | 256 MiB for model arrays | Minh | PROPOSED_DEFAULT |
| notebook_resource_budget | Based on actual machine | Nhật | PENDING_DECISION |
| code_comments | Forbidden | All | OWNER_REQUIRED |

Velocity ranges là giả định kỹ thuật ban đầu, không phải giới hạn vật lý chính thức của CartPole. Lạc và Minh phải kiểm tra clipping frequency trên development samples độc lập với final evaluation trước khi freeze spec.

Nếu thay đổi ranges hoặc bins sau khi build model, phải invalidate toàn bộ transitions đã encode, empirical model và DP policies liên quan.

Time cap và memory budget là giới hạn dự kiến, không bảo đảm thuật toán sẽ hội tụ trong giới hạn đó.

### 04.2. Shared type conventions

| Type | Representation |
|---|---|
| Observation | NumPy float array, shape (d,) |
| CartPoleObservation | NumPy float array, shape (4,) |
| Action | Python int, zero-based |
| StateIndex | Python int, zero-based |
| EpisodeIndex | Python int, zero-based |
| Reward | Finite float |
| Seed | Nonnegative integer |
| StateValues | float64 array, shape (N+1,) |
| PolicyArray | Integer array, shape (N+1,) |
| Figure | Matplotlib Figure |
| Fingerprint | SHA-256 string của canonical serialized specification |

N là số ordinary discrete states. Chỉ số N dành cho terminal sentinel, không tương ứng observation thông thường.

Policy array sử dụng -1 cho terminal hoặc states không có supported action. -1 không được truyền vào env.step.

### 04.3. Contract register

**C01 — EnvironmentConfig**

Fields:

- env_ids: tuple[str, ...]
- render_mode: str | None
- master_seed: int
- max_episode_steps: int | None, None nghĩa là không override registered horizon
- environment_kwargs: mapping[str, mapping]
- expected_versions: mapping[str, str], có thể chưa xác định trước inspection

Owner: Thường. Consumer: tất cả.

Validation: env_id hợp lệ, không silently override reward mode hoặc time limit.

**C02 — EnvironmentInfo**

Fields:

- env_id: str
- gymnasium_version: str
- observation_shape: tuple[int, ...]
- observation_dtype: str
- observation_low/high: arrays
- observation_names/units: tuple[str, ...]
- action_count: int
- action_descriptions: tuple[str, ...]
- reward_rule: str
- termination_rule: str
- truncation_rule: str
- max_episode_steps: int
- wrapper_names: tuple[str, ...]
- environment_options: mapping

Owner: Thường. Consumer: cả nhóm.

Observation bounds có thể chứa infinity. Không sử dụng chúng trực tiếp làm discretization edges nếu không hữu hạn.

**C03 — Policy interface**

Proposed call signature:

```python
Policy(observation: Observation, rng: Generator) -> int
```

Mỗi policy callable phải nhận raw observation và explicit RNG, trả một valid integer action.

Random policy sử dụng uniform integer sampling. DP policy adapter thực hiện encoding bên trong. Episode Runner không cần biết policy thuộc VI hay PI.

Policy không được sửa observation input, không được train hoặc làm thay đổi model trong final evaluation.

**C04 — EpisodeResult**

Fields:

- env_id: str
- policy_id: str
- episode_index: int
- reset_seed: int
- action_seed: int
- episode_return: float
- episode_length: int
- terminated: bool
- truncated: bool
- fallback_steps: int | None

Fallback steps được lấy từ instrumentation của DP adapter, không phải đoán từ observation. Random policy mặc định không áp dụng fallback.

Owner: Viên. Consumer: Nhật, Minh.

**C05 — BaselineResult**

Fields:

- episodes: tuple[EpisodeResult, ...]
- summaries: mapping[env_id, EpisodeSummary]
- rolling_means: mapping[env_id, float array]
- config_fingerprint: str
- run_metadata: RunMetadata

Mỗi summary phải chứa sample count, mean, standard deviation, median, minimum, maximum và length statistics.

**C06 — DiscretizationSpec**

Fields:

- dimension_names: tuple[str, str, str, str]
- units: tuple[str, str, str, str]
- bins: tuple[int, int, int, int]
- edges: tuple[float arrays, ...]
- index_order: str
- overflow_strategy: str
- num_states: int
- terminal_index: int
- schema_version: str
- fingerprint: str

Mỗi dimension có n_i + 1 edges để tạo n_i bins.

Edges phải hữu hạn, tăng nghiêm ngặt và được freeze trước khi encode model samples chính thức.

**C07 — StateDiscretizer**

```python
encode(observation: Observation) -> int
encode_tuple(observation: Observation) -> tuple[int, ...]
flatten(bin_indices: tuple[int, ...]) -> int
unflatten(state_index: int) -> tuple[int, ...]
```

Owner: Lạc.

Invariant:

- encode trả ordinary state index thuộc [0,N-1].
- Input observation sai shape hoặc nonfinite phải báo lỗi rõ ràng.
- flatten và unflatten phải là phép nghịch đảo trên ordinary indices.
- Không tồn tại phép inverse duy nhất từ discrete index về raw observation.

Clipping diagnostics được cung cấp bằng API riêng hoặc result object, không sửa ngầm behavior của encode.

**C08 — TransitionRecord**

Fields:

- state_index: int
- action_index: int
- reward: float
- next_state_index: int
- terminated: bool
- truncated: bool
- episode_index: int
- step_index: int
- sample_id: int

Nếu terminated=True, next_state_index=N.

Nếu truncated=True nhưng terminated=False, next_state_index vẫn là ordinary encoded state.

Không tạo transition nối trạng thái cuối episode với observation của lần reset kế tiếp.

**C09 — EmpiricalMDP**

Sử dụng sparse representation theo từng state-action row.

Fields:

- num_states: int
- num_actions: int
- terminal_index: int
- row_offsets: integer array, shape (N*A+1,)
- successor_indices: integer array, shape (E,)
- probabilities: float64 array, shape (E,)
- transition_counts: integer array, shape (E,)
- visit_counts: integer array, shape (N,A)
- expected_rewards: float64 array, shape (N,A)
- known_action_mask: bool array, shape (N,A)
- spec_fingerprint: str
- environment_fingerprint: str
- model_fingerprint: str
- sampling_metadata: RunMetadata

E là số distinct observed successor edges.

Row index được xác định bởi s*A+a.

Unknown rows có zero edges, visit count bằng 0, known_action_mask=False và expected reward không được sử dụng trong backup. Đề xuất dùng NaN để biểu diễn reward chưa biết, với validation mask rõ ràng.

Terminal sentinel không có action row, được xử lý bằng boundary condition V(N)=0.

Owner: Minh.

**C10 — DPResult**

Fields:

- algorithm_id: str
- values: float64 array, shape (N+1,)
- policy: integer array, shape (N+1,)
- converged: bool
- stop_reason: str
- residual_history: float array
- final_optimality_residual: float
- vi_sweeps: int | None
- pi_outer_iterations: int | None
- pi_inner_sweeps: int | None
- policy_change_history: integer array
- backup_count: int
- edge_evaluation_count: int
- planning_time_seconds: float
- model_fingerprint: str
- spec_fingerprint: str
- gamma: float
- run_metadata: RunMetadata

Các metrics không áp dụng phải là None hoặc NOT_APPLICABLE, không gán số 0 để giả lập kết quả.

**C11 — EvaluationResult**

Fields:

- policy_id: str
- episodes: tuple[EpisodeResult, ...]
- summary: EpisodeSummary
- fallback_frequency: float | None
- evaluation_seed_fingerprint: str
- environment_fingerprint: str
- policy/model/spec fingerprints nếu áp dụng
- run_metadata: RunMetadata

**C12 — RunMetadata**

Fields:

- run_id
- timestamp
- Python và library versions
- configuration snapshot/fingerprint
- seed stream và seeds sử dụng
- environment ID, options, wrappers
- execution status
- stop reason
- actual resource measurements nếu có
- source revision nếu truy cập được

Không dùng timestamp làm seed mặc định.

### 04.4. Public API register

Đây là proposed function signatures, chưa phải source đã triển khai.

| Module | Public signature | Return |
|---|---|---|
| factory | make_environment(env_id: str, config: EnvironmentConfig) | Env |
| inspection | inspect_environment(env_id: str, config: EnvironmentConfig) | EnvironmentInfo |
| inspection | collect_environment_infos(config: EnvironmentConfig) | tuple[EnvironmentInfo, ...] |
| inspection | get_runtime_report() | RuntimeReport |
| random_agent | make_random_policy(action_count: int) | Policy |
| episode_runner | run_episode(env: Env, policy: Policy, seeds: EpisodeSeeds, episode_index: int, transition_sink: TransitionSink \| None = None) | EpisodeResult |
| episode_runner | run_episodes(env_id: str, policy: Policy, environment_config: EnvironmentConfig, seeds: SeedSchedule) | tuple[EpisodeResult, ...] |
| random_baseline | run_random_baseline(environment_config: EnvironmentConfig, config: BaselineConfig) | BaselineResult |
| specification | describe_cartpole_mdp(info: EnvironmentInfo, gamma: float) | MDPSpecification |
| discretization | build_discretizer(config: DiscretizationConfig) | StateDiscretizer |
| discretization | describe_discretization(discretizer: StateDiscretizer) | DiscretizationReport |
| sampling | collect_transitions(environment_config: EnvironmentConfig, discretizer: StateDiscretizer, config: DPConfig) | SamplingResult |
| empirical_model | estimate_empirical_mdp(samples: SamplingResult, discretizer: StateDiscretizer) | EmpiricalMDP |
| empirical_model | validate_empirical_mdp(model: EmpiricalMDP) | ModelValidationReport |
| empirical_model | assess_model_predictions(model: EmpiricalMDP, heldout_samples: SamplingResult) | ModelPredictionReport |
| bellman | action_value(model: EmpiricalMDP, values: ndarray, state: int, action: int, gamma: float) | float |
| bellman | optimality_backup(model: EmpiricalMDP, values: ndarray, gamma: float) | ndarray |
| bellman | policy_backup(model: EmpiricalMDP, values: ndarray, policy: ndarray, gamma: float) | ndarray |
| bellman | greedy_policy_from_values(model: EmpiricalMDP, values: ndarray, gamma: float) | ndarray |
| value_iteration | value_iteration(model: EmpiricalMDP, config: DPConfig) | DPResult |
| policy_iteration | policy_iteration(model: EmpiricalMDP, config: DPConfig) | DPResult |
| policy_adapter | make_dp_policy(result: DPResult, model: EmpiricalMDP, discretizer: StateDiscretizer, config: EvaluationConfig) | Policy |
| evaluate_rollouts | compare_policies(model: EmpiricalMDP, vi_result: DPResult, pi_result: DPResult, discretizer: StateDiscretizer, environment_config: EnvironmentConfig, config: EvaluationConfig) | ComparisonResult |
| metrics | summarize_episodes(episodes: Sequence[EpisodeResult]) | EpisodeSummary |
| metrics | rolling_mean(values: ndarray, window: int) | ndarray |
| metrics | compare_planning_results(vi_result: DPResult, pi_result: DPResult) | PlanningComparison |
| baseline_plots | plot_random_baseline(result: BaselineResult, env_id: str) | Figure |
| discretization_plots | plot_discretization(report: DiscretizationReport) | Figure |
| dp_plots | plot_planning_convergence(comparison: PlanningComparison) | Figure |
| comparison_plots | plot_policy_comparison(result: ComparisonResult) | Figure |

Auxiliary structures cần freeze cùng contracts:

- EpisodeSeeds: reset_seed, action_seed.
- SeedSchedule: ordered tuple of EpisodeSeeds.
- TransitionSink: callable nhận raw transition và trả None.
- SamplingResult: transition records, coverage counts, sampling seed metadata, spec fingerprint, budget status.
- ComparisonResult: per-policy EvaluationResult, aggregate comparison table, protocol metadata.
- ModelValidationReport: validity flag, row-sum errors, count conservation, coverage, issue details.
- PlanningComparison: per-solver convergence, residual, iteration, computation và timing fields.
- RuntimeReport: observed dependency versions, Python/kernel info.
- MDPSpecification và DiscretizationReport: descriptive tables, state cardinality, conventions, assumption labels.

Data structures là proposal; lựa chọn dataclass, typed structure hoặc convention tương đương phụ thuộc GOV01–GOV09.

### 04.5. Error semantics

ValueError: invalid configuration, observation, shape, seed hoặc incompatible schema.

Environment construction errors: preserve actual cause, không silently switch environment.

Model validation error: stop planning nếu probability, counts hoặc fingerprint không hợp lệ.

Budget exhaustion: trả result status phù hợp và convergence flag=False nếu solver chưa đạt tiêu chuẩn; không đánh dấu thành công.

Unknown-state fallback là behavior được thiết kế trước, không phải cơ chế che giấu mọi exception.

---

## 05. TEAM COORDINATION & HANDOFF DESIGN

### 05.1. Responsibility matrix

A/R: accountable và responsible cho workstream.

C: consulted/reviewer.

I: informed.

| Workstream | Thường | Viên | Lạc | Minh | Nhật |
|---|---|---|---|---|---|
| Environment | A/R | C | C | C | I |
| Random Agent | C | A/R | I | C | C |
| Discretization | C | I | A/R | C | C |
| Empirical MDP | C | C | C | A/R | C |
| VI/PI | I | I | C | A/R | C |
| Evaluation | C | C | C | C | A/R |
| Shared contracts | C | C | C | C | A/R* |
| Notebook integration | C | C | C | C | A/R* |

Dấu * biểu thị vai trò bổ sung được đề xuất, chưa được owner phê duyệt.

### 05.2. Handoff register

| Handoff | Producer | Consumer | Mandatory deliverables |
|---|---|---|---|
| H01 | Thường | All | EnvironmentConfig, factory, metadata, version report |
| H02 | Viên | Minh, Nhật | Policy interface, Episode Runner, BaselineResult |
| H03 | Lạc | Minh, Nhật | Frozen spec, discretizer, fingerprint, mapping convention |
| H04 | Minh | Nhật | SamplingResult, validated EmpiricalMDP, coverage diagnostics |
| H05 | Minh | Nhật | VI/PI DPResult, convergence history, resource report |
| H06 | Nhật | All | EvaluationResult, comparison, unified notebook |
| H07 | All | Owner | Requirement evidence và final review |

Consumer phải xác nhận interface, config version, artifact fingerprints và known limitations trước khi sử dụng.

### 05.3. Relative workload

| Thành viên | Proposed effort weight | Workload rationale |
|---|---:|---|
| Thường | 2 | Dependency/runtime foundation |
| Viên | 3 | Generic episode execution và hai baseline environments |
| Lạc | 3 | State semantics, discretization và indexing |
| Minh | 5 | Sampling, model estimation và hai planning solvers |
| Nhật | 4 | Evaluation, scientific discussion, integration |

Đây là trọng số effort tương đối, không phải thời gian hoặc cam kết năng suất.

Minh có workload thuật toán lớn nhất. Viên có thể hỗ trợ review transition collection lifecycle; Lạc hỗ trợ kiểm tra model indexing; Nhật hỗ trợ review Bellman formulas và comparison methodology.

Không chuyển quyền sở hữu Q04C hoặc Q04D khỏi Minh.

### 05.4. Critical path

Governance → Contract Freeze → Thường → Lạc và runner dependency của Viên → Minh → Nhật → Final Group Review.

Viên và Lạc có thể phát triển độc lập sau khi environment contract và shared contracts được freeze, nếu workflow của con người cho phép.

---

## 06. MEMBER M01 — THƯỜNG

### 06.1. Objective and prerequisites

Requirement: Q01, Q02.

Read before work:

- Lab1.pdf, trang 1.
- Chapter1.pdf, trang 2–5 và 10–13.
- Official Gymnasium API.
- Actual repository rules, dependency manifest và latest approved overview.

Authorized future scope: environment_config.py, factory.py, inspection.py và các dependency files chỉ khi được phê duyệt riêng.

### 06.2. T01.1 — Runtime and dependency foundation

Kiểm tra Python version, package manager, virtual environment, notebook kernel và dependency definition thực tế.

Lập phương án cài gymnasium, numpy, matplotlib bằng package manager hiện hữu. Không tự lựa chọn pip, uv hoặc Conda khi chưa có căn cứ repository.

Headless execution là baseline; classic-control rendering extras chỉ thêm khi cần và được phép.

Expected output: version report, dependency installation instructions và runtime compatibility report.

Acceptance: Python interpreter và notebook kernel sử dụng đúng environment, required dependencies import được trong future authorized verification.

### 06.3. T01.2 — Environment configuration and factory

Files: environment_config.py, environments/factory.py.

API: make_environment, C01.

Steps:

1. Resolve environment ID từ config.
2. Kiểm tra ID thuộc supported environments.
3. Tạo env với registered defaults và approved kwargs.
4. Không tạo live env ở import time.
5. Không sửa reward mode hoặc time horizon âm thầm.
6. Caller sở hữu lifecycle và close env trong finally.

Failure handling: invalid env ID hoặc runtime incompatibility phải được báo rõ, không thay environment để chạy cho thành công.

Acceptance: cả CartPole-v1 và MountainCar-v0 được tạo bằng một canonical factory trong lượt kiểm tra được phép.

### 06.4. T01.3 — Environment inspection

File: environments/inspection.py.

API: inspect_environment, collect_environment_infos.

Thu thập observation shape, dtype, bounds, action space, action descriptions, spec, wrapper và horizon.

Metadata inspection phải tách khỏi demonstration rollout. Nếu cần minh họa reset/step, dùng một environment riêng được đóng sau khi hoàn tất.

Proposed table:

| Field | CartPole-v1 | MountainCar-v0 |
|---|---|---|
| Observation dimensions | 4 | 2 |
| State type | Continuous | Continuous |
| Action space | Discrete(2) | Discrete(3) |
| Observation components | Position, velocity, pole angle, angular velocity | Position, velocity |
| Default reward | +1 per step, including termination step | -1 per step |
| Natural termination | Cart position/pole angle vượt ngưỡng | Đạt vị trí đích theo cấu hình |
| TimeLimit | 500 steps | 200 steps |

Các giá trị trên là documented expectations từ Gymnasium, không phải observed outputs của repository.

CartPole observation bounds có thể rộng hơn termination limits; velocity bounds có thể vô hạn. MountainCar phải dùng bản action rời rạc, không đổi sang MountainCarContinuous.

### 06.5. T01.4 — Lifecycle contract

reset trả observation và info.

step trả next observation, reward, terminated, truncated và info.

Episode kết thúc khi terminated hoặc truncated.

Seed strategy phải tách reset RNG khỏi action RNG. Không reset mọi episode với cùng một seed.

Nguồn chính thức về CartPole, MountainCar và TimeLimit cần được đối chiếu đúng installed version trước khi đóng G02.

### 06.6. T01.5 — Answer Q02

Trong notebook N02, trả lời đủ năm câu hỏi cho từng environment:

a. Observation có bao nhiêu chiều và từng thành phần là gì?

b. State space liên tục hay rời rạc?

c. Action space thuộc loại nào?

d. Reward được tính thế nào, bao gồm termination step?

e. Điều kiện natural termination và truncation là gì?

Notebook calls đề xuất:

```python
runtime_report = get_runtime_report()
environment_infos = collect_environment_infos(environment_config)
display(runtime_report)
display(environment_infos)
```

Import paths được bổ sung sau packaging audit.

Handoff H01 cho cả nhóm.

Status: PLANNED / NOT_RUN.

---

## 07. MEMBER M02 — VIÊN

### 07.1. Objective and prerequisites

Requirement: Q03.

Read before work: Lab1.pdf trang 1; Chapter1.pdf trang 3–6, 12–13; Chapter2.pdf trang 7–9 và 22; shared Policy và EpisodeResult contracts.

Prerequisites: H01, G01.

Authorized future scope: baseline_config.py, random_agent.py, episode_runner.py, random_baseline.py, baseline_plots.py.

### 07.2. T02.1 — Random Agent

File: agents/random_agent.py.

API: make_random_policy(action_count: int) -> Policy.

Định nghĩa uniform policy:

pi_random(a|s) = 1/|A|.

CartPole có hai actions; MountainCar có ba actions.

Sử dụng explicit NumPy Generator để lấy integer action đồng đều. Không cần model parameters, optimizer hoặc policy update.

Policy phải hỗ trợ cả hai action counts.

Acceptance: future verification xác nhận không trả action ngoài action space.

### 07.3. T02.2 — Generic Episode Runner

File: experiments/episode_runner.py.

API: run_episode, run_episodes.

Ordered algorithm:

```text
Reset environment using episode reset seed
Initialize action RNG from action seed
Initialize episode return and episode length
Repeat:
    Obtain valid action from policy
    Step environment
    Add reward and increment episode length
    Send raw transition to optional transition sink
    Record terminated and truncated
    Stop if terminated or truncated
    Otherwise advance observation
Return EpisodeResult
```

run_episode nhận env đang được quản lý bởi caller.

run_episodes tạo env thông qua factory, lặp ordered seeds và bảo đảm close bằng finally.

Transition sink phải nhận dữ liệu ngay trong cùng transition, trước reset. Sink không thực hiện Bellman update hoặc sửa observation.

Failure handling: action không hợp lệ, nonfinite reward hoặc lỗi environment làm run thất bại với bằng chứng; không tự bỏ episode lỗi khỏi summary rồi báo đủ 100.

### 07.4. T02.3 — Random Baseline Experiment

File: experiments/random_baseline.py.

API: run_random_baseline.

Chạy tối thiểu 100 episodes cho mỗi environment theo cách diễn giải đề xuất của nhóm.

Mỗi experiment nhận seed stream riêng theo env_id.

Outputs:

- 100 EpisodeResult hoặc nhiều hơn cho CartPole.
- 100 EpisodeResult hoặc nhiều hơn cho MountainCar.
- Summary theo từng environment.
- Rolling mean.
- Run metadata.

Không dùng raw reward magnitude giữa CartPole và MountainCar để kết luận environment hoặc agent nào tốt hơn.

### 07.5. T02.4 — Baseline visualization

File: visualization/baseline_plots.py.

API: plot_random_baseline(result, env_id) -> Figure.

Hai biểu đồ riêng cho CartPole và MountainCar.

X-axis: episode number, hiển thị 1-based.

Y-axis: undiscounted episode return.

Thể hiện raw return và rolling mean với window=10 theo proposed config.

Rolling mean tại các episode đầu sử dụng số mẫu hiện có đến khi đủ window. Không fill missing đầu chuỗi bằng 0.

### 07.6. T02.5 — Scientific interpretation

Q03a: Reward trung bình là bao nhiêu?

Trả lời bằng actual mean của mỗi environment sau khi chạy.

Q03b: Có xu hướng tăng theo thời gian không?

Dựa vào curve và variability thực tế. Không kết luận trước khi có dữ liệu.

Q03c: Random Agent có hội tụ không?

Random Agent không học policy, nên không có policy-learning convergence. Sample mean có thể ổn định theo số lượng episodes trong các điều kiện lấy mẫu phù hợp.

Q03d: Vì sao cần learned/planned policy?

Vì random policy không sử dụng thông tin trạng thái để cải thiện quyết định theo mục tiêu dài hạn. Một policy được học hoặc lập kế hoạch có thể khai thác cấu trúc bài toán; hiệu quả thực tế cần đánh giá.

Notebook N03:

```python
baseline_result = run_random_baseline(
    environment_config,
    baseline_config
)
display(baseline_result.summaries)
display(plot_random_baseline(baseline_result, environment_config.env_ids[0]))
display(plot_random_baseline(baseline_result, environment_config.env_ids[1]))
```

Không định nghĩa loops hoặc rolling mean trong notebook.

Handoff H02: runner, Policy interface, baseline results và reproducibility metadata.

Status: PLANNED / NOT_RUN.

---

## 08. MEMBER M03 — LẠC

### 08.1. Objective and prerequisites

Requirement: Q04A, Q04B.

Read before work:

- Lab1.pdf trang 1–2.
- Chapter2.pdf trang 4–14.
- Chapter3.pdf trang 12–13.
- EnvironmentInfo từ Thường.
- Shared discretization contracts C06, C07.

Authorized future scope: discretization_config.py, specification.py, discretization.py, discretization_plots.py.

### 08.2. T03.1 — CartPole MDP formulation

File: mdp/specification.py.

API: describe_cartpole_mdp.

MDP = (S,A,P,R,gamma).

State:

s = (x, x_dot, theta, theta_dot)

| State component | Meaning | Unit |
|---|---|---|
| x | Cart position | m |
| x_dot | Cart velocity | m/s |
| theta | Pole angle | rad |
| theta_dot | Pole angular velocity | rad/s |

A = {0,1}.

Transition model của CartPole gốc do simulator xác định. Trong Lab 1, nhóm không được sử dụng dynamics nội bộ như một tabular true model thay cho yêu cầu ước lượng từ samples.

Reward: giữ nội dung gốc của PDF và ghi rõ documented Gymnasium default.

Natural termination được mô hình hóa riêng với external TimeLimit.

Mục tiêu planning đề xuất là discounted return với gamma=0.99. Mục tiêu đánh giá trong environment là undiscounted episode return theo Lab 1.

Hai objective liên quan nhưng không giống hoàn toàn.

### 08.3. T03.2 — Discretization specification

File: config/discretization_config.py.

Proposed baseline:

| Dimension | Range | Bins | Rationale |
|---|---|---:|---|
| Cart position | [-2.4,2.4] | 10 | Operating region |
| Cart velocity | [-3,3] | 10 | Provisional finite clipping range |
| Pole angle | [-pi/15,pi/15] | 10 | ±12 degrees |
| Pole angular velocity | [-3.5,3.5] | 10 | Provisional finite clipping range |

Đối chiếu tất cả bounds với actual environment version.

Hai velocity ranges phải được kiểm tra bằng development samples. Không điều chỉnh ranges bằng final evaluation trajectories.

Các edges được xây dựng đều trong từng finite range, với n+1 edges.

Bin convention:

- Các bins bên trong sử dụng left-closed, right-open.
- Bin cuối chứa upper endpoint.
- Observation hữu hạn vượt range được clip về boundary và ghi nhận clipping diagnostics.
- Nonfinite observation bị từ chối.
- True terminal đi thẳng vào terminal sentinel, không sử dụng regular encoder.

### 08.4. T03.3 — State indexing

File: mdp/discretization.py.

Số ordinary states:

N = n0*n1*n2*n3.

Với 10 bins mỗi chiều:

N = 10^4 = 10.000.

Total value-array size = N+1 = 10.001 nếu dùng terminal sentinel.

Flatten rule với C-order:

index = (((b0*n1+b1)*n2+b2)*n3+b3).

Ví dụ:

- Bin tuple (4,2,7,1).
- Bins mỗi dimension bằng 10.
- Flat index = 4271.

Unflatten(4271) phải trả (4,2,7,1).

Ordinary valid indices: 0 đến 9999.

Terminal sentinel: 10000.

Không nhầm terminal sentinel với state thường hoặc unknown state.

### 08.5. T03.4 — Complexity and visualization

File: visualization/discretization_plots.py.

API: describe_discretization, plot_discretization.

| Bins/dimension | Ordinary states |
|---:|---:|
| 5 | 625 |
| 10 | 10.000 |
| 20 | 160.000 |

Tăng số bins có thể giảm aggregation error nhưng làm tăng số state-action pairs, chi phí bộ nhớ, số samples cần thiết và độ thưa của model.

Không bảo đảm tăng bins sẽ cải thiện policy.

Visualization:

- Bin edges theo từng dimension.
- Hai chiều position–angle làm projection minh họa.
- Cardinality comparison.

Không tạo biểu đồ 2D rồi tuyên bố đó là toàn bộ không gian 4D.

### 08.6. T03.5 — Answer Q04A/B

Q04A-a: CartPole không phải MDP hữu hạn vì state variables nhận giá trị liên tục.

Q04A-b: Tabular DP không thể trực tiếp liệt kê toàn bộ state space liên tục; cần mô hình có thể thực hiện expected Bellman backups. Trong Lab, nhóm dùng finite approximation từ discretization và samples.

Q04B-a: Tăng số bins làm số trạng thái tăng theo tích của số bins các chiều.

Q04B-b: Đánh đổi giữa representation accuracy, sample coverage, memory, computation và policy performance.

Notebook N04–N05:

```python
mdp_specification = describe_cartpole_mdp(
    cartpole_info,
    dp_config.gamma
)
display(mdp_specification)

discretizer = build_discretizer(discretization_config)
discretization_report = describe_discretization(discretizer)
display(discretization_report)
display(plot_discretization(discretization_report))
```

cartpole_info được lấy qua canonical inspection lookup, không tự hardcode metadata.

Acceptance:

- Correct cardinality.
- Deterministic encoding.
- Valid indexing.
- Correct boundary handling.
- Frozen spec và fingerprint.
- Không có encoder trùng lặp.

Handoff H03 cho Minh và Nhật.

Status: PLANNED / NOT_RUN.

---

## 09. MEMBER M04 — MINH

### 09.1. Objective and prerequisites

Requirement: Q04C, Q04D.

Minh chịu trách nhiệm xây dựng computational core của Lab 1.

Read before work:

- Lab1.pdf trang 2.
- Chapter2.pdf trang 4–10 và 15–17.
- Chapter3.pdf trang 11–13.
- H01 environment contract.
- H02 episode lifecycle.
- H03 frozen discretization specification.
- Contracts C08–C10.

Authorized future scope: dynamic_programming_config.py, sampling.py, empirical_model.py, bellman.py, value_iteration.py, policy_iteration.py, dp_plots.py.

### 09.2. T04.1 — Transition sampling

File: mdp/sampling.py.

API: collect_transitions.

Collect raw transition:

(s,a,r,s',terminated,truncated).

Encode using Lạc's canonical discretizer.

Sampling baseline sử dụng Random Agent và sampling seed stream riêng.

Có thể sử dụng optional transition sink của Viên để tái sử dụng environment lifecycle. Nếu cần sampler riêng do transition-budget control, phải ghi rõ lý do và tái sử dụng factory, policy, seed contracts.

Không tạo state bằng cách sửa trực tiếp simulator internal state trong baseline này.

Proposed checkpoints: 10k, 50k, 100k samples, hard cap 200k.

Nếu đạt sample cap giữa episode, dừng collection và close environment. Ghi collection_cutoff trong metadata; không gán artificial natural termination hoặc transition sau reset.

### 09.3. T04.2 — Coverage diagnostics

Collect and report:

- Total transitions.
- Unique ordinary states visited.
- Unique state-action pairs visited.
- Number of observed successor edges.
- Visits per known state-action pair.
- Natural termination count.
- Truncation count.
- Clipping frequency per dimension.
- Percentage of unsupported states.
- Coverage changes across sample checkpoints.

Coverage được tính trên full discretization grid và, nếu phù hợp, bổ sung coverage của observed reachable subset.

Không đồng nhất toàn bộ 10.000 bins với reachable states.

### 09.4. T04.3 — Empirical transition model

File: mdp/empirical_model.py.

API: estimate_empirical_mdp.

Với observed state-action pairs:

N(s,a) = tổng số lần thực hiện action a tại state s.

N(s,a,s') = số lần transition đến s'.

P_hat(s'|s,a) = N(s,a,s') / N(s,a).

Reward estimation:

R_hat(s,a) = tổng rewards thu được tại (s,a) / N(s,a).

Sử dụng expected immediate reward R_hat(s,a) và sparse successor distribution.

Đây là cách biểu diễn phù hợp với công thức Value Iteration trong PDF.

Ví dụ toán học minh họa, không phải experiment:

Tại (s=12,a=0), giả sử có bốn transitions:

- Hai transitions đến state 13.
- Một transition đến state 22.
- Một transition đến terminal.

Khi đó xác suất lần lượt là 0.5, 0.25, 0.25.

Nếu cả bốn reward bằng 1, R_hat(12,0)=1.

Tổng xác suất bằng 1.

### 09.5. T04.4 — Unknown states and actions

Nếu N(s,a)=0, P_hat không xác định.

Chọn proposal thống nhất:

1. Mask unknown actions khỏi Bellman maximization.
2. Nếu một ordinary state không có supported action nào, đặt V(s)=0 như một fixed planning boundary.
3. Policy tại unsupported state sử dụng sentinel -1.
4. Khi rollout thực tế gặp -1, DP adapter sử dụng uniform random fallback.
5. Báo fallback frequency trong final evaluation.

Không tạo transition probability giả cho unknown rows.

Fixed zero boundary là giả định bi quan phù hợp với nonnegative CartPole rewards trong proposal này, không phải xác nhận unsupported state là terminal thật hoặc có giá trị thực bằng 0.

Policy sử dụng fallback ngoài environment có thể khác behavior mà planning model đại diện. Đây là model limitation phải được báo cáo.

### 09.6. T04.5 — Terminal and truncation semantics

True terminated:

- Reward được lưu đầy đủ một lần.
- next_state_index chuyển vào sentinel N.
- V(N)=0.
- Không bootstrap sau terminal.

External truncated:

- Episode collection kết thúc.
- next_state_index vẫn là ordinary state.
- Transition vẫn được dùng trong stationary model và có continuation value.

Nếu cả hai flags cùng True, true termination được ưu tiên trong Bellman semantics.

Planning sử dụng discounted stationary approximate MDP, còn actual rollout giữ environment TimeLimit.

Đây không phải exact finite-horizon model. Nếu muốn giải chính xác finite-horizon objective, cần biểu diễn remaining time trong state hoặc dùng time-dependent value functions; ngoài baseline proposal hiện tại.

### 09.7. T04.6 — Sparse model and memory design

Không tạo dense tensor shape (N,A,N) theo mặc định.

Với float64, A=2, chưa tính terminal:

| Ordinary states | Dense probability memory |
|---:|---:|
| 625 | 6,25 MB |
| 10.000 | 1,6 GB |
| 100.000 | 160 GB |
| 160.000 | 409,6 GB |

Đây là theoretical estimates, không phải measured memory.

Sparse representation sử dụng row_offsets, successor_indices, probabilities và counts. Memory complexity xấp xỉ O(N*A+E).

E là số distinct observed successor edges, thường không lớn hơn số transition samples.

Không bổ sung SciPy chỉ để lưu sparse model nếu NumPy-based representation đáp ứng yêu cầu.

### 09.8. T04.7 — Model validation

API: validate_empirical_mdp, assess_model_predictions.

Structural validation:

- Valid state/action indices.
- Correct array shapes.
- Row offsets monotonic và nhất quán.
- Counts conservation.
- Nonnegative finite probabilities cho observed rows.
- Probability sum gần 1.
- Unknown rows không bị hiểu thành valid zero-sum distributions.
- Expected rewards hữu hạn tại observed pairs.
- Terminal index và spec fingerprint nhất quán.

Predictive validation dùng held-out transition samples lấy từ separate seed stream, không dùng final policy evaluation data.

Report:

- Held-out pair coverage.
- Observed successor support hit rate trên known pairs.
- Assigned probability của held-out next states.
- Reward prediction error trên covered samples.
- Những pairs hoặc successors chưa được model hỗ trợ.

Không bỏ qua unseen outcomes để làm đẹp kết quả.

Không tuyên bố true transition probabilities đã được xác định chính xác. Sai số có thể đến từ finite sampling, state aggregation, sampling distribution và clipping.

### 09.9. T04.8 — Shared Bellman core

File: dynamic_programming/bellman.py.

Với supported action:

Q_V(s,a) = R_hat(s,a) + gamma * sum[P_hat(s'|s,a) * V(s')].

Terminal continuation value bằng 0.

Optimality backup:

V_new(s) = max Q_V(s,a) trên supported actions.

Policy backup:

V_new(s) = Q_V(s,policy(s)).

Unsupported states và terminal sentinel được giữ ở fixed zero boundary.

Shared functions phải dùng một implementation của terminal/unknown semantics cho cả VI và PI.

Ví dụ kiểm chứng lý thuyết:

Nếu R_hat=1, gamma=0.9, hai successors có probabilities 0.6 và 0.4, values lần lượt là 5 và 0:

Q_V = 1 + 0.9*(0.6*5 + 0.4*0) = 3.7.

Ví dụ này dùng cho future verification, không phải actual model output.

### 09.10. T04.9 — Value Iteration

File: dynamic_programming/value_iteration.py.

API: value_iteration(model,config) -> DPResult.

Input: validated empirical model và frozen DPConfig.

Output: value function, greedy policy và convergence diagnostics.

Proposed synchronous algorithm:

```text
Initialize all state values to zero
Repeat within sweep and wall-time budgets:
    Compute Bellman optimality backup from previous values
    Preserve terminal and unknown-state boundary values
    Compute update residual
    Replace previous values
    Stop if required convergence criteria are met
Extract greedy policy over supported actions
Compute final Bellman optimality residual
Return DPResult
```

Residual theo update:

delta_k = max_s |V_(k+1)(s)-V_k(s)|.

Final optimality residual:

residual = ||T*V-V||_infinity.

Không dựa duy nhất vào policy stability hoặc một sweep có thay đổi nhỏ nếu final residual chưa đạt tiêu chuẩn đã freeze.

Tie-breaking sử dụng lowest valid action index, với numerical tolerance được ghi rõ.

### 09.11. T04.10 — Policy Iteration: Policy Evaluation

File: dynamic_programming/policy_iteration.py.

Initialize policy bằng lowest supported action trên mỗi known state; unsupported states sử dụng -1.

Đối với fixed policy, iterative evaluation thực hiện:

V_new(s) = R_hat(s,pi(s)) + gamma * sum[P_hat(s'|s,pi(s))*V(s')].

Sử dụng tolerance và bounded inner sweeps.

Nếu policy evaluation chưa hội tụ trong budget, record EVALUATION_BUDGET_EXHAUSTED. Không đánh dấu PI hội tụ chỉ vì action không thay đổi.

### 09.12. T04.11 — Policy Improvement

Sau policy evaluation, chọn greedy action dựa trên evaluated values.

```text
Initialize valid policy
Repeat within outer-iteration and wall-time budgets:
    Evaluate current policy using shared Bellman core
    Stop with failure status if evaluation budget is exhausted
    Compute greedy improvement
    Count changed policy actions
    Replace policy
    Check policy stability
    Check Bellman optimality residual
Return values, policy and complete diagnostics
```

PI sử dụng iterative numerical policy evaluation, không tuyên bố exact analytical matrix solution.

Nếu policy thay đổi tại lần cuối trước khi hết budget, cần đánh dấu values tương ứng policy nào; không xuất value-policy pair thiếu nhất quán mà không ghi chú.

Convergence chỉ được báo khi policy stability và final residual thỏa agreed criteria.

### 09.13. T04.12 — VI versus PI comparison

So sánh trên cùng:

- Empirical model fingerprint.
- Discretization fingerprint.
- Gamma.
- Terminal and unknown-state semantics.
- Valid action mask.
- Comparable final residual target.
- Hardware và timing measurement boundaries.

| Metric | VI | PI |
|---|---|---|
| Outer iterations | NOT_APPLICABLE | Required |
| VI sweeps | Required | NOT_APPLICABLE |
| Inner evaluation sweeps | NOT_APPLICABLE | Required |
| Total backup computations | Required | Required |
| Successor edge evaluations | Required | Required |
| Final optimality residual | Required | Required |
| Planning wall time | Required | Required |
| Convergence flag | Required | Required |
| Actual memory measurement | If available | If available |

Một outer iteration của PI không tương đương một sweep VI.

Tách solver-only time khỏi model collection và model estimation.

Nếu benchmark lặp lại, báo số lần chạy, median time hoặc variability. Không ghi thời gian hoặc memory chưa đo.

### 09.14. Answer Q04C/D

Q04C-a: Cần bao nhiêu samples?

Không có một sample count phổ quát. Đánh giá dựa trên coverage, visits per pair, transition estimate stability và held-out diagnostics theo nhiều checkpoints.

Q04C-b: Model có chính xác không?

Model là finite empirical approximation. Structural validity không đồng nghĩa predictive accuracy hoặc exact dynamics.

Q04D-a: Phương pháp nào hội tụ nhanh hơn?

Trả lời sau khi có comparable planning time, backup counts và residuals. Không chỉ đếm số outer iterations.

Q04D-b: Phương pháp nào tốn tài nguyên hơn?

So sánh actual computation, memory nếu đo được và algorithmic complexity. PI có thêm iterative policy evaluation; VI có thể cần nhiều optimality sweeps.

### 09.15. Notebook responsibilities

N06: sample collection methodology.

N07: model estimation, validation và coverage.

N08: Value Iteration.

N09: Policy Iteration.

N10: planning comparison.

Proposed calls:

```python
samples = collect_transitions(
    environment_config,
    discretizer,
    dp_config
)
display(samples.coverage)

empirical_model = estimate_empirical_mdp(samples, discretizer)
model_validation = validate_empirical_mdp(empirical_model)
display(model_validation)
```

```python
vi_result = value_iteration(empirical_model, dp_config)
pi_result = policy_iteration(empirical_model, dp_config)

planning_comparison = compare_planning_results(
    vi_result,
    pi_result
)
display(planning_comparison)
display(plot_planning_convergence(planning_comparison))
```

Solver entrypoints phải tự bảo vệ khỏi invalid model; notebook không chịu trách nhiệm validate bằng custom algorithm.

### 09.16. Acceptance and handoff

- Sample budget và coverage được báo rõ.
- Không có fake probability.
- Unknown/terminal semantics nhất quán.
- VI và PI sử dụng cùng model.
- Không chạy unbounded loops.
- Policy outputs chứa valid supported actions hoặc declared sentinel.
- Convergence flags phản ánh kết quả thực.
- Không tuyên bố optimal policy của CartPole gốc chỉ vì approximate DP hội tụ.

Handoff H04 và H05 cho Nhật.

Status: PLANNED / NOT_RUN.

---

## 10. MEMBER M05 — NHẬT

### 10.1. Objective and prerequisites

Requirement: Q04E, Q05.

Additional proposed role: shared contract coordination và notebook integration.

Read before work:

- Lab1.pdf trang 2–3.
- Chapter1.pdf trang 6.
- Chapter2.pdf trang 8–17.
- H01–H05 contracts, configs, result objects và limitations.
- Latest governance/ADR/approved plans.

Authorized future scope: evaluation_config.py, policy_adapter.py, evaluate_rollouts.py, metrics.py, comparison_plots.py và official notebook theo integration permission.

### 10.2. T05.1 — DP Policy Adapter

File: evaluation/policy_adapter.py.

API: make_dp_policy.

Ordered behavior:

1. Verify model/spec/environment fingerprints.
2. Nhận raw CartPole observation.
3. Encode qua canonical StateDiscretizer.
4. Tra policy array của VI hoặc PI.
5. Nếu action hợp lệ và supported, sử dụng action.
6. Nếu policy sentinel do unsupported state, sử dụng declared uniform random fallback.
7. Ghi instrumentation fallback.
8. Trả valid integer action.

Không dùng encoder riêng.

Fingerprint mismatch là hard error, không được giải quyết bằng cách reshape hoặc cắt policy array.

### 10.3. T05.2 — Fair evaluation protocol

File: evaluation/evaluate_rollouts.py.

API: compare_policies.

Policies:

- Uniform Random Agent.
- Value Iteration Policy.
- Policy Iteration Policy.

Evaluation environment: CartPole-v1, cùng reward mode, wrappers và horizon.

Mỗi policy chạy 100 evaluation episodes theo proposed config.

Ba policy nhận cùng ordered initial-reset seeds. Action RNG streams tách biệt với model sampling và baseline exploration.

Không cập nhật model, discretizer hoặc policy trong evaluation.

Random Agent tại Q03 có thể dùng baseline seeds khác. Nếu khác, chạy lại Random Agent trên final evaluation seeds; bảo toàn Q03 results riêng.

MountainCar không thuộc DP comparison của Q04E.

Nếu DP solver không hội tụ, kết quả chỉ được đánh giá như một approximate/nonconverged policy có nhãn rõ, nếu policy thực sự hợp lệ và owner cho phép. Không gọi là converged optimal policy.

### 10.4. T05.3 — Shared metrics

File: evaluation/metrics.py.

Proposed outputs per policy:

- Number of episodes.
- Mean episode return.
- Sample standard deviation.
- Median return.
- Min/max return.
- Mean episode length.
- Termination/truncation counts.
- Fallback frequency.
- Seed metadata.

Mean return:

Mean = sum(episode returns)/K.

Sample standard deviation:

SD = sqrt(sum((return_i-Mean)^2)/(K-1)), với K>=2.

Nếu K=1, sample SD là NOT_APPLICABLE.

Fallback frequency:

Number of fallback decisions / total decisions.

Random Agent không có DP fallback, nên metric này là NOT_APPLICABLE.

Có thể bổ sung paired differences giữa các policy trên cùng reset seeds, với uncertainty được mô tả đúng phạm vi. Không khẳng định statistical significance nếu không thực hiện kiểm định phù hợp.

### 10.5. T05.4 — Scientific comparison

File: visualization/comparison_plots.py.

Figure plan:

- Return distribution theo policy.
- Mean return comparison với error bars được ghi nhãn SD hoặc CI.
- Episode return traces.
- Separate planning convergence curves từ Minh.

Final comparison table:

| Metric | Random | VI | PI |
|---|---|---|---|
| Mean return | NOT_RUN | NOT_RUN | NOT_RUN |
| Standard deviation | NOT_RUN | NOT_RUN | NOT_RUN |
| Median return | NOT_RUN | NOT_RUN | NOT_RUN |
| Mean episode length | NOT_RUN | NOT_RUN | NOT_RUN |
| Termination count | NOT_RUN | NOT_RUN | NOT_RUN |
| Truncation count | NOT_RUN | NOT_RUN | NOT_RUN |
| Fallback frequency | N/A | NOT_RUN | NOT_RUN |
| Planning convergence | N/A | NOT_RUN | NOT_RUN |
| Planning time | N/A | NOT_RUN | NOT_RUN |

Random Agent có thể không cải thiện theo episode vì policy không học.

VI/PI được lập kế hoạch trước evaluation, nên evaluation curve không phải training curve.

Không xem variability thấp hơn tự động đồng nghĩa policy tốt hơn; phải xét cả performance level.

### 10.6. T05.5 — Answer Q05

Q05a. Dynamic Programming có cần environment model không?

Có, đối với các thuật toán DP trong Lab, cần transition/reward model hoặc cơ chế tính expected Bellman backup tương đương. Đây là đặc điểm của model-based planning.

Q05b. Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?

Vì CartPole simulator không cung cấp trực tiếp finite tabular transition model tương ứng discretized states mà Lab sử dụng. Cần xây dựng approximation từ samples.

Nếu model phù hợp đã biết chính xác, việc ước lượng từ samples không phải điều kiện bắt buộc.

Q05c. Với 100.000 states, DP có còn khả thi không?

Phụ thuộc số actions, sparsity, reachable states, number of sweeps, hardware và memory budget.

Dense float64 probability tensor với hai actions cần khoảng 160 GB chưa kể overhead. Sparse representation có thể giúp bài toán khả thi hơn, nhưng không bảo đảm planning time thấp.

Q05d. Vì sao DP khó áp dụng trực tiếp cho continuous environments?

Tabular DP cần các states và actions có thể biểu diễn hoặc duyệt thích hợp. Continuous spaces không thể liệt kê bằng bảng hữu hạn; expected backup có thể yêu cầu tích phân và tối ưu liên tục.

Discretization là một phương pháp xấp xỉ, không phải phương pháp bảo toàn hoàn toàn original dynamics.

Q05e. Ưu điểm và nhược điểm lớn nhất của model-based DP?

Ưu điểm: có thể lập kế hoạch có hệ thống từ mô hình và tái sử dụng model mà không cần tương tác thực tế tại mỗi Bellman backup.

Nhược điểm: cần model đủ tin cậy; model estimation, representation errors và state-space explosion có thể làm tăng chi phí và làm lệch policy.

Mỗi câu trả lời cuối cùng phải liên kết với actual Lab outputs khi phù hợp.

### 10.7. T05.6 — Notebook integration

Nhật nhận Markdown narrative, proposed cell calls và source handoffs từ từng thành viên.

Không sửa source của thành viên khác khi chưa được phép.

Đảm bảo:

- Một notebook cuối cùng.
- Không hardcoded experiment parameters.
- Không implementation functions/classes.
- Không custom rollout hoặc DP loops.
- Không inline metric formulas được triển khai bằng Python.
- Không stale outputs được trình bày như kết quả mới.
- Không fabricated results.
- Không source comments hoặc decorative icons.

Proposed notebook call:

```python
comparison_result = compare_policies(
    empirical_model,
    vi_result,
    pi_result,
    discretizer,
    environment_config,
    evaluation_config
)
display(comparison_result.summary)
display(plot_policy_comparison(comparison_result))
```

Handoff H06 cho cả nhóm.

Status: PLANNED / NOT_RUN.

---

## 11. OFFICIAL NOTEBOOK CELL-LEVEL DESIGN

### 11.1. Notebook architecture

Official notebook:

lab1_reinforcement_learning_baseline.ipynb.

Notebook gồm 14 sections theo thứ tự học thuật.

Mỗi section có Markdown giải thích, orchestration code calls và interpretation dựa trên outputs.

| Section | Cell IDs | Owner | Markdown contents | Code calls / output |
|---|---|---|---|---|
| N00 | MD00 | Nhật | Title, team, objectives, assignment | None |
| N01 | MD01, C01 | Thường | Setup, dependencies, reproducibility | Canonical imports/config, get_runtime_report |
| N02 | MD02a, C02, MD02b | Thường | Agent–Environment và Q02a–e | collect_environment_infos; metadata table |
| N03 | MD03a, C03a–b, MD03b | Viên | Random policy, rollout logic, Q03a–d | run_random_baseline; summaries; two figures |
| N04 | MD04a, C04, MD04b | Lạc | CartPole MDP, assumptions, Q04A | describe_cartpole_mdp |
| N05 | MD05a, C05a–b, MD05b | Lạc | Bins, indexing, cardinality, Q04B | build_discretizer, report, figure |
| N06 | MD06, C06 | Minh | Sampling protocol và coverage | collect_transitions; sampling report |
| N07 | MD07a, C07a–b, MD07b | Minh | Empirical P/R, validation, Q04C | estimate, validate, held-out diagnostics |
| N08 | MD08a, C08, MD08b | Minh | VI equations, convergence | value_iteration; VI diagnostics |
| N09 | MD09a, C09, MD09b | Minh | PI evaluation/improvement | policy_iteration; PI diagnostics |
| N10 | MD10a, C10, MD10b | Minh | VI vs PI, Q04D | Planning comparison table/figure |
| N11 | MD11a, C11a–b, MD11b | Nhật | Fair evaluation, Q04E | compare_policies; table and figures |
| N12 | MD12a–e | Nhật | Five Q05 answers | Reference previous outputs |
| N13 | MD13 | Nhật | Conclusion, limitations, reproducibility, references | Reference run metadata |

Cell IDs là logical planning identifiers, không phải actual notebook cell UUIDs.

### 11.2. Markdown content format

Mỗi câu hỏi sử dụng cấu trúc:

```text
Question ID:
Question:
Theoretical basis:
Answer:
Evidence / Actual Output:
Interpretation:
Limitations:
```

Trước thực nghiệm, phần Actual Output ghi NOT_RUN.

Sau thực nghiệm, chỉ cập nhật dựa trên actual outputs và run metadata.

### 11.3. Notebook variable registry

| Variable | Producer | Consumer |
|---|---|---|
| environment_config | N01 | N02–N11 |
| baseline_config | N01 | N03 |
| discretization_config | N01 | N05 |
| dp_config | N01 | N04, N06–N10 |
| evaluation_config | N01 | N11 |
| environment_infos | N02 | N03, N04 |
| cartpole_info | N02 | N04 |
| baseline_result | N03 | N11, N13 |
| mdp_specification | N04 | N05, N13 |
| discretizer | N05 | N06, N07, N11 |
| samples | N06 | N07 |
| empirical_model | N07 | N08–N11 |
| vi_result | N08 | N10–N11 |
| pi_result | N09 | N10–N11 |
| planning_comparison | N10 | N12–N13 |
| comparison_result | N11 | N12–N13 |

### 11.4. Clean execution contract

Future authorized verification phải thực hiện Restart Kernel & Run All.

Điều kiện:

- Không phụ thuộc biến được tạo ngoài notebook.
- Không yêu cầu chạy cells sai thứ tự.
- Không cài dependencies trong cells.
- Không dựa vào arbitrary local paths.
- Không sử dụng precomputed output thiếu provenance.
- Resource budget được xác nhận trước khi thực thi.

Notebook không được thực thi trong current planning task.

---

## 12. DOCUMENTATION ARCHITECTURE & GOVERNANCE

### 12.1. Documentation roots

Cấu trúc owner cung cấp có các documentation branches:

```text
docs/
├── agent-signatures/
├── architecture/
│   └── adr/
│       └── lab/
│           ├── lab1/
│           ├── lab2/
│           ├── lab3/
│           └── lab4/
├── bugs/
│   └── lab/
│       ├── lab1/
│       ├── lab2/
│       ├── lab3/
│       └── lab4/
├── description/
│   └── lab/
│       ├── lab1/
│       ├── lab2/
│       ├── lab3/
│       └── lab4/
├── plan/
│   ├── plan_before_process/
│   │   └── lab/lab1/
│   ├── plan_detail/
│   ├── plan_overview/
│   │   └── lab/lab1/
│   └── plan_to_refactor&fix/
│       └── lab/lab1/
└── rule_for_human&AI/
    ├── architecture_rule/
    ├── rule_code/
    ├── rule_for_agent_write_test_case/
    └── working_rule_between_human&Agent/
```

Tree rút gọn để thể hiện các documentation responsibilities. Không xóa những README, placeholders, OS metadata hoặc branches không được hiển thị.

### 12.2. Documentation register

| Document | Target directory | Owner |
|---|---|---|
| Lab requirements description | description/lab/lab1/ | Nhật, đề xuất |
| Master overview | plan/plan_overview/lab/lab1/ | Nhật, đề xuất |
| Environment detailed plan | plan/plan_detail/ | Thường |
| Random Agent detailed plan | plan/plan_detail/ | Viên |
| Discretization detailed plan | plan/plan_detail/ | Lạc |
| Empirical MDP & DP detailed plan | plan/plan_detail/ | Minh |
| Evaluation detailed plan | plan/plan_detail/ | Nhật |
| Session pre-process plan | plan/plan_before_process/lab/lab1/ | Session owner |
| Architecture Decision Record | architecture/adr/lab/lab1/ | Decision proposer |
| Bug record | bugs/lab/lab1/ | Issue discoverer |
| Fix/refactor plan | plan/plan_to_refactor&fix/lab/lab1/ | Authorized task owner |

Đề xuất bổ sung lab/lab1 bên dưới plan_detail nếu governance cho phép. Không tạo directory này trong current task.

### 12.3. Future filename proposals

```text
plan_overview.md
lab1_requirement_description.md
plan_detail_m01_environment.md
plan_detail_m02_random_agent.md
plan_detail_m03_discretization.md
plan_detail_m04_empirical_mdp_and_dp.md
plan_detail_m05_evaluation.md
```

Các pattern khác:

- plan_before_process_mXX_tXX_short_scope.md
- adr_lab1_001_decision_topic.md
- bug_lab1_001_short_issue.md
- plan_refactor_fix_lab1_001_short_issue.md

Tên file thực tế phải tuân thủ current repository conventions.

### 12.4. Description template

```text
DOCUMENT_ID: [assigned ID]
VERSION: [actual version]
LAB_ID: LAB1
SOURCE_AUTHORITY: Lab1.pdf
SOURCE_COVERAGE: [pages inspected]
OBJECTIVES:
REQUIREMENT_IDS:
SCOPE:
NON_SCOPE:
TERMINOLOGY:
ASSUMPTIONS:
UNRESOLVED_QUESTIONS:
RELATED_DOCUMENTS:
STATUS:
```

### 12.5. Detailed plan template

```text
DOCUMENT_ID:
VERSION:
OWNER:
REQUIREMENT_IDS:
OVERVIEW_REFERENCE:
GOVERNANCE_REFERENCES:
CURRENT_INSPECTED_BASELINE:
PREREQUISITES:
AUTHORIZED_FUTURE_SCOPE:
TARGET_FILES:
FILE_RESPONSIBILITIES:
API_SIGNATURES:
DATA_SHAPES:
CONFIGURATION_KEYS:
THEORETICAL_BASIS:
ALGORITHM_STEPS:
COMPLEXITY:
NOTEBOOK_CELL_CALLS:
EXPECTED_DELIVERABLES:
FAILURE_CASES:
RECOVERY:
FUTURE_VERIFICATION:
ACCEPTANCE_CRITERIA:
HANDOFF:
STATUS:
```

### 12.6. Plan before process template

```text
SESSION_ID:
DATE:
TASK_ID:
OWNER:
ACTUAL_REPOSITORY_ROOT:
ACTUAL_BRANCH:
OBSERVED_WORKING_TREE:
RULES_INSPECTED:
LATEST_APPROVED_PLAN:
DEPENDENCIES_CHECKED:
EXACT_AUTHORIZED_WRITE_SET:
PROTECTED_FILES:
ORDERED_OPERATIONS:
ALLOWED_VERIFICATION:
STOP_CONDITIONS:
RECOVERY_PLAN:
APPROVAL_REFERENCE:
STATUS:
```

### 12.7. ADR template

```text
ADR_ID:
TITLE:
DATE:
CONTEXT:
DECISION_SCOPE:
ALTERNATIVES:
PROPOSED_OR_SELECTED_OPTION:
RATIONALE:
TRADE_OFFS:
CONTRACT_IMPACT:
CONFIGURATION_IMPACT:
DOWNSTREAM_MEMBERS:
APPROVAL_STATUS:
APPROVAL_EVIDENCE:
SUPERSEDES:
SUPERSEDED_BY:
REFERENCES:
```

Không đánh dấu ACCEPTED nếu chưa có approval evidence.

### 12.8. Bug record template

```text
BUG_ID:
OBSERVED_AT:
REPORTED_BY:
ENVIRONMENT:
CONFIGURATION:
SOURCE_VERSION:
OBSERVED_BEHAVIOR:
EXPECTED_BEHAVIOR:
ACTUAL_ERROR_SIGNATURE:
REPRODUCTION_STEPS:
REPRODUCTION_STATUS:
AFFECTED_MODULES:
AFFECTED_MEMBERS:
ROOT_CAUSE_STATUS:
ROOT_CAUSE_EVIDENCE:
SEVERITY:
SEVERITY_RATIONALE:
WORKAROUND:
RELATED_FIX_PLAN:
VERIFICATION_EVIDENCE:
STATUS:
```

Không tạo bug record chỉ từ potential risk.

Không đưa credentials hoặc sensitive environment values vào logs.

### 12.9. Refactor/fix template

```text
PLAN_ID:
BUG_OR_ADR_REFERENCE:
OWNER:
ROOT_CAUSE_EVIDENCE:
CURRENT_DESIGN:
TARGET_DESIGN:
AFFECTED_FILES:
REVERSE_DEPENDENCIES:
EXACT_CHANGE_SCOPE:
PROTECTED_INVARIANTS:
AUTHORIZATION:
IMPLEMENTATION_ORDER:
MIGRATION_COMPATIBILITY:
ALLOWED_VERIFICATION:
RECOVERY_LIMITS:
ACCEPTANCE_CRITERIA:
STATUS:
```

### 12.10. Handoff template

```text
HANDOFF_ID:
TASK_ID:
PRODUCER:
CONSUMER:
SOURCE_REFERENCE:
FILE_LIST:
CONTRACT_VERSION:
CONFIG_FINGERPRINT:
ARTIFACT_FINGERPRINTS:
OUTPUTS:
EVIDENCE:
KNOWN_LIMITATIONS:
BLOCKERS:
CONSUMER_ACKNOWLEDGEMENT:
NEXT_DEPENDENCY:
STATUS:
```

Handoff có thể là section trong canonical detail plan hoặc existing report document. Không tự tạo thêm documentation hierarchy.

### 12.11. Documentation lifecycle

```text
Read Governance
    -> Read Source Requirement
    -> Read Approved Overview
    -> Read Applicable ADRs
    -> Prepare Member Detail Plan
    -> Verify Handoff Dependencies
    -> Prepare Plan Before Process
    -> Obtain Required Authorization
    -> Implement Approved Scope
    -> Perform Allowed Verification
    -> Update Evidence and Handoff
```

Khi có thay đổi shared contract:

Propose change → assess reverse dependencies → seek required approval → revise canonical specification → invalidate incompatible artifacts → notify consumers → implement under separate authority.

Khi phát hiện lỗi:

Observe actual issue → preserve evidence → stop affected unsafe operations → create bug record → investigate → prepare fix plan → obtain authorization → fix → verify if authorized → update status.

Không destructive rollback khi chưa có quyền.

---

## 13. COLLABORATION, GIT & INTEGRATION

### 13.1. Branch strategy

Nếu actual Git conventions cho phép, đề xuất:

```text
lab1/m01-environment
lab1/m02-random-agent
lab1/m03-discretization
lab1/m04-dp
lab1/m05-evaluation
```

Không tạo branches trong current task.

Trước mỗi future change, kiểm tra current branch, actual status và latest approved scope.

### 13.2. File ownership

Mỗi file có một canonical owner.

Không tự thay đổi shared configurations hoặc member-owned modules.

Cross-owner modifications yêu cầu review và approval theo governance.

Không overwrite uncommitted work hoặc notebook outputs.

### 13.3. Notebook integration

Đề xuất Nhật thực hiện serial notebook integration.

Các thành viên bàn giao:

- Public source APIs.
- Markdown narrative.
- Code-call specifications.
- Output schemas.
- Figure API.
- Evidence và limitations.

Không để năm người cùng chỉnh notebook JSON trên các branches rồi tự động merge conflicts.

### 13.4. Integration gates

| Gate | Required condition | Current status |
|---|---|---|
| G00 | Actual rules + repository audit, overview approval | BLOCKED |
| G01 | Shared configuration/contracts frozen | PENDING |
| G02 | Environment factory/metadata handoff | NOT_STARTED |
| G03 | Random baseline/runner và discretization handoffs | NOT_STARTED |
| G04 | Empirical model và VI/PI handoffs | NOT_STARTED |
| G05 | Fair evaluation và notebook integration | NOT_STARTED |
| G06 | Final group review và approved verification | NOT_STARTED |

Không gate nào trong G00–G06 được coi là đã pass trong current planning task.

### 13.5. Relative schedule

Stage S00: Governance audit và contract review.

Stage S01: Environment foundation.

Stage S02: Viên và Lạc triển khai độc lập sau prerequisites.

Stage S03: Minh sampling và empirical model.

Stage S04: Minh VI, PI và planning comparison.

Stage S05: Nhật real-environment evaluation.

Stage S06: Notebook integration và final group review.

Không đặt deadline vì owner chưa cung cấp thời hạn chính thức.

---

## 14. EXPERIMENTAL PROTOCOL & REPRODUCIBILITY

### 14.1. Separation of experiment stages

| Stage | Input | Output |
|---|---|---|
| E01 Environment inspection | EnvironmentConfig | EnvironmentInfo |
| E02 Random baseline | Policy + environment | BaselineResult |
| E03 Development discretization check | Candidate spec + development samples | Frozen spec proposal |
| E04 Model sampling | Frozen spec + sampling seeds | SamplingResult |
| E05 Empirical estimation | SamplingResult | EmpiricalMDP |
| E06 Held-out model validation | Independent validation samples | Prediction diagnostics |
| E07 Planning | EmpiricalMDP | VI/PI results |
| E08 Final evaluation | Fixed policies + evaluation seeds | ComparisonResult |

Mọi actual experiment status hiện tại: NOT_RUN.

### 14.2. Seed governance

Master seed là canonical value do Thường sở hữu.

Sử dụng deterministic named seed streams hoặc fixed stream-ID mapping thông qua NumPy SeedSequence.

Các streams gồm:

- Environment demonstration.
- Random baseline.
- Development discretization.
- Model sampling.
- Model validation.
- Final evaluation.

Không dựa vào Python hash ngẫu nhiên để tạo stable stream IDs.

Final evaluation sử dụng cùng ordered reset seeds giữa policies, riêng action seeds cho từng policy.

Nếu thêm seed stream mới, không được vô tình thay đổi seeds của các streams đã freeze.

### 14.3. Metrics register

| Metric | Definition/unit | Producer |
|---|---|---|
| Episode return | Sum of step rewards | Viên |
| Episode length | Number of actions/steps | Viên |
| Mean return | Arithmetic mean of episode returns | Nhật |
| Sample SD | Return dispersion, reward units | Nhật |
| Rolling mean | Trailing window average | Nhật, shared utility |
| State coverage | Visited ordinary states / N | Minh |
| Pair coverage | Observed pairs / (N*A) | Minh |
| Row sum | Sum of probabilities for observed row | Minh |
| Model validation | Structural + held-out diagnostics | Minh |
| VI residual | Value update difference and final Bellman residual | Minh |
| PI stability | Number of policy action changes | Minh |
| PI inner sweeps | Total evaluation sweeps | Minh |
| Backup count | Number of state-action backup evaluations, including explicitly scoped final extraction/checks | Minh |
| Edge evaluations | Number of successor contribution evaluations | Minh |
| Planning time | Seconds, solver-only boundary | Minh |
| Fallback frequency | Fallback decisions / total decisions | Nhật |
| Actual memory | Measured bytes with measurement scope | Minh |

Mọi actual metric values: NOT_RUN.

### 14.4. Computational complexity

Dense Bellman optimality sweep có complexity O(N²*A) nếu xét mọi next state.

Sparse Bellman optimality sweep sử dụng observed rows và edges có complexity O(N*A+E), hoặc thấp hơn nếu implementation chỉ duyệt active rows ngoài chi phí boundary handling.

Value Iteration cần K sweeps:

O(K*(N*A+E)).

Policy Iteration cần policy evaluation sweeps và policy improvement. Total cost phụ thuộc số outer iterations, inner sweeps và active successor edges của current policy.

Không kết luận PI nhanh hơn VI chỉ vì có ít outer iterations.

### 14.5. Artifact compatibility

Baseline ưu tiên truyền typed result objects trong memory.

Nếu persistence cần thiết, phải kiểm tra canonical storage và .gitignore trước.

Proposed artifact metadata:

- Schema version.
- Run ID.
- Environment identity.
- Config snapshot.
- Spec fingerprint.
- Model fingerprint.
- Policy fingerprint.
- Source revision nếu có.
- Seed streams.
- Metrics và known limitations.

Không commit transition datasets hoặc large arrays theo mặc định.

Không tạo artifact directories trong current task.

### 14.6. Reproducibility limitations

Seeds hỗ trợ tái lập nhưng không bảo đảm bitwise identical outputs trên mọi Python, NumPy, Gymnasium version và hardware platform.

Nếu environment version hoặc discretization spec thay đổi, phải báo compatibility change và regenerate dependent artifacts khi cần.

---

## 15. FUTURE VERIFICATION PLAN

Tất cả mục dưới đây là đề xuất kiểm định tương lai. Không tạo hoặc chạy tests trong current task.

| ID | Owner | Future verification | Expected invariant |
|---|---|---|---|
| FV01 | Thường | Environment creation | Correct env IDs và metadata |
| FV02 | Thường | Invalid environment ID | Clear error |
| FV03 | Thường | Lifecycle | Environment closed on failure |
| FV04 | Viên | Random action validity | Valid integer actions |
| FV05 | Viên | Termination/truncation | Both flags respected |
| FV06 | Viên | Episode accounting | Return equals reward sum |
| FV07 | Viên | Episode counts | Required minimum per env |
| FV08 | Lạc | Discretization bounds | All ordinary indices valid |
| FV09 | Lạc | Bin-edge handling | Correct endpoint convention |
| FV10 | Lạc | Index round trip | flatten(unflatten(i))=i |
| FV11 | Lạc | Invalid observations | Reject wrong shape/nonfinite |
| FV12 | Minh | Transition boundaries | No cross-reset transitions |
| FV13 | Minh | Model normalization | Known rows sum to 1 |
| FV14 | Minh | Count conservation | Model counts match samples |
| FV15 | Minh | Terminal reward | Reward counted once |
| FV16 | Minh | Unknown action | Masked from backups |
| FV17 | Minh | Bellman update | Correct hand-calculated result |
| FV18 | Minh | Solver consistency | VI/PI agree in value within tolerance on known fixture |
| FV19 | Minh | Budget limits | Clear nonconvergence status |
| FV20 | Nhật | Artifact compatibility | Fingerprints match |
| FV21 | Nhật | Fair evaluation | Same reset seeds/protocol |
| FV22 | Nhật | Fallback accounting | Correct fallback frequency |
| FV23 | Nhật | Notebook execution | Clean kernel, ordered cells |
| FV24 | All | Scope/code style | No unauthorized changes/comments |

VI và PI có thể có policy differences khi nhiều actions cùng tối ưu. Không bắt buộc policy arrays giống tuyệt đối nếu value equivalence và greedy validity được đáp ứng.

Proposed mathematical fixture:

- One ordinary state.
- One terminal sentinel.
- Action 0: reward 2, chuyển đến terminal.
- Action 1: reward 1, self-loop.
- Gamma = 0.9.

Optimal Bellman equation:

V*(s)=max(2,1+0.9V*(s)).

Expected V*(s)=10, optimal action=1.

Fixture chỉ dùng để thiết kế future verification, chưa viết hoặc chạy test.

Actual test placement và test-writing workflow phải dựa vào GOV04.

Không đánh dấu FV01–FV24 là PASS khi chưa có execution evidence.

---

## 16. RISK, DECISION & RECOVERY REGISTERS

### 16.1. Risk register

| Risk ID | Risk | Proposed mitigation | Owner |
|---|---|---|---|
| R01 | Repository rules không truy cập được | Block canonical write và implementation gate | Nhật |
| R02 | Wrong environment version | Version inspection và metadata contract | Thường |
| R03 | Import ambiguity do nested src | Canonical packaging audit | Thường, Nhật |
| R04 | Seed duplication | Named independent seed streams | Thường |
| R05 | Reward mismatch giữa đề và runtime | Document both semantics | Thường, Lạc |
| R06 | State clipping quá nhiều | Development diagnostics, freeze spec | Lạc |
| R07 | Sparse state-action coverage | Coverage checkpoints, bounded sampling | Minh |
| R08 | Dense memory explosion | Sparse representation, memory caps | Minh |
| R09 | Wrong terminal/truncation handling | Explicit transition semantics | Minh |
| R10 | Unknown action gây invalid rollout | Mask + explicit fallback | Minh, Nhật |
| R11 | Nonconverged VI/PI | Residuals, stop reasons, bounded loops | Minh |
| R12 | Evaluation leakage | Separate seed streams, fixed policy | Nhật |
| R13 | Notebook merge conflict | Serial integration | Nhật |
| R14 | Stale policy after spec change | Fingerprint validation/invalidation | Lạc, Minh |
| R15 | DP underperforms Random | Scientific reporting, not fabricated improvement | Nhật |
| R16 | Minh's workload too high | Peer review support, staged handoffs | All |

Các risks chưa phải observed bugs.

### 16.2. Proposed architecture decisions

| Decision ID | Decision | Status |
|---|---|---|
| ADR-P01 | One source architecture, one notebook | PROPOSED |
| ADR-P02 | Uniform raw-observation Policy contract | PROPOSED |
| ADR-P03 | Sparse empirical MDP | PROPOSED |
| ADR-P04 | Separate terminal sentinel | PROPOSED |
| ADR-P05 | Unknown-action mask và zero planning boundary | PROPOSED |
| ADR-P06 | Stationary discounted planning, external truncation bootstrap | PROPOSED |
| ADR-P07 | Deterministic C-order discretization | PROPOSED |
| ADR-P08 | Matched evaluation reset seeds | PROPOSED |
| ADR-P09 | Shared Bellman computation | PROPOSED |
| ADR-P10 | Serial notebook integration | PROPOSED |

Không tạo ADR files riêng trong current task.

### 16.3. Recovery matrix

| Failure | Required recovery |
|---|---|
| Governance mismatch | Stop write; reconcile draft |
| Missing dependencies | Report exact missing version/module; obtain authorized installation plan |
| Invalid discretizer | Return to Lạc; block model estimation |
| Spec change | Invalidate encoded samples, model và policy |
| Invalid empirical probability | Block VI/PI; investigate counts |
| Sparse coverage insufficient | Inspect development diagnostics; approved sample-budget revision |
| Solver reaches cap | Return explicit nonconverged status |
| Policy fingerprint mismatch | Block rollout; regenerate compatible artifact |
| Excessive fallback | Report coverage limitation; no hidden evaluation-time retuning |
| Notebook failure | Preserve evidence; follow bug/fix lifecycle |
| Git conflict | Stop integration and review; no destructive commands |

---

## 17. REQUIREMENT TRACEABILITY MATRIX

Tất cả future acceptance statuses hiện tại là NOT_RUN.

| Requirement ID | Question / requirement | Owner | Task | Module | Notebook | Evidence required |
|---|---|---|---|---|---|---|
| Q01 | Required libraries | Thường | T01.1 | Dependency authority | N01 | Version report |
| Q02-0 | Khởi tạo cả hai env, in metadata | Thường | T01.2–3 | factory, inspection | N02 | Environment table |
| Q02-a | Observation dimensions | Thường | T01.3,5 | inspection | N02 | Shape, component names |
| Q02-b | State continuous/discrete | Thường | T01.3,5 | inspection | N02 | Observation analysis |
| Q02-c | Action continuous/discrete | Thường | T01.3,5 | inspection | N02 | Action-space metadata |
| Q02-d | Reward rule | Thường | T01.3–5 | inspection | N02 | Version-specific reward semantics |
| Q02-e | Episode end | Thường | T01.4–5 | factory, inspection | N02 | Termination/truncation rules |
| Q03-0a | Random Agent | Viên | T02.1 | random_agent | N03 | Policy callable |
| Q03-0b | At least 100 episodes | Viên | T02.2–3 | runner, random_baseline | N03 | Episode records per env |
| Q03-0c | Learning curve | Viên | T02.4 | baseline_plots | N03 | Two performance curves |
| Q03-a | Mean reward | Viên | T02.5 | random_baseline, metrics | N03 | Actual means |
| Q03-b | Increasing trend? | Viên | T02.4–5 | baseline_plots | N03 | Curve interpretation |
| Q03-c | Random convergence? | Viên | T02.5 | random_agent | N03 | Policy/average distinction |
| Q03-d | Why learned policy? | Viên | T02.5 | random_agent | N03 | Theoretical answer |
| Q04A-0 | CartPole MDP tuple | Lạc | T03.1 | specification | N04 | MDP table |
| Q04A-a | Why not finite MDP? | Lạc | T03.5 | specification | N04 | Continuous-state reasoning |
| Q04A-b | Why not direct DP? | Lạc | T03.5 | specification | N04 | Model/enumeration reasoning |
| Q04B-0 | Bins and state indices | Lạc | T03.2–3 | discretization | N05 | Frozen spec/index example |
| Q04B-a | Increase bins? | Lạc | T03.4–5 | discretization | N05 | Cardinality table |
| Q04B-b | Accuracy/cost trade-off | Lạc | T03.4–5 | discretization_plots | N05 | Complexity discussion |
| Q04C-0a | Collect transitions | Minh | T04.1–2 | sampling | N06 | Samples and coverage |
| Q04C-0b | Estimate P_hat | Minh | T04.3–6 | empirical_model | N07 | Sparse probabilities |
| Q04C-0c | Estimate R_hat | Minh | T04.3 | empirical_model | N07 | Reward estimates |
| Q04C-a | How many samples? | Minh | T04.2,7 | sampling | N06–07 | Coverage sensitivity |
| Q04C-b | Model accuracy? | Minh | T04.7 | empirical_model | N07 | Held-out diagnostics |
| Q04D-0a | Value Iteration | Minh | T04.8–9 | value_iteration | N08 | DPResult |
| Q04D-0b | Policy Iteration | Minh | T04.10–11 | policy_iteration | N09 | DPResult |
| Q04D-a | Faster convergence? | Minh | T04.12 | metrics, dp_plots | N10 | Comparable residual/time/backups |
| Q04D-b | Resource consumption? | Minh | T04.6,12 | DP modules | N10 | Complexity and measurements |
| Q04E-0 | DP vs Random | Nhật | T05.1–2 | evaluate_rollouts | N11 | Three policy evaluations |
| Q04E-a | Mean reward | Nhật | T05.3 | metrics | N11 | Actual comparison table |
| Q04E-b | Convergence speed | Nhật | T05.4 | metrics, dp_plots | N10–11 | Planning vs rollout distinction |
| Q04E-c | Stability | Nhật | T05.3–4 | comparison_plots | N11 | Dispersion and limitations |
| Q05-a | DP needs model? | Nhật | T05.5 | Theory + model evidence | N12 | Explicit answer |
| Q05-b | Why estimate probabilities? | Nhật | T05.5 | empirical_model | N12 | Explicit answer |
| Q05-c | 100k states feasible? | Nhật | T05.5 | empirical_model | N12 | Dense/sparse resource analysis |
| Q05-d | Continuous-space limitation? | Nhật | T05.5 | discretization | N12 | Explicit answer |
| Q05-e | Model-based DP pros/cons | Nhật | T05.5 | Integrated evidence | N12 | Explicit answer |

Q02-a–e phải được trả lời riêng cho CartPole và MountainCar.

Q03-a/b phải dựa trên actual results của cả hai environments; Q03-c/d giải thích bản chất và liên hệ từng environment khi phù hợp.

Dòng bullet trống trong phần Model-Based MDP của PDF không được xem là câu hỏi bổ sung.

---

## 18. SEQUENTIAL IMPLEMENTATION ROADMAP

### 18.1. Phase execution

| Phase | Task scope | Responsible | Dependency | Deliverable |
|---|---|---|---|---|
| P00 | Actual repository governance audit | Cursor Agent / coordinator | Access | Audit evidence |
| P01 | Reconcile and approve overview | Owner, all | P00 | Approved overview |
| P02 | Freeze configuration/contracts | All | P01 | Shared contract version |
| P03 | Environment foundation | Thường | P02 | H01 |
| P04 | Random Agent/runner/baseline | Viên | P03 | H02 |
| P05 | CartPole MDP/discretization | Lạc | P03 | H03 |
| P06 | Sampling and coverage | Minh | H02, H03 | SamplingResult |
| P07 | Empirical model/validation | Minh | P06 | H04 |
| P08 | Shared Bellman + VI | Minh | P07 | VI DPResult |
| P09 | Policy Iteration | Minh | P08 shared core | PI DPResult |
| P10 | Planning comparison | Minh | P08–09 | H05 |
| P11 | Policy adapter/evaluation | Nhật | H01–H05 | H06 |
| P12 | Notebook integration | Nhật | P11 | Official notebook |
| P13 | Authorized verification | All | P12 + permission | Actual verification evidence |
| P14 | Final group review | All | P13 | H07 |

Phase ordering là logical roadmap. P04 và P05 có thể thực hiện song song bởi human members sau shared prerequisites nếu actual rules cho phép.

Không phase nào được tự động thực thi từ bản overview này.

### 18.2. Detailed task unit requirement

Mỗi future member detail plan phải triển khai các Txx.x đã xác định thành task units theo template:

```text
TASK_ID:
OWNER:
REQUIREMENT_ID:
OBJECTIVE:
PREREQUISITES:
READ_BEFORE_WORK:
AUTHORIZED_FUTURE_SCOPE:
PROPOSED_FILES_AND_RESPONSIBILITIES:
CONFIGURATION_KEYS_AND_AUTHORITY:
PUBLIC_API_AND_DATA_CONTRACT:
THEORETICAL_BASIS:
ORDERED_IMPLEMENTATION_STEPS:
NOTEBOOK_MARKDOWN_AND_CALL_CELLS:
EXPECTED_OUTPUT_SCHEMA_AND_VISUALIZATIONS:
QUESTION_ANSWER_REQUIREMENTS:
PROTECTED_INVARIANTS:
FAILURE_CASES_AND_RECOVERY:
FUTURE_VERIFICATION_AND_PERMISSIONS:
ACCEPTANCE_CRITERIA:
HANDOFF_TO:
STATUS:
```

Overview sử dụng inherited workstream-level prerequisites, permissions, contract definitions và failure rules để tránh lặp toàn bộ shared requirements trong mọi task. Khi tạo detailed plan, mỗi task phải dẫn chiếu chính xác các shared definitions hoặc mở rộng fields tương ứng.

### 18.3. Per-member checklist

Thường:

- [ ] Governance và runtime audit.
- [ ] Dependency setup plan.
- [ ] Environment configuration/factory.
- [ ] Inspection của cả hai environments.
- [ ] Trả lời đủ Q02.
- [ ] H01 accepted.

Viên:

- [ ] Uniform Random Agent.
- [ ] Reusable Episode Runner.
- [ ] At least 100 episodes per environment.
- [ ] Summary statistics và two curves.
- [ ] Trả lời Q03.
- [ ] H02 accepted.

Lạc:

- [ ] CartPole MDP.
- [ ] Finite discretization ranges.
- [ ] Correct encoding/indexing.
- [ ] Frozen specification.
- [ ] Trả lời Q04A/B.
- [ ] H03 accepted.

Minh:

- [ ] Transition sampling.
- [ ] Coverage diagnostics.
- [ ] Sparse empirical MDP.
- [ ] Terminal/unknown-state semantics.
- [ ] Model validation.
- [ ] Shared Bellman functions.
- [ ] Value Iteration.
- [ ] Policy Iteration.
- [ ] Fair planning comparison.
- [ ] Trả lời Q04C/D.
- [ ] H04/H05 accepted.

Nhật:

- [ ] Shared contract coordination nếu được duyệt.
- [ ] Policy adapters.
- [ ] Fair Random/VI/PI evaluation.
- [ ] Metrics và scientific figures.
- [ ] Trả lời Q04E/Q05.
- [ ] Official notebook integration.
- [ ] Requirement Traceability review.
- [ ] H06/H07 accepted.

---

## 19. FINAL PLAN ACCEPTANCE & HANDOVER

### 19.1. Draft acceptance

| Criterion | Draft status |
|---|---|
| PDF source coverage 3/3 pages | COMPLETED |
| Official ownership 5/5 | PRESERVED |
| Requirement mapping Q01–Q05 | INCLUDED |
| Proposed target architecture | INCLUDED |
| File ownership matrix | INCLUDED |
| Shared configuration registry | INCLUDED |
| Proposed shared contracts | INCLUDED |
| Member implementation plans | INCLUDED |
| Notebook cell map | INCLUDED |
| Documentation workflow/templates | INCLUDED |
| Scientific experiment protocol | INCLUDED |
| Future verification plan | INCLUDED |
| Risk/decision/recovery register | INCLUDED |
| Actual repository rules inspected | BLOCKED |
| Actual package/import paths finalized | BLOCKED |
| Existing plan reconciliation | BLOCKED |
| Canonical file write | NOT_WRITTEN |
| Output file readback | NOT_APPLICABLE |
| Owner approval | PENDING |

### 19.2. Open decisions before implementation

OD01: Confirm actual repository architecture and package conventions.

OD02: Confirm one canonical file owner per module.

OD03: Confirm Nhật's additional coordination/integration responsibilities.

OD04: Approve proposed discretization ranges, bins and clipping semantics.

OD05: Approve sparse model and unknown-state planning boundary.

OD06: Approve discounted stationary planning versus external evaluation horizon.

OD07: Approve sample budgets, solver tolerances, memory and wall-time caps.

OD08: Approve reproducibility and fair evaluation protocol.

OD09: Confirm actual testing authorization and documentation workflow.

OD10: Resolve any conflict between no-comment policy and actual code rules.

### 19.3. Status record

PROJECT: REINFORCEMENT_LEARNING

TASK: LAB1_TEAM_IMPLEMENTATION_MASTER_PLAN

EXECUTION_MODE: PLANNING_ONLY

PDF_READ_COVERAGE: 3/3 pages, text and visual review

GOVERNANCE_FILES_INSPECTED: 0 confirmed canonical repository rule files

REPOSITORY_BASELINE: OWNER_PROVIDED / NOT_VERIFIED

OWNER_ASSIGNMENT_COVERAGE: 5/5

REQUIREMENT_TRACEABILITY: INCLUDED_IN_DRAFT

PROPOSED_ARCHITECTURE_STATUS: PROPOSED

SHARED_CONTRACT_STATUS: PROPOSED_NOT_FROZEN

MEMBER_PLAN_STATUS: 5/5 WORKSTREAM_DRAFTS

NOTEBOOK_PLAN_STATUS: N00–N13 DESIGNED

DOCUMENTATION_WORKFLOW_STATUS: PROPOSED_PENDING_GOVERNANCE

FUTURE_VERIFICATION_PLAN: FV01–FV24 PLANNED

OUTPUT_FILE_PATH: LAB&PARACTICE_REINFORCEMENT_LEARNING/docs/plan/plan_overview/lab/lab1/plan_overview.md

OUTPUT_FILE_WRITE_STATUS: NOT_WRITTEN

OUTPUT_FILE_READBACK_STATUS: NOT_APPLICABLE

OTHER_REPOSITORY_FILES_MODIFIED: NONE

SOURCE_IMPLEMENTATION: NOT_STARTED

NOTEBOOK_EXECUTED: NO

EXPERIMENTS_EXECUTED: NO

TESTS_WRITTEN_OR_RUN: NO

OWNER_DECISIONS_REQUIRED: OD01–OD10

BLOCKERS_AND_LIMITATIONS: Actual repository, governance, dependency versions, existing plan and write permission not verified.

NEXT_TASK_READINESS: Ready for repository-aware reconciliation and owner review; not ready for implementation.

FINAL_STATUS: PLAN_DRAFT_NOT_WRITTEN_WITH_DOCUMENTED_BLOCKERS

---

## REFERENCE REGISTER

S01 — Lab1.pdf, PhD Nguyễn Thị Khánh Tiên, 3 pages.

S02 — Chapter1.pdf, Tổng quan về Học tăng cường.

S03 — Chapter2.pdf, Single-Agent Reinforcement Learning.

S04 — Chapter3 (1).pdf, Các phương pháp dựa trên giá trị.

S05 — Owner-provided Master Prompt Lab 1.

E01 — Gymnasium CartPole Documentation:
https://gymnasium.farama.org/environments/classic_control/cart_pole/

E02 — Gymnasium MountainCar Documentation:
https://gymnasium.farama.org/environments/classic_control/mountain_car/

E03 — Gymnasium Environment API:
https://gymnasium.farama.org/api/env/

E04 — Gymnasium Handling Time Limits:
https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/

E05 — Gymnasium TimeLimit Wrapper:
https://gymnasium.farama.org/api/wrappers/misc_wrappers/

Official documentation references do not establish the installed runtime version.

## Cập nhật triển khai Q01–Q02

- **Ngày cập nhật**: 2026-12-09.
- **Phạm vi**: Environment foundation của Thường, gồm Q01, Q02 và các mục N01–N02 trong notebook chung.
- **Dependency**: Python 3.12, Gymnasium 1.4.0, NumPy 2.5.5 và Matplotlib 3.11.2. Các phiên bản thư viện được khóa trong [requirements.txt](../../../../../src/lab/lab_1/requirements.txt).
- **Cấu hình**: CartPole-v1 giới hạn 500 bước, MountainCar-v0 giới hạn 200 bước với `goal_velocity=0.0`. Seed gốc là 42. Mặc định chạy headless và factory hỗ trợ chuyển tiếp chế độ `human` hoặc `rgb_array`.
- **Bàn giao**: [EnvironmentConfig](../../../../../src/lab/lab_1/config/environment_config.py), [factory](../../../../../src/lab/lab_1/src/environments/factory.py), [kiểu dữ liệu dùng chung](../../../../../src/lab/lab_1/src/contracts.py), [inspection](../../../../../src/lab/lab_1/src/environments/inspection.py) và [notebook Lab 1](../../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb).
- **Kết quả xác minh**: Kernel Python 3.12.7 với đúng ba phiên bản đã chạy N01–N02. N02 in observation space, action space, reward và điều kiện dừng của cả hai môi trường. Kernel thiếu Gymnasium và lệch NumPy in báo cáo N01 rồi dừng trước N02. Factory đã chạy `reset()` và `step()` ở chế độ headless cho cả hai môi trường.
- **Giới hạn xác minh**: Hai chế độ có hình được kiểm tra ở mức chuyển tiếp tham số. Cửa sổ và frame render thực tế chưa được chạy. Output xác minh notebook chưa được ghi vào file.

## Cập nhật triển khai Q04E–Q05

- **Ngày cập nhật**: 2026-12-10.
- **Phạm vi**: Evaluation, comparison và analysis của Nhật, gồm Q04E, Q05 và các mục N11–N13 trong notebook chung.
- **Môi trường**: Python 3.14.8 (arm64, Homebrew) trong `.venv/`; `venv/` cũ (Python 3.10.11) được giữ nguyên. Python 3.12 không có trên máy này. Dependency giữ nguyên `gymnasium==1.4.0`, `numpy==2.5.5`, `matplotlib==3.11.2`; `pip check` không phát hiện xung đột.
- **File mới**: [evaluation_config.py](../../../../../src/lab/lab_1/config/evaluation_config.py), [policy_adapter.py](../../../../../src/lab/lab_1/src/evaluation/policy_adapter.py), [evaluate_rollouts.py](../../../../../src/lab/lab_1/src/evaluation/evaluate_rollouts.py), [comparison_plots.py](../../../../../src/lab/lab_1/src/visualization/comparison_plots.py).
- **File được mở rộng có kiểm soát**: [metrics.py](../../../../../src/lab/lab_1/src/evaluation/metrics.py) (thêm hàm, giữ nguyên hàm cũ), [contracts.py](../../../../../src/lab/lab_1/src/contracts.py) (thêm `EvaluationResult`, `ComparisonResult`), [discretization.py](../../../../../src/lab/lab_1/src/mdp/discretization.py) (thêm `encode_readonly` để không làm lệch clipping diagnostics của experiment khác).
- **Giao thức đánh giá**: `CartPole-v1`, 100 episodes mỗi policy, cùng ordered reset seeds, action seeds riêng theo policy, seed stream `evaluation` tách khỏi `baseline`, `sampling`, `validation`.
- **Kết quả Q04E (actual)**: mean return Random 20.79, Value Iteration 210.57, Policy Iteration 181.13; sample SD lần lượt 9.3887, 72.4412, 67.6337; fallback frequency 0 với cả hai DP policy.
- **Q04E-a**: ĐÃ_TRẢ_LỜI.
- **Q04E-b**: ĐÃ_TRẢ_LỜI. VI 1376 sweeps (0.3253 s) so với PI 8 outer iterations / 14672 inner sweeps (1.5595 s); không so sánh trực tiếp sweep với outer iteration.
- **Q04E-c**: ĐÃ_TRẢ_LỜI. Random ít biến động nhưng performance thấp; VI và PI biến động lớn hơn nhưng return cao hơn nhiều.
- **Q05-a đến Q05-e**: ĐÃ_TRẢ_LỜI trong N12.
- **Notebook execution**: chạy từ clean kernel, 15/15 code cells thực thi, 0 error cells, outputs được lưu.
- **Bug record**: [bug_lab1_001](../../../../bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md) cho lỗi Python 3.10 / NumPy 2.5.5, trạng thái RESOLVED.
- **Giới hạn đã biết**: model xấp xỉ với 93.52% trạng thái không được hỗ trợ; một evaluation run mỗi policy; chưa có kiểm định thống kê; VI và PI khác nhau tại 15 trạng thái.
- **Formal test suite**: CHƯA_CHẠY (không được cấp quyền trong nhiệm vụ này).
- **Trạng thái bàn giao**: M05 hoàn thành source, notebook và documentation.

END OF MASTER PLAN.
