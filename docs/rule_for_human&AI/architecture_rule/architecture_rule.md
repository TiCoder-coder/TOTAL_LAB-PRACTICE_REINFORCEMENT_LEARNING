# ARCHITECTURE RULE — REINFORCEMENT LEARNING

> **Mandatory architecture contract for the `REINFORCEMENT_LEARNING` workstream.**
>
> This document is the authoritative source of truth for module boundaries, dependency
> direction, data flow, artifact locations, configuration ownership and execution order.
> Every implementation, refactor, bug fix and file change must conform to it.

---

## DOCUMENT CONTROL

| Field | Value |
|---|---|
| **Document** | `architecture_rule.md` |
| **Repository** | `LAB&PARACTICE_REINFORCEMENT_LEARNING` |
| **Project** | `REINFORCEMENT_LEARNING` |
| **Status** | Active, mandatory |
| **Scope** | Lab source, configuration, notebooks, evaluation and scientific reporting |
| **Primary Language** | Vietnamese prose; English technical terminology |
| **Decision Authority** | Human / Project Owner |
| **Derived From** | Actual source tree, `working_rule.md`, `rule_code.md` Rule 004 / Rule 005 |

> [!IMPORTANT]
> Agent không được tự suy đoán nội dung tài liệu này. Phải đọc bản hiện tại trên
> project trước khi thay đổi kiến trúc hoặc code có liên quan.
> Nếu phát hiện conflict giữa tài liệu này và bất kỳ nguồn mandatory nào khác:
> **STOP**, ghi rõ conflict, không thay đổi code, yêu cầu người dùng quyết định.

---

## 1. ARCHITECTURE PRINCIPLES

### 1.1 Layered responsibility

Mọi workstream trong repository tuân thủ phân tầng theo **dependency direction hướng xuống**:

```text
Configuration / Shared Contracts  <-  Environment & MDP Core  <-  Experiments  <-  Evaluation / Visualization  <-  Notebook
```

Tầng trong không được import tầng ngoài. Tầng ngoài được phép phụ thuộc tầng trong.

| Layer | Responsibility | Allowed Dependencies |
|---|---|---|
| Configuration (`config/`) | Immutable experiment parameters | Standard library, shared contracts only |
| Shared Contracts (`src/contracts.py`) | Typed data schemas and protocols | Standard library, type-checking imports |
| Core (`environments/`, `agents/`, `mdp/`, `dynamic_programming/`) | Environment lifecycle, policies, model estimation, planning | Configuration, contracts, NumPy, Gymnasium |
| Experiments (`experiments/`) | Episode orchestration and baselines | Core, configuration, contracts |
| Evaluation / Visualization (`evaluation/`, `visualization/`) | Metrics, comparison, figures | Core results, contracts, Matplotlib |
| Notebook (`notebook/`) | Narrative, orchestration, presentation | Public APIs of all layers |

### 1.2 Explicit data flow

Kết quả được truyền qua typed dataclass trong `contracts.py`. Không truyền state ẩn qua global variables.

### 1.3 Configuration ownership

Mỗi parameter thí nghiệm có **đúng một** canonical owner trong `config/`. Code đọc cấu hình, không hardcode lại giá trị nghiệp vụ ở nơi khác.

### 1.4 Evidence integrity

Không được tạo kết quả giả, sửa artifact bằng tay để downstream pass, hoặc trình bày output cũ như kết quả mới.

---

## 2. REPOSITORY TOPOLOGY

```mermaid
graph TD
    ROOT["LAB&PARACTICE_REINFORCEMENT_LEARNING"]

    ROOT --> SRC["src/"]
    ROOT --> DOCS["docs/"]
    ROOT --> TESTS["tests/"]
    ROOT --> LIBS["libs/"]

    SRC --> LAB["lab/"]
    LAB --> L1["lab_1/ · implemented"]
    LAB --> L2["lab_2/ · placeholder"]
    LAB --> L3["lab_3/ · placeholder"]
    LAB --> L4["lab_4/ · placeholder"]

    L1 --> CFG["config/"]
    L1 --> CODE["src/"]
    L1 --> NB["notebook/"]
    L1 --> LT["__tests__/"]

    DOCS --> PLAN["plan/"]
    DOCS --> RULES["rule_for_human&AI/"]
    DOCS --> BUGS["bugs/"]
    DOCS --> ADR["architecture/adr/"]
```

### 2.1 Directory responsibilities

| Directory | Responsibility | Boundary Rule |
|---|---|---|
| `src/lab/lab_1/config/` | Immutable configuration dataclasses | Must not import algorithm modules |
| `src/lab/lab_1/src/contracts.py` | Shared schemas, protocols, type aliases | Must not import algorithms or configuration |
| `src/lab/lab_1/src/environments/` | Environment construction and inspection | Sole owner of Gymnasium environment creation |
| `src/lab/lab_1/src/agents/` | Policy implementations | Must not own environment lifecycle |
| `src/lab/lab_1/src/mdp/` | MDP specification, discretization, sampling, empirical model | Must not import evaluation or visualization |
| `src/lab/lab_1/src/dynamic_programming/` | Bellman core, Value Iteration, Policy Iteration | Must not import notebook |
| `src/lab/lab_1/src/experiments/` | Episode runner and baselines | Reuses environments, agents, metrics |
| `src/lab/lab_1/src/evaluation/` | Metrics, policy adapters, rollout comparison | Must not import notebook or visualization |
| `src/lab/lab_1/src/visualization/` | Figures from result objects | Must not perform experiments |
| `src/lab/lab_1/notebook/` | Academic narrative and orchestration | Must not define algorithms or classes |
| `docs/` | Plans, bugs, ADRs, governance | Must not be treated as runtime code |

### 2.2 Forbidden dependencies

```text
Configuration        ->  MUST NOT import implementation modules
Shared contracts     ->  MUST NOT import algorithm implementations
Evaluation metrics   ->  MUST NOT import evaluation orchestration or DP solvers
Experimental model   ->  MUST NOT import evaluation
Source               ->  MUST NOT import notebook
Notebook             ->  MUST use public source APIs, not redefine them
```

---

## 3. LAB LAYOUT

### 3.1 Lab 1 structure

```text
src/lab/lab_1/
├── config/
│   ├── environment_config.py
│   ├── baseline_config.py
│   ├── discretization_config.py
│   ├── dynamic_programming_config.py
│   └── evaluation_config.py
├── src/
│   ├── contracts.py
│   ├── environments/
│   ├── agents/
│   ├── experiments/
│   ├── mdp/
│   ├── dynamic_programming/
│   ├── evaluation/
│   └── visualization/
├── notebook/
│   └── lab1_reinforcement_learning_baseline.ipynb
└── __tests__/
```

### 3.2 Lab ownership discipline

| Layer | Rule |
|---|---|
| Lab source | One canonical owner per module |
| Lab notebook | Serial integration by the notebook owner |
| Lab configuration | Single canonical owner per parameter |
| Lab tests | Written only when authorized |

---

## 4. EXPERIMENT ARCHITECTURE

### 4.1 Layer map

```mermaid
graph TD
    subgraph CFG["Configuration"]
        C1["EnvironmentConfig"]
        C2["BaselineConfig"]
        C3["DiscretizationConfig"]
        C4["DPConfig"]
        C5["EvaluationConfig"]
    end

    subgraph SHARED["Shared"]
        S1["contracts.py"]
    end

    subgraph CORE["Core"]
        E1["environments/factory.py"]
        E2["environments/inspection.py"]
        A1["agents/random_agent.py"]
        M1["mdp/specification.py"]
        M2["mdp/discretization.py"]
        M3["mdp/sampling.py"]
        M4["mdp/empirical_model.py"]
        D1["dynamic_programming/bellman.py"]
        D2["dynamic_programming/value_iteration.py"]
        D3["dynamic_programming/policy_iteration.py"]
    end

    subgraph EXP["Experiments"]
        X1["experiments/episode_runner.py"]
        X2["experiments/random_baseline.py"]
    end

    subgraph EVAL["Evaluation and Visualization"]
        V1["evaluation/metrics.py"]
        V2["evaluation/policy_adapter.py"]
        V3["evaluation/evaluate_rollouts.py"]
        V4["visualization/*"]
    end

    CFG --> SHARED
    SHARED --> CORE
    CORE --> EXP
    EXP --> EVAL
```

### 4.2 Data contracts

Mọi cấu trúc kết quả dùng chung được khai báo trong `src/contracts.py`: `EpisodeResult`, `EpisodeSummary`, `RunMetadata`, `BaselineResult`, `SamplingResult`, `EmpiricalMDP`, `DPResult`, `PlanningComparison`, `EvaluationResult`, `ComparisonResult`, `EnvironmentInfo`.

Thêm field mới là thay đổi contract: phải kiểm tra reverse dependencies trước khi thực hiện.

### 4.3 Use case contracts

```text
make_environment(env_id, config) -> Env
inspect_environment(env_id, config) -> EnvironmentInfo
make_random_policy(action_count) -> Policy
run_episode(env, policy, seeds, episode_index) -> EpisodeResult
run_episodes(env_id, policy, environment_config, seeds) -> tuple[EpisodeResult, ...]
collect_transitions(environment_config, discretizer, config) -> SamplingResult
estimate_empirical_mdp(samples, discretizer) -> EmpiricalMDP
value_iteration(model, config) -> DPResult
policy_iteration(model, config) -> DPResult
compare_policies(model, vi_result, pi_result, discretizer, environment_config, dp_config, evaluation_config) -> ComparisonResult
```

### 4.4 Artifact locations

Notebook outputs được lưu trực tiếp trong `.ipynb`. Documentation artifact nằm dưới `docs/plan/`, `docs/bugs/` và `docs/architecture/adr/`.

---

## 5. CONFIGURATION OWNERSHIP

| File | Owns | Consumers |
|---|---|---|
| `config/environment_config.py` | Environment IDs, render mode, master seed, horizons, environment kwargs | All layers |
| `config/baseline_config.py` | Baseline episode budget, rolling window, seed stream | Random baseline, notebook |
| `config/discretization_config.py` | Bins, ranges, index order, overflow strategy | Sampling, model, planning, evaluation |
| `config/dynamic_programming_config.py` | Gamma, tolerances, solver budgets, sampling budgets, seed streams | Sampling, VI, PI, evaluation |
| `config/evaluation_config.py` | Evaluation episodes, policy identities, seed streams, fallback strategy | Evaluation, notebook |

Không định nghĩa trùng một parameter tại hai nơi. `gamma` thuộc `DPConfig`; discretization thuộc `DiscretizationConfig`.

---

## 6. EXECUTION ENTRY POINTS

| Entry point | Purpose | Mutates source |
|---|---|---|
| Notebook `lab1_reinforcement_learning_baseline.ipynb` | End-to-end experiment narrative | No |
| Python session importing `src.lab.lab_1` modules | Reusable API use | No |

Repository không có root installer hay CLI chung. Dependency manifest duy nhất là `src/lab/lab_1/requirements.txt`.

---

## 7. NON-NEGOTIABLE INVARIANTS

```text
I-01  Không được ghi đè output của Lab khác.
I-02  Không được sinh dữ liệu giả cho kết quả thiếu.
I-03  Không được hardcode path, threshold hoặc parameter trong code.
I-04  Configuration không được import implementation.
I-05  Shared contracts không được import algorithm.
I-06  Source không được import notebook.
I-07  Notebook không được định nghĩa algorithm, class hay custom loop.
I-08  Mọi kết quả khoa học phải traceable tới output thực tế.
I-09  Không được sửa artifact bằng tay để downstream pass.
I-10  Seed và fingerprint phải được giữ khi lặp lại thí nghiệm.
I-11  Không được tuyên bố hội tụ khi residual chưa đạt tiêu chuẩn.
I-12  Không được coi policy tối ưu cho discrete MDP là tối ưu cho environment gốc.
I-13  Không được tạo hoặc chạy test tự động nếu Human chưa cho phép.
I-14  Không được thêm comment hoặc icon vào source code.
I-15  Không được commit, push, stash hoặc reset Git khi chưa có Human cho phép.
```

---

## 8. CHANGE PROTOCOL

Mọi thay đổi kiến trúc phải đi theo thứ tự:

```text
1. Đọc tài liệu này và toàn bộ file liên quan
2. Phân tích bằng chứng, xác định root cause
3. Viết issue report
4. Viết fix plan, nêu impact và risk
5. Chờ Human approve
6. Thực thi tuần tự, verify sau từng bước
7. Regression check: current phase, upstream, downstream
8. Viết execution report
```

Mọi thay đổi kiến trúc phải cập nhật tài liệu này ở cùng commit.

---

## 9. RELATED DOCUMENTS

```text
docs/rule_for_human&AI/working_rule_between_human&Agent/working_rule.md
docs/rule_for_human&AI/rule_code/rule_code.md
docs/rule_for_human&AI/architecture_rule/flow_to_code_architecture.md
docs/architecture/adr/README.md
docs/plan/plan_overview/lab/lab1/plan_overview.md
```

---

**Signature:** `Cursor Agent — REINFORCEMENT_LEARNING architecture baseline`
