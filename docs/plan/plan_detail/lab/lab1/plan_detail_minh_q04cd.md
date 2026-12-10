# LAB 1 — DETAIL PLAN FOR MINH Q04C/D

## THÔNG TIN TÀI LIỆU

| Trường | Giá trị |
|---|---|
| Document | `plan_detail_minh_q04cd.md` |
| Document ID | `RL-LAB1-Q04CD-MINH-DETAIL` |
| Người phụ trách | Minh (M04) |
| Ngày tạo | `2026-12-10T11:55:00+07:00` |
| Cập nhật lần cuối | `2026-12-10T11:55:00+07:00` |
| Mốc nhánh | `lab1.v3` tại `25f5573` |
| Trạng thái | `[STATUS: DRAFT — WAITING OWNER APPROVAL]` |

## 1. MỤC TIÊU KỸ THUẬT

Thực hiện phần **Model-Based MDP từ Samples** và **Dynamic Programming** của Lab 1:

1. **T04.1–T04.2 (`mdp/sampling.py`)**: thu raw transitions bằng Random Agent qua Episode Runner có sẵn, encode bằng `StateDiscretizer` của H03, kiểm soát sample budget và ghi coverage diagnostics.
2. **T04.3–T04.7 (`mdp/empirical_model.py`)**: ước lượng $\hat{P}(s'\mid s,a)$ và $\hat{R}(s,a)$ dạng sparse theo row, xử lý unknown state/action, terminal/truncation semantics, và validate model (structural + held-out predictive).
3. **T04.8 (`dynamic_programming/bellman.py`)**: Bellman core dùng chung cho VI và PI.
4. **T04.9 (`dynamic_programming/value_iteration.py`)**: Value Iteration có residual history và stop reason.
5. **T04.10–T04.11 (`dynamic_programming/policy_iteration.py`)**: Policy Evaluation + Policy Improvement có bounded inner/outer loops.
6. **T04.12 (`dynamic_programming` + `visualization/dp_plots.py`)**: so sánh VI và PI trên cùng model fingerprint, cùng gamma, cùng semantics.
7. **Notebook N06–N10**: trình bày methodology, validation, VI, PI và comparison; trả lời Q04C/D.

## 2. KIẾN THỨC LÝ THUYẾT BẮT BUỘC GIỮ

Bellman optimality backup trên sparse model:

$$
Q_V(s,a) = \hat{R}(s,a) + \gamma \sum_{s'} \hat{P}(s'\mid s,a) V(s')
\qquad V_{k+1}(s) = \max_{a \in \mathcal{A}_s} Q_{V_k}(s,a)
$$

Policy evaluation:

$$
V_{k+1}(s) = \hat{R}(s,\pi(s)) + \gamma \sum_{s'} \hat{P}(s'\mid \pi(s)) V_k(s')
$$

Policy improvement:

$$
\pi_{k+1}(s) = \arg\max_{a \in \mathcal{A}_s} Q_{V_{\pi_k}}(s,a)
$$

Với $\mathcal{A}_s$ là tập action đã quan sát tại $s$ (`known_action_mask`). Terminal sentinel $N$ có $V(N)=0$ và không có action row.

## 3. CONTRACT DỮ LIỆU SẼ THÊM

| Type | Vị trí | Field chính |
|---|---|---|
| `TransitionRecord` | `src/contracts.py` | state_index, action_index, reward, next_state_index, terminated, truncated, episode_index, step_index, sample_id |
| `SamplingResult` | `src/contracts.py` | transitions, coverage, spec_fingerprint, sampling_metadata, budget_status |
| `CoverageDiagnostics` | `src/contracts.py` | total_transitions, unique_states, unique_state_actions, successor_edges, visits_per_pair, termination và truncation counts, clipping frequency |
| `EmpiricalMDP` | `src/contracts.py` | num_states, num_actions, terminal_index, row_offsets, successor_indices, probabilities, transition_counts, visit_counts, expected_rewards, known_action_mask, spec_fingerprint, environment_fingerprint, model_fingerprint, sampling_metadata |
| `ModelValidationReport` | `src/contracts.py` | is_valid, row_sum_errors, count_conservation, coverage, issues |
| `DPResult` | `src/contracts.py` | algorithm_id, values, policy, converged, stop_reason, residual_history, final_optimality_residual, sweep/iteration counts, backup_count, edge_evaluation_count, planning_time_seconds, fingerprints, gamma, run_metadata |
| `PlanningComparison` | `src/contracts.py` | per-solver convergence, residual, iteration, computation và timing |

Quy ước bắt buộc:

- Row index của state-action là $s \cdot A + a$.
- Unknown row có zero edges, `visit_counts = 0`, `known_action_mask = False`, `expected_rewards = NaN`.
- Policy array dùng `-1` cho unsupported state; `-1` không bao giờ được truyền vào `env.step`.
- Metrics không áp dụng là `None`, không gán `0`.

## 4. CONFIG MỚI

`src/lab/lab_1/config/dynamic_programming_config.py` — `DPConfig`:

| Key | Giá trị proposed | Trạng thái |
|---|---|---|
| gamma | 0.99 | PENDING_DECISION |
| vi_tolerance | 1e-6 | PENDING_DECISION |
| pi_evaluation_tolerance | 1e-8 | PENDING_DECISION |
| optimality_residual_tolerance | 1e-6 | PENDING_DECISION |
| vi_max_sweeps | 5000 | PENDING_DECISION |
| pi_max_outer_iterations | 100 | PENDING_DECISION |
| pi_max_inner_sweeps | 5000 | PENDING_DECISION |
| sampling_checkpoints | (10_000, 50_000, 100_000) | PENDING_DECISION |
| sampling_hard_cap | 200_000 | PENDING_DECISION |
| validation_budget | 10_000 | PENDING_DECISION |
| planing_wall_time_cap_seconds | 120 | PENDING_DECISION |
| tie_break | lowest valid action index | PROPOSED |
| unknown_action_strategy | mask | PROPOSED |
| unknown_state_strategy | fixed zero planning boundary | PROPOSED |
| terminal_strategy | separate absorbing sentinel | PROPOSED |

Owner chưa chốt giá trị cuối cùng. Plan này không được thực thi ở các bước phụ thuộc config cho đến khi bảng trên được phê duyệt.

## 5. DANH SÁCH FILE ĐỀ XUẤT

Tạo mới:

```text
src/lab/lab_1/config/dynamic_programming_config.py
src/lab/lab_1/src/mdp/sampling.py
src/lab/lab_1/src/mdp/empirical_model.py
src/lab/lab_1/src/dynamic_programming/bellman.py
src/lab/lab_1/src/dynamic_programming/value_iteration.py
src/lab/lab_1/src/dynamic_programming/policy_iteration.py
src/lab/lab_1/src/visualization/dp_plots.py
```

Chỉnh sửa có kiểm soát:

```text
src/lab/lab_1/src/contracts.py
src/lab/lab_1/src/evaluation/metrics.py
src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb
```

Không được thay đổi:

```text
src/lab/lab_1/config/environment_config.py
src/lab/lab_1/config/discretization_config.py
src/lab/lab_1/src/environments/factory.py
src/lab/lab_1/src/environments/inspection.py
src/lab/lab_1/src/agents/random_agent.py
src/lab/lab_1/src/experiments/episode_runner.py
src/lab/lab_1/src/experiments/random_baseline.py
src/lab/lab_1/src/mdp/specification.py
src/lab/lab_1/src/mdp/discretization.py
```

`evaluation/metrics.py` thuộc canonical owner Nhật. `compare_planning_results` chỉ được thêm sau khi Nhật review và owner phê duyệt. Cho đến lúc đó phần planning comparison được giữ trong `dp_plots.py` hoặc `value_iteration`/`policy_iteration` reports.

## 6. PUBLIC API ĐỀ XUẤT

```python
collect_transitions(environment_config, discretizer, config) -> SamplingResult
estimate_empirical_mdp(samples, discretizer) -> EmpiricalMDP
validate_empirical_mdp(model) -> ModelValidationReport
assess_model_predictions(model, heldout_samples) -> ModelPredictionReport
action_value(model, values, state, action, gamma) -> float
optimality_backup(model, values, gamma) -> ndarray
policy_backup(model, values, policy, gamma) -> ndarray
greedy_policy_from_values(model, values, gamma) -> ndarray
value_iteration(model, config) -> DPResult
policy_iteration(model, config) -> DPResult
plot_planning_convergence(comparison) -> Figure
```

## 7. THUẬT TOÁN THEO THỨ TỰ

### T04.1 Sampling

1. Tạo `SeedSchedule` từ seed stream `sampling` bằng `SeedSequence`.
2. Tạo environment qua canonical factory.
3. Chạy `run_episodes` với Random Agent và transition sink.
4. Mỗi raw transition: encode observation và next observation bằng cùng `StateDiscretizer`.
5. Nếu `terminated = True` thì `next_state_index = N`.
6. Nếu `truncated = True` và `terminated = False` thì giữ ordinary `next_state_index`.
7. Không tạo transition nối cuối episode với observation sau reset.
8. Dừng khi đạt sample cap giữa episode, ghi `collection_cutoff`.
9. Close environment trong `finally`.

### T04.3 Empirical estimation

1. Đếm visit $N(s,a)$ và successor counts $N(s,a,s')$ bằng `np.bincount` trên row index.
2. Xây `row_offsets` bằng `cumsum` của số distinct successor per row.
3. Chuẩn hóa probabilities theo từng row.
4. Tính $\hat{R}(s,a)$ bằng tổng reward chia $N(s,a)$.
5. Đánh dấu `known_action_mask = N(s,a) > 0`.
6. Tính `model_fingerprint` bằng SHA-256 trên arrays canonical.

### T04.9 Value Iteration

```text
V_0 = 0 cho mọi ordinary state; V(N) = 0
for sweep in range(vi_max_sweeps):
    V_new = optimality_backup(model, V_prev, gamma)
    giữ V_new = 0 tại unsupported states và terminal
    delta = max |V_new - V_prev|
    ghi residual_history
    nếu delta <= vi_tolerance: dừng với stop_reason = TOLERANCE_REACHED
    V_prev = V_new
    nếu vượt wall-time cap: dừng với stop_reason = WALL_TIME_CAP
policy = greedy_policy_from_values(model, V, gamma)
residual = ||T*V - V||_infinity
converged = residual <= optimality_residual_tolerance
```

### T04.10–T04.11 Policy Iteration

```text
policy_0(s) = lowest supported action; -1 nếu unsupported
for outer in range(pi_max_outer_iterations):
    V = iterative policy evaluation(policy, pi_evaluation_tolerance, pi_max_inner_sweeps)
    nếu evaluation chưa hội tụ: stop_reason = EVALUATION_BUDGET_EXHAUSTED; converged = False
    new_policy = greedy improvement
    changed = count(new_policy != policy)
    nếu changed == 0 và residual <= tolerance: converged = True; dừng
    policy = new_policy
```

## 8. COVERAGE DIAGNOSTICS

Báo cáo tại từng checkpoint: total transitions, unique ordinary states, unique state-action pairs, successor edges, visits per known pair (min/median/max), natural termination count, truncation count, clipping frequency per dimension, phần trăm state không có supported action.

Coverage tính trên toàn grid 10.000 states và bổ sung coverage của reachable subset. Không đồng nhất toàn bộ bins với reachable states.

## 9. VALIDATION

Structural:

- State/action index hợp lệ.
- Shape nhất quán.
- `row_offsets` đơn điệu.
- Counts conservation.
- Probability hữu hạn không âm cho observed rows.
- Row sum gần 1.
- Unknown rows không bị hiểu thành zero-sum distribution.
- Expected reward hữu hạn tại observed pairs.
- Terminal index và spec fingerprint nhất quán.

Predictive (held-out, seed stream riêng `validation`): held-out pair coverage, successor support hit rate, assigned probability của held-out next states, reward prediction error, danh sách pairs hoặc successors chưa được model hỗ trợ.

## 10. COMPLEXITY

Sparse Bellman sweep là $O(N \cdot A + E)$ cho observed rows. VI với $K$ sweeps là $O(K \cdot (N \cdot A + E))$. PI phụ thuộc số outer iterations, inner sweeps và active edges của policy hiện tại.

Không tạo dense tensor $(N, A, N)$. Với $N = 10{,}000$ và $A = 2$, dense float64 cần khoảng 1,6 GB.

## 11. KẾ HOẠCH KIỂM THỬ

Trạng thái: `PENDING_PERMISSION`. Chưa được tạo hoặc chạy test mới nếu Human chưa cho phép.

Đề xuất test fixture toán học:

- Một ordinary state, một terminal sentinel.
- Action 0: reward 2, chuyển đến terminal.
- Action 1: reward 1, self-loop.
- Gamma = 0.9.

$V^*(s) = \max(2, 1 + 0.9 V^*(s)) = 10$ với optimal action = 1.

Đề xuất thêm: row sum = 1, VI và PI cho cùng values trong tolerance, unknown action bị mask, terminal reward chỉ cộng một lần, budget exhaustion trả `converged = False`.

## 12. RỦI RO

| ID | Rủi ro | Giảm thiểu |
|---|---|---|
| R1 | Sample coverage quá thưa | Coverage checkpoints và báo cáo rõ |
| R2 | Terminal/truncation sai semantics | Test fixture và validation riêng |
| R3 | VI/PI không hội tụ | Stop reason tường minh, residual history |
| R4 | Memory | Sparse representation, không dense tensor |
| R5 | Clipping cao | Báo clipping frequency, không tự đổi ranges |
| R6 | Fallback nhiều ở evaluation | Báo fallback frequency, không retune tại evaluation |
| R7 | VI và PI không comparable | Cùng model fingerprint, gamma và semantics |

## 13. ACCEPTANCE CRITERIA

- Sample budget và coverage được báo rõ.
- Không có probability giả cho unknown rows.
- Unknown/terminal semantics nhất quán giữa VI và PI.
- VI và PI dùng cùng model.
- Không có unbounded loop.
- Policy chỉ chứa valid supported action hoặc sentinel đã khai báo.
- Convergence flag phản ánh kết quả thực.
- Không tuyên bố optimal policy của CartPole gốc.

## 14. HANDOFF

H04 (SamplingResult, validated EmpiricalMDP, coverage diagnostics) và H05 (VI/PI DPResult, convergence history, resource report) cho Nhật.

## 15. CÂU HỎI MỞ

1. Giá trị cuối cùng của `DPConfig` (gamma, tolerances, budgets, caps).
2. Có cho phép tạo và chạy test mới không, và test đặt ở đâu theo GOV04.
3. Có phê duyệt việc bổ sung `compare_planning_results` vào `evaluation/metrics.py` (file của Nhật) không.
4. Có phê duyệt việc thêm cell N06–N10 vào notebook chung trong cùng task này không.
