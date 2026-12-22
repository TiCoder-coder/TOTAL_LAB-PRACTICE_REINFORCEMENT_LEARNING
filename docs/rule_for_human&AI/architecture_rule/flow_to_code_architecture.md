# FLOW TO CODE ARCHITECTURE — REINFORCEMENT LEARNING

> **Traceability map từ luồng nghiệp vụ (business flow) đến điểm code cụ thể (file, class, function).**
>
> Tài liệu này là companion của `architecture_rule.md`. Mục tiêu là để Human và Agent
> truy vết nhanh: một quy tắc nghiệp vụ nằm ở đâu trong code, và một dòng code
> phục vụ quy tắc nghiệp vụ nào.

---

## DOCUMENT CONTROL

| Field | Value |
|---|---|
| **Document** | `flow_to_code_architecture.md` |
| **Companion** | `architecture_rule.md` |
| **Repository** | `LAB&PARACTICE_REINFORCEMENT_LEARNING` |
| **Project** | `REINFORCEMENT_LEARNING` |
| **Status** | Active |
| **Primary Language** | Vietnamese prose; English technical terminology |

---

## 1. MASTER FLOW MAP

```mermaid
flowchart TD
    A["User chạy notebook:<br/>lab1_reinforcement_learning_baseline.ipynb"] --> B["N00–N01 · Runtime và environment inspection"]
    B --> C["N02–N03 · Random baseline"]
    C --> D["N04–N05 · CartPole MDP + discretization"]
    D --> E["N06–N07 · Sampling + empirical MDP"]
    E --> F1["N08 · Value Iteration"]
    E --> F2["N09 · Policy Iteration"]
    F1 --> G["N10 · Planning comparison"]
    F2 --> G
    C --> H["N11 · Rollout policy comparison"]
    F1 --> H
    F2 --> H
    H --> I["N12–N13 · Metrics, figures, summary"]
```

Root path cho mọi import: `src.lab.lab_1.{config,src}` khi working directory là repository root.

---

## 2. FLOW 1 — CONFIGURATION LOADING

**Business rule:** Cấu hình là nguồn tham chiếu duy nhất; immutable dataclass được nạp trước mọi component.

| Step | Code location | Behaviour |
|---|---|---|
| 1.1 | `config/environment_config.py` -> `EnvironmentConfig` | Environment IDs, render mode, master seed, horizons |
| 1.2 | `config/baseline_config.py` -> `BaselineConfig` | Episode budget, rolling window, seed stream cho baseline |
| 1.3 | `config/discretization_config.py` -> `DiscretizationConfig` | Bins, ranges, index order, overflow strategy |
| 1.4 | `config/dynamic_programming_config.py` -> `DPConfig` | Gamma, tolerance, solver/sampling budget, seed streams |
| 1.5 | `config/evaluation_config.py` -> `EvaluationConfig` | Evaluation episodes, policy IDs, seed streams |
| 1.6 | `src/contracts.py` -> `BaselineConfig` | Baseline configuration contract dùng chung với experiments |

**Ownership:** không parameter nào được khai báo trùng ở hai config. `gamma` thuộc `DPConfig`; discretization thuộc `DiscretizationConfig`.

---

## 3. FLOW 2 — ENVIRONMENT AND RUNTIME

**Business rule:** Chỉ `environments/` được tạo Gymnasium environment.

| Step | Code location | Behaviour |
|---|---|---|
| 2.1 | `src/environments/factory.py` -> `make_environment(env_id, config)` | Tạo `gym.Env` theo config |
| 2.2 | `src/environments/inspection.py` -> `get_runtime_report()` | Ghi nhận phiên bản package/runtime |
| 2.3 | `src/environments/inspection.py` -> `inspect_environment(env_id, config)` | Trả `EnvironmentInfo` |
| 2.4 | `src/environments/inspection.py` -> `collect_environment_infos(config)` | Gom info cho các environment đã cấu hình |
| 2.5 | `src/environments/inspection.py` -> `_read_environment_info(env_id, env)` | Đọc observation/action space |
| 2.6 | `src/contracts.py` -> `EnvironmentInfo` | Contract của kết quả inspection |
| 2.7 | `src/contracts.py` -> `RuntimeReport` | Contract của runtime report |

---

## 4. FLOW 3 — RANDOM BASELINE

**Business rule:** Baseline là policy Random đều, chạy theo seed schedule cố định.

| Step | Code location | Behaviour |
|---|---|---|
| 3.1 | `src/agents/random_agent.py` -> `make_random_policy(action_count, policy_id)` | Factory cho `RandomPolicy` |
| 3.2 | `src/agents/random_agent.py` -> `RandomPolicy` | Chọn action đều, bỏ qua observation |
| 3.3 | `src/experiments/episode_runner.py` -> `run_episode(env, policy, seeds, episode_index)` | Chạy một episode, trả `EpisodeResult` |
| 3.4 | `src/experiments/episode_runner.py` -> `run_episodes(env_id, policy, config, seeds)` | Chạy nhiều episode |
| 3.5 | `src/experiments/episode_runner.py` -> `_validate_seeds`, `_policy_id`, `_fallback_count`, `_observation_snapshot` | Helper nội bộ của runner |
| 3.6 | `src/experiments/random_baseline.py` -> `run_random_baseline(config, environment_config)` | Điều phối baseline |
| 3.7 | `src/experiments/random_baseline.py` -> `_make_seed_schedule`, `_configuration_payload`, `_fingerprint`, `_stable_identifier` | Seed schedule và fingerprint |
| 3.8 | `src/evaluation/metrics.py` -> `summarize_episodes(episodes)` | Trả `EpisodeSummary` |
| 3.9 | `src/visualization/baseline_plots.py` -> `plot_random_baseline(result, env_id)` | Hình baseline |

**Contract:** `EpisodeSeeds`, `SeedSchedule`, `EpisodeResult`, `EpisodeSummary`, `RunMetadata`, `BaselineResult` trong `src/contracts.py`.

---

## 5. FLOW 4 — MDP SPECIFICATION AND DISCRETIZATION

**Business rule:** CartPole có observation liên tục; DP dạng bảng cần state hữu hạn.

| Step | Code location | Behaviour |
|---|---|---|
| 4.1 | `src/mdp/specification.py` -> `describe_cartpole_mdp(info, gamma)` | Trả `MDPSpecification` |
| 4.2 | `src/mdp/specification.py` -> `MDPSpecification`, `StateComponentSpec` | Mô tả state/action/reward/discount |
| 4.3 | `src/mdp/discretization.py` -> `build_discretizer(config)` | Factory cho `StateDiscretizer` |
| 4.4 | `src/mdp/discretization.py` -> `StateDiscretizer` | Ánh xạ observation liên tục sang index hữu hạn |
| 4.5 | `src/mdp/discretization.py` -> `DiscretizationSpec`, `ClippingDiagnostics`, `DiscretizationReport` | Spec, chẩn đoán clipping, báo cáo |
| 4.6 | `src/mdp/discretization.py` -> `describe_discretization(discretizer)` | Trả `DiscretizationReport` |
| 4.7 | `src/visualization/discretization_plots.py` -> `plot_discretization`, `plot_pole_angle_bins` | Hình discretization |

**Discretization contract:** mỗi chiều có bins riêng; terminal state dùng sentinel riêng; index theo thứ tự component cố định.

---

## 6. FLOW 5 — SAMPLING AND EMPIRICAL MODEL

**Business rule:** Model được ước lượng từ transition mẫu, không khôi phục luật của simulator.

| Step | Code location | Behaviour |
|---|---|---|
| 5.1 | `src/mdp/sampling.py` -> `collect_transitions(config, discretizer)` | Lấy mẫu bằng Random policy, trả `SamplingResult` |
| 5.2 | `src/mdp/sampling.py` -> `_build_seed_schedule`, `_episode_budget`, `_encode_transitions`, `_coverage`, `_SampleCapReached`, `_stable_identifier` | Helper nội bộ |
| 5.3 | `src/mdp/empirical_model.py` -> `estimate_empirical_mdp(samples, discretizer)` | Xây sparse model, trả `EmpiricalMDP` |
| 5.4 | `src/mdp/empirical_model.py` -> `validate_empirical_mdp(model)` | Trả `ModelValidationReport` |
| 5.5 | `src/mdp/empirical_model.py` -> `assess_model_predictions(...)` | Trả `ModelPredictionReport` |
| 5.6 | `src/mdp/empirical_model.py` -> `_fingerprint`, `_resolve_action_count` | Fingerprint và action count |
| 5.7 | `src/contracts.py` -> `RawTransition`, `TransitionRecord`, `CoverageDiagnostics`, `SamplingResult`, `EmpiricalMDP`, `ModelValidationReport`, `ModelPredictionReport` | Contracts |
| 5.8 | `src/visualization/environment_step_plots.py` -> `plot_sampling_coverage_and_heatmap`, `plot_model_prediction_accuracy`, `plot_fallback_locations` | Hình coverage/model |

---

## 7. FLOW 6 — DYNAMIC PROGRAMMING

**Business rule:** Solver chỉ hành động trên các action rows đã quan sát; state không hỗ trợ dùng zero boundary cố định.

| Step | Code location | Behaviour |
|---|---|---|
| 6.1 | `src/dynamic_programming/bellman.py` -> `action_value`, `action_values` | Backup một action và toàn bộ action |
| 6.2 | `src/dynamic_programming/bellman.py` -> `optimality_backup` | Bellman optimality backup |
| 6.3 | `src/dynamic_programming/bellman.py` -> `policy_backup` | Policy evaluation backup |
| 6.4 | `src/dynamic_programming/bellman.py` -> `greedy_policy_from_values` | Policy improvement |
| 6.5 | `src/dynamic_programming/bellman.py` -> `optimality_residual` | Residual hội tụ |
| 6.6 | `src/dynamic_programming/bellman.py` -> `_edge_rows`, `_successor_expectations` | Helper nội bộ |
| 6.7 | `src/dynamic_programming/value_iteration.py` -> `value_iteration(model, config)` | Trả `DPResult` |
| 6.8 | `src/dynamic_programming/policy_iteration.py` -> `policy_iteration(model, config)` | Trả `DPResult` |
| 6.9 | `src/dynamic_programming/policy_iteration.py` -> `_initial_policy`, `_evaluate_policy`, `_preserve_tied_actions`, `_policy_edge_count` | Helper nội bộ |
| 6.10 | `src/contracts.py` -> `DPResult`, `PlanningComparison` | Contracts |
| 6.11 | `src/evaluation/metrics.py` -> `compare_planning_results(vi, pi)` | So sánh value/policy agreement |
| 6.12 | `src/visualization/dp_plots.py` -> `plot_planning_convergence(comparison)` | Đường hội tụ |

**Convergence contract:** `DPResult` ghi `sweeps`, `residual`, `converged`, `elapsed_seconds`, `policy`, `values`.

---

## 8. FLOW 7 — POLICY ADAPTER AND ROLLOUT EVALUATION

**Business rule:** Policy DP được đánh giá bằng rollout trên cùng environment với reset seeds chung theo thứ tự.

| Step | Code location | Behaviour |
|---|---|---|
| 7.1 | `src/evaluation/policy_adapter.py` -> `make_dp_policy(result, ...)` | Chuyển `DPResult` thành policy callable |
| 7.2 | `src/evaluation/policy_adapter.py` -> `DiscretePolicyAdapter` | Adapter policy rời rạc |
| 7.3 | `src/evaluation/policy_adapter.py` -> `policy_fingerprint(result)` | Fingerprint của policy |
| 7.4 | `src/evaluation/evaluate_rollouts.py` -> `compare_policies(...)` | Trả `ComparisonResult` |
| 7.5 | `src/evaluation/evaluate_rollouts.py` -> `_evaluation_seed_schedule`, `_seed_fingerprint`, `_protocol_fingerprint`, `_validate_dp_result`, `_make_metadata`, `_stable_identifier` | Helper nội bộ |
| 7.6 | `src/evaluation/metrics.py` -> `summarize_evaluation(evaluations)`, `build_comparison_table(...)`, `comparison_summary(...)`, `assemble_comparison(...)` | Metrics và bảng so sánh |
| 7.7 | `src/evaluation/metrics.py` -> `rolling_mean`, `format_metric` | Helper |
| 7.8 | `src/contracts.py` -> `EvaluationResult`, `ComparisonResult` | Contracts |
| 7.9 | `src/visualization/comparison_plots.py` -> `plot_mean_return_comparison`, `plot_return_distribution`, `plot_return_traces`, `plot_policy_comparison` | Hình so sánh |

**Evaluation contract:** reset seeds chung theo thứ tự cho mọi policy; action-randomness stream tách riêng theo policy. Không coi một lượt đánh giá là nhiều lượt độc lập.

---

## 9. FLOW 8 — NOTEBOOK ORCHESTRATION AND REPORT

**Business rule:** Notebook chỉ điều phối API công khai và diễn giải; không định nghĩa algorithm.

| Step | Code location | Behaviour |
|---|---|---|
| 8.1 | `notebook/lab1_reinforcement_learning_baseline.ipynb` N00–N13 | Narrative, gọi source APIs, hiển thị kết quả |
| 8.2 | `src/visualization/notebook_renderers.py` -> `render_*` | Render info/result thành HTML trong notebook |
| 8.3 | `src/visualization/notebook_renderers.py` -> `display_figure` | Hiển thị figure |
| 8.4 | `src/visualization/environment_step_plots.py` -> `capture_episode_trace`, `plot_cartpole_step_trajectory`, `plot_mountaincar_step_trajectory`, `plot_step_keyframes`, `save_episode_gif`, `render_state_frame`, `plot_dp_value_and_policy_map`, `plot_mountaincar_phase_portrait`, `plot_resource_comparison`, `plot_discretization_tradeoff`, `plot_return_histogram` | Hình chuyên đề |
| 8.5 | `src/visualization/html_report.py` -> `generate_lab1_html_report`, `build_html_report_from_notebook`, `inject_notebook_sections_into_html`, `extract_notebook_report_html`, `Lab1ReportArtifacts` | Xuất báo cáo HTML tự chứa |

---

## 10. CROSS-CUTTING CONCERN MAP

| Concern | Owner location | Rule |
|---|---|---|
| Shared contracts | `src/contracts.py` | Không import algorithm hay config |
| Configuration | `config/*.py` | Không import implementation |
| Environment lifecycle | `src/environments/` | Chủ sở hữu duy nhất của Gymnasium env |
| Determinism | Seed streams trong config + helper `_*_seed_schedule` | Reset seeds chung, action stream riêng |
| Fingerprint | `empirical_model._fingerprint`, `random_baseline._fingerprint`, `policy_adapter.policy_fingerprint`, `evaluate_rollouts._protocol_fingerprint` | Nhận diện cấu hình/model/protocol |
| Metrics | `src/evaluation/metrics.py` | Không import solver hay notebook |
| Visualization | `src/visualization/` | Chỉ vẽ từ result object, không chạy thí nghiệm |
| Dependency pinning | `src/lab/lab_1/requirements.txt` | Gymnasium, NumPy, Matplotlib |

---

## 11. ISSUE TRACEABILITY

| Issue | Architecture section | Code location |
|---|---|---|
| Đang cập nhật khi có issue record mới trong `docs/bugs/` | — | — |

---

## 12. RELATED DOCUMENTS

```text
docs/rule_for_human&AI/architecture_rule/architecture_rule.md
docs/rule_for_human&AI/working_rule_between_human&Agent/working_rule.md
docs/rule_for_human&AI/rule_code/rule_code.md
docs/architecture/adr/README.md
src/lab/lab_1/README.md
src/lab/lab_1/src/README.md
```

---

**Signature:** `Cursor Agent — REINFORCEMENT_LEARNING flow-to-code baseline`
