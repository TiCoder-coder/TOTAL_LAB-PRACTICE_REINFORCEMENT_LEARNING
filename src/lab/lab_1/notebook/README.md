# Lab 1 Notebook — Hướng dẫn thí nghiệm khoa học

- **Motivation/Background**: Notebook chính lưu lời giải thích học thuật, lời gọi source API, outputs và figures cho các câu hỏi Lab 1.
- **Purpose**: Hướng dẫn chuẩn bị kernel, chạy đúng thứ tự, hiểu luồng biến và diễn giải kết quả đã lưu mà không nhầm nội dung Markdown với execution evidence.
- **Overview Pipeline**: Runtime check → environment/baseline → CartPole MDP/discretization → sampling/model diagnostics → VI/PI → policy evaluation → trả lời câu hỏi/kết luận.
- **Detailed Plan**: Notebook identity; requirements và kernel; thao tác chạy; N00–N13 section map; variable flow; outputs, provenance, reproducibility và troubleshooting.
- **References**: [main Lab report](../README.md), [source guide](../src/README.md), [configuration guide](../config/README.md), [official notebook](./lab1_reinforcement_learning_baseline.ipynb), [Python compatibility bug record](../../../../docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md).
- **Created**: 2026-12-10T15:34:29+07:00
- **Last Updated**: 2026-12-10T15:49:15+07:00

---

<div align="center"><strong>📓 SCIENTIFIC NOTEBOOK · REPRODUCIBLE RUNS · EVIDENCE-LED INTERPRETATION</strong></div>

## 1. Notebook overview

Notebook chính là [`lab1_reinforcement_learning_baseline.ipynb`](./lab1_reinforcement_learning_baseline.ipynb). Nó điều phối source APIs, trình bày theory/methodology, lưu outputs và trả lời Q01–Q05. Canonical algorithms nằm trong [`src/`](../src/README.md), không được triển khai lặp trong notebook.

Notebook hiện có **44 cells**: Markdown mô tả và code orchestration. Saved execution counts đánh số các code cell từ 1 đến 15; 15 code cells có saved outputs, không có error output trong notebook hiện tại. Đây là metadata/output đã lưu, không phải lần chạy trong documentation task này.

## 2. Prerequisites và kernel

- Từ repository root, cài exact pins trong [`requirements.txt`](../requirements.txt): Gymnasium 1.4.0, NumPy 2.5.5 và Matplotlib 3.11.2.
- Python 3.10 không tương thích với NumPy 2.5.5 theo [bug record đã resolved](../../../../docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md); dùng Python ≥3.12. Saved N01 output và kernel metadata của notebook này ghi Python 3.14.8.
- Jupyter và `ipykernel` không được liệt kê trong Lab `requirements.txt`; cài chúng trong đúng môi trường theo môi trường học tập/repo của bạn nếu cần.
- Chọn kernel trỏ tới cùng interpreter đã cài Lab dependencies. Metadata hiện ghi kernelspec `rl-lab1-py314` / “RL Lab 1 (Python 3.14)”.
- Chạy từ repository root để import path `src.lab.lab_1...` resolve được.

Notebook N01 Markdown nhắc Python 3.12 và một fallback repo name `TOTAL_LAB-PRACTICE_REINFORCEMENT_LEARNING`; tên đó không khớp repository hiện tại. Hãy đổi working directory tới root checkout thực tế của bạn. Từ notebook directory có thể dùng relative `%cd ../../../..`; từ root thì không cần đổi thư mục. Documentation ghi rõ lệch này nhưng không sửa notebook theo protected scope.

## 3. Cách chạy notebook

1. Mở checkout `LAB&PARACTICE_REINFORCEMENT_LEARNING` trong Jupyter.
2. Cài các dependencies đã pin vào một Python interpreter tương thích; cài/đăng ký Jupyter kernel trong cùng môi trường nếu cần.
3. Đặt working directory tại repository root và chọn kernel tương ứng.
4. Chọn **Restart Kernel and Run All** để tránh dùng biến từ lần chạy cũ hoặc thực thi một phần.
5. Xem N01 để xác nhận Python, package pins và mismatch status trước khi tiếp tục.
6. Đọc outputs theo thứ tự N00–N13; lưu ý solver/timing output gắn với lần execution đã lưu.
7. Đọc Q&A, limitations và kết luận sau khi xem các bảng/figures tương ứng.

Không có CLI entrypoint được tài liệu hóa trong source; đường chạy chính thức là notebook gọi các source module. Chạy notebook có thực hiện environment interactions và sampling/rollout experiments. Các bước đó **không** được thực hiện trong documentation task.

## 4. Section map và variable dependencies

Cell index dưới đây là vị trí zero-based trong file; execution count chỉ có ở code cells.

| Notebook section | Cells (index) | Objective | Source APIs / config | Inputs → outputs |
|---|---:|---|---|---|
| N00 — header/context | 0 | Mục tiêu, artifacts và references | — | Định nghĩa phạm vi notebook |
| N01 — Q01 runtime | 1–2 | Kiểm tra interpreter và package pins | `get_runtime_report()` | Requirements → `runtime_report`; mismatch thì dừng |
| N02 — Q02 environments | 3–5 | CartPole/MountainCar spaces, rewards, termination/truncation | `EnvironmentConfig`, `collect_environment_infos()` | Config → `environment_infos` và Q02a–e |
| N03 — Q03 random baseline | 6–8 | Random Agent protocol, summary và figures | `BaselineConfig`, `run_random_baseline()`, `plot_random_baseline()` | Env config → `baseline_result`, summaries, metadata, 2 plots và Q03a–d |
| N04 — Q04A MDP | 9–11 | CartPole state/action/reward/dynamics semantics | `inspect_environment()`, `describe_cartpole_mdp()` | Environment metadata + γ → `mdp_specification` và Q04A |
| N05 — Q04B discretization | 12–14 | Bin ranges, cardinality, flatten/unflatten | `DiscretizationConfig`, `build_discretizer()`, `describe_discretization()`, plotter | Spec → `discretizer`, `discretization_report`, figure và Q04B |
| N06 — Q04C samples | 15–16 | Thu transitions và coverage | `DPConfig`, `collect_transitions()` | Environment/discretizer → `samples` và coverage output |
| N07 — Q04C empirical model | 17–18 | Sparse estimation, structural và predictive diagnostics | `estimate_empirical_mdp()`, `validate_empirical_mdp()`, `assess_model_predictions()` | `samples` + independent validation-seed stream → `empirical_model`, reports |
| N08 — Q04D VI | 19–20 | Bellman optimality planning | `value_iteration()` | Model + `dp_config` → `vi_result` |
| N09 — Q04D PI | 21–22 | Policy evaluation/improvement | `policy_iteration()` | Cùng model/config → `pi_result` |
| N10 — Q04D solver comparison | 23–26 | So sánh solver work, residual, time và outputs | `compare_planning_results()`, plotter | `vi_result`, `pi_result` → comparison table/figure, Q04C/D discussion |
| N11 — Q04E evaluation | 27–37 | So sánh Random, VI, PI; protocol, metrics và figures | `EvaluationConfig`, `compare_policies()`, metrics, comparison plotters | Model/solver policies → `comparison_result`, table, three figures, Q04E answers |
| N12 — Q05 theory | 38–42 | Trả lời model requirement, sampling, scale, continuous state, pros/cons | Source evidence + theory | Q05a–e, interpretation and limitations |
| N13 — conclusion | 43 | Kết quả, reproducibility, references | Prior outputs | Tổng hợp cuối notebook |

Luồng phụ thuộc chính:

```mermaid
flowchart LR
  RT["N01 runtime_report"] --> ENV["N02 environment_infos"]
  ENV --> BASE["N03 baseline_result"]
  ENV --> SPEC["N04 mdp_specification"]
  SPEC --> DISC["N05 discretizer"]
  DISC --> SAMPLES["N06 samples"]
  SAMPLES --> MODEL["N07 empirical_model"]
  MODEL --> VI["N08 vi_result"]
  MODEL --> PI["N09 pi_result"]
  VI --> COMP["N10 planning_comparison"]
  PI --> COMP
  VI --> ROLLOUT["N11 comparison_result"]
  PI --> ROLLOUT
  MODEL --> ROLLOUT
  DISC --> ROLLOUT
```

## 5. Output reading guide

- **N01–N02**: runtime, observation/action spaces và reward/dừng. N01 saved output hiện ghi Python 3.14.8 và ba pinned libraries khớp.
- **N03**: saved baseline summary và hai plots. Saved summary output: CartPole 100 episodes, mean return 21.2, sample SD 9.3041, median 19, min 8, max 70; MountainCar mean −200, SD 0, toàn bộ episode dài 200 bước. Trong N03 `RunMetadata` lưu Python 3.14.8 và UTC timestamp `2026-12-10T07:48:05.896859+00:00`.
- **N05**: 10,000 ordinary states, terminal sentinel 10,000, C-order `(4,2,7,1) ↔ 4271`; figure thể hiện bin/cardinality.
- **N06–N07**: 200,000 transitions; 648 ordinary states, 1,103 supported state-action pairs, 4,214 successor edges, 93.52% ordinary states unsupported. Structural report: 1,103 known / 18,897 unknown rows, max row-sum error `2.22e-16`, count error 0. Validation uses a distinct `validation` seed stream in notebook code: pair coverage 0.99867; successor support 0.99572; mean assigned probability 0.35903; reward absolute error 0.0.
- **N08–N10**: saved code outputs show VI converged after 1,376 sweeps (residual `9.8634e-7`, 0.3253 s); PI converged after 8 outer iterations / 14,672 inner sweeps (residual `9.8843e-9`, 1.5595 s). The saved N10 code output reports max value difference `9.7646e-5`, 15 policy differences and `agreed_within_tolerance=False` at `1e-6`. Both solver convergence flags being true does not mean their value arrays agree within that comparison tolerance.
- **N11**: three policies, 100 episodes each, common ordered reset seeds, action seeds separate by policy. Means: Random 20.79, VI 210.57, PI 181.13; sample SD 9.3887, 72.4412, 67.6337; DP fallback frequency 0. The notebook records two truncations for each DP policy and none for Random.

Figures are embedded in saved notebook outputs. This README links to the notebook instead of creating additional image files; no experimental figure was re-rendered for documentation.

## 6. Evidence reconciliation and known discrepancies

| Topic | Saved evidence | Conflicting text | Documentation treatment |
|---|---|---|---|
| Runtime | kernelspec metadata and N01 output: Python 3.14.8; N03 metadata also 3.14.8 | N01 prose recommends Python 3.12; N03 Q03 narrative says Python 3.12.15 | Keep pin recommendation separate from observed output; do not attribute 3.12.15 to the saved run |
| Q03 timing/provenance | N03 output metadata timestamp `07:48:05 UTC` | Q03 narrative gives `01:52:09 +07` for baseline and identifies a clean Python 3.12.15 run | Timestamp/version narrative does not match displayed `RunMetadata`; report exact output fields and mark narrative provenance unresolved |
| VI/PI wall time | N08/N09 saved code outputs and N10 metrics table: `0.3253 s`, `1.5595 s` | Q04D Markdown table reports `0.357 s`, `1.668 s` | Use saved paired code output for the documented table; disclose mismatch and do not rerun |
| VI/PI agreement | N10 saved output: max value diff `9.7646e-5`, 15 policy differences, agreement false | Q04D narrative says a tighter-tolerance rerun got `8.89e-7`, without a corresponding saved code output | Treat the rerun claim as notebook narrative, not measured saved evidence; actual rerun status is `UNVERIFIED` here |
| Course PDFs | PDF search found no Lab1/lecture PDFs in the checkout | Notebook references `Lab1.pdf`, `Chapter1.pdf`, `Chapter2.pdf`, `Chapter3 (1).pdf` | Keep these as course-provided references cited by the notebook; local PDF availability is `NOT_AVAILABLE` |

## 7. Reproducibility and troubleshooting

Notebook/source defaults use master seed 42 and separated `baseline`, `sampling`, `validation`, and `evaluation` streams. Evaluation policies share ordered reset seeds but use policy-specific action seeds. Metadata records package versions and configuration fingerprints; `source_revision` is `None` in saved metadata, so the output alone does not identify a Git commit.

| Symptom | Likely cause | Action |
|---|---|---|
| `No matching distribution found for numpy==2.5.5` | Python 3.10 environment | Select Python ≥3.12; bug record states the incompatibility is resolved using a compatible environment |
| `ModuleNotFoundError: src...` | Kernel working directory is not repository root | Change to the checkout root, restart kernel and rerun all |
| N01 reports missing/mismatched package | Jupyter selected a different interpreter from the environment where pins were installed | Select the corresponding kernel; rerun N01 before later cells |
| Outputs reflect an earlier partial run | State survived cell reruns or cells ran out of order | Restart kernel and run all sequentially |

The setup instructions and observed version do not certify all operating systems. Only the saved local runtime evidence in the notebook is cited; Windows behavior has not been verified. Testing status for this task: `NOT_RUN_IN_CURRENT_TASK`.

**Tài liệu liên quan:** [source/API guide](../src/README.md) · [config defaults](../config/README.md) · [main scientific report](../README.md) · [Lab test guide](../__tests__/README.md).
