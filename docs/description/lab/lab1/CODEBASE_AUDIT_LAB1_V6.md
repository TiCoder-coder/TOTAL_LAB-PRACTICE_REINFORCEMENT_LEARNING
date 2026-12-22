# Lab 1 — Tra cứu kết quả và bản đồ Notebook–Source

- **Motivation/Background**: Kết quả của Lab 1 được trình bày trong nhiều code cell, bảng và biểu đồ. Người đọc cần tìm nhanh một kết quả và lần tới đúng hàm source tạo ra nó.
- **Purpose**: Kiểm kê chức năng codebase, thu thập kết quả đã lưu và liên kết kết quả → output → code cell → file/hàm/dòng source.
- **Overview Pipeline**: Chọn kết quả cần xem → đọc chức năng và ngữ cảnh → mở output → theo code cell tới module thực thi.
- **Detailed Plan**: §01 bảng tìm kết quả; §02 hướng dẫn đọc; §03 chi tiết N01–N13; §04 modules; §05 contracts; §06 danh mục cells; §07 tài liệu liên quan.
- **References**: [README Lab 1](../../../../src/lab/lab_1/README.md), [notebook chính](../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb), [quy ước Markdown](../../../../.agents/rules/MD_CONVENTION.md), [quy tắc kết quả](../../../../.agents/rules/RESULTS_REPORTING.md).
- **Created**: 2026-12-11T01:17:52+07:00
- **Last Updated**: 2026-12-11T01:56:53+07:00

---

[STATUS: ACTIVE]

<div align="center">
  <img src="../../../../src/lab/lab_1/assets/lab1_banner.svg" alt="Lab 1 — Môi trường, Random Agent, MDP và Dynamic Programming" width="100%">
  <p><strong>KẾT QUẢ · CHỨC NĂNG · NOTEBOOK · SOURCE</strong></p>
</div>

Tài liệu giúp trả lời: **“Kết quả này nằm ở đâu, có ý nghĩa gì và được tạo bằng code nào?”** Các số liệu là output đã lưu trong notebook, không phải experiment được chạy mới khi viết tài liệu.

| Tôi cần tìm kết quả | Tôi cần hiểu chức năng | Tôi cần tìm code |
|:---:|:---:|:---:|
| [**Mở bảng kết quả**](#quick-results) | [**Mở chi tiết N01–N13**](#notebook-map) | [**Mở bản đồ modules**](#modules) |
| Bảng, số liệu và biểu đồ | Mục nào làm gì, input/output là gì | File, hàm và dòng thực thi |

---

<a id="quick-results"></a>
## 01 Tìm nhanh kết quả

Bấm **Kết quả** để tới output; bấm tên mục để xem chức năng và code tạo ra kết quả đó.

| Tôi muốn xem… | Đọc nhanh kết quả đã lưu | Kết quả | Giải thích và source |
|---|---|---|---|
| **Python và thư viện** | Python 3.14.8; ba thư viện khớp requirement pins | [Runtime output][nb-2-out-0] | [N01](#n01) |
| **Observation, actions, reward, điều kiện dừng** | CartPole: 4 chiều, 2 actions; MountainCar: 2 chiều, 3 actions | [Environment output][nb-4-out-0] | [N02](#n02) |
| **Reward trung bình Random Agent** | 100 episodes/môi trường; mean CartPole 21.2, MountainCar −200 | [Summary][nb-7-out-0] | [N03](#n03) |
| **Hai đường learning curve baseline** | Raw return và rolling mean window 10 | [CartPole][nb-7-out-2] · [MountainCar][nb-7-out-3] | [N03](#n03) |
| **Mô tả CartPole dưới dạng MDP** | State liên tục, action rời rạc, reward và mục tiêu planning | [MDP output][nb-10-out-0] | [N04](#n04) |
| **Bins và state index** | 10.000 ordinary states; terminal index 10000; flatten ví dụ = 4271 | [Indexing output][nb-13-out-0] · [Figure][nb-13-out-1] | [N05](#n05) |
| **Samples và độ phủ** | 200.000 transitions; 648 states; 1.103 state-action pairs | [Coverage][nb-16-out-0] | [N06](#n06) |
| **Kiểm chứng empirical model** | Structural report valid; held-out successor support ≈ 0.99572 | [Structural][nb-18-out-0] · [Predictive][nb-18-out-1] | [N07](#n07) |
| **Value Iteration** | Converged=True; 1.376 sweeps; residual ≈ 9.863e−7 | [VI output][nb-20-out-0] | [N08](#n08) |
| **Policy Iteration** | Converged=True; 8 outer iterations; 14.672 inner sweeps | [PI output][nb-22-out-0] | [N09](#n09) |
| **So sánh hai solver** | 15 policy differences; values chưa khớp tolerance 1e−6 | [Bảng][nb-24-out-0] · [Differences][nb-24-out-1] · [Figure][nb-24-out-2] | [N10](#n10) |
| **Random so với VI/PI** | 100 episodes/policy; mean 20.79 / 210.57 / 181.13 | [Comparison table][nb-31-out-0] · [Deltas][nb-31-out-1] | [N11](#n11) |
| **Biểu đồ performance của ba policy** | Mean ± sample SD, distribution và return traces | [Mean][nb-32-out-0] · [Distribution][nb-32-out-1] · [Traces][nb-32-out-2] | [N11](#n11) |
| **Fallback và reset/action seeds** | Diagnostic stream của ba policy | [Diagnostics][nb-33-out-0] | [N11](#n11) |
| **Giải thích lý thuyết Q05** | Vai trò model, continuous state và chi phí DP | [Phần trả lời][nb-38] | [N12](#n12) |
| **Kết luận toàn bài** | Tổng hợp kết quả và giới hạn thực nghiệm | [Phần kết luận][nb-43] | [N13](#n13) |

---

<a id="reading-guide"></a>
## 02 Cách đọc kết quả và sử dụng liên kết

### Ngữ cảnh chung của các số liệu

| Nội dung | Ngữ cảnh |
|---|---|
| Đo cái gì? | Undiscounted episode return/length, coverage, model diagnostics, solver convergence và policy comparison |
| Để trả lời điều gì? | Các câu Q01–Q05; phân biệt baseline, planning và final evaluation |
| Khi nào? | Output notebook lưu ngày 2026-12-10; thời điểm cụ thể của baseline/evaluation nằm trong RunMetadata |
| Ở đâu? | Notebook chính, chạy headless trên CPU máy local; không dùng output fixture thay cho experiment |
| Ai sử dụng? | Nhóm Lab 1 và người đọc cần truy vết kết quả tới implementation |
| Tính như thế nào? | Requirement pins, master seed 42, named streams, environment horizons và các config được mô tả tại từng mục |

Runtime trong output N01 là **Python 3.14.8, Gymnasium 1.4.0, NumPy 2.5.5, Matplotlib 3.11.2**. Các bảng dưới đây mô tả số liệu đang lưu; không tự xác nhận lại mọi kết luận hoặc coi phần prose là một lần đo độc lập.

**Cell code và output khác nhau:** code cell thường chỉ gọi một orchestrator; phép tính thật nằm trong source module. Mỗi mục chỉ ra cả hai để người đọc tìm được nơi sở hữu logic.

<details>
<summary><strong>Cách tìm đúng cell, output và dòng code</strong></summary>

- N01–N13 là tên mục logic, không phải execution count.
- cell_id nhận diện cell; index JSON chỉ vị trí trong danh sách cells và bắt đầu từ 0.
- Output index cũng bắt đầu từ 0. Một code cell có thể có summary, metadata và nhiều figures.
- Link **Code cell** chỉ tới trường source trong notebook; link **Output** chỉ tới phần tử outputs cụ thể.
- Tất cả link file dùng đường dẫn tương đối trong repository. Khi pull về thư mục bất kỳ trên máy khác, link vẫn trỏ tới file local của chính checkout đó, không mở trang GitHub.
- Link source kèm khoảng dòng bằng fragment #L… để định vị. Khả năng nhảy đúng dòng phụ thuộc trình soạn thảo; nếu chỉ mở được file, dùng Go to Line với số dòng trong link hoặc bảng.
- Link notebook mở file local. Trong notebook viewer, tìm mục N01–N13 hoặc cell_id đã ghi; muốn tra số dòng JSON thì mở file bằng Text Editor. Link dòng JSON không được coi là link trực tiếp tới output trong mọi notebook viewer.
- Đường dẫn và khoảng dòng đã được đối chiếu với dữ liệu local; hành vi điều hướng phụ thuộc trình xem.
- [Danh mục đầy đủ 44 cells](#cell-registry) được thu gọn ở cuối để tra cứu khi cần.

</details>

~~~mermaid
flowchart LR
  R["Kết quả cần tìm"] --> O["Output notebook"]
  O --> C["Code cell gọi API"]
  C --> F["Hàm source và dòng code"]
  F --> D["Config, contracts và modules phụ thuộc"]
~~~

---

<a id="notebook-map"></a>
## 03 Chức năng và kết quả từng mục notebook

<a id="n01"></a>
### N01 · Q01 — Python và dependencies

**Chức năng:** đọc các phiên bản đã khóa, in interpreter/versions và kiểm tra package thiếu hoặc lệch trước khi dùng môi trường.

**Kết quả lưu:** Python 3.14.8; Gymnasium 1.4.0, NumPy 2.5.5, Matplotlib 3.11.2 đều được in là khớp.

| Xem gì? | Link |
|---|---|
| Kết quả | [Runtime output][nb-2-out-0] |
| Code cell | [n01-runtime · execution 1][nb-2-code] |
| Hàm tạo kết quả | [get_runtime_report() · inspection.py dòng 14–41][runtime] |
| Contract trả về | [RuntimeReport · contracts.py][contracts] |

**Luồng dữ liệu:** [requirements](../../../../src/lab/lab_1/requirements.txt) → get_runtime_report() → RuntimeReport → cell in báo cáo.

<a id="n02"></a>
### N02 · Q02 — Phân tích hai môi trường

**Chức năng:** trình bày observation/action spaces, reward, termination và truncation của CartPole/MountainCar.

**Kết quả lưu:** CartPole shape (4,), 2 actions, horizon 500; MountainCar shape (2,), 3 actions, horizon 200. CartPole nhận +1 mỗi bước; MountainCar nhận −1 mỗi bước.

| Xem gì? | Link |
|---|---|
| Kết quả | [Bảng và metadata môi trường][nb-4-out-0] |
| Code cell | [n02-inspection · execution 2][nb-4-code] |
| Câu trả lời | [Q02a–e][nb-5] |
| Hàm đọc metadata | [collect_environment_infos(), inspect_environment() · inspection.py dòng 44–114][inspection] |
| Hàm tạo environment | [make_environment() · factory.py dòng 6–26][factory] |
| Cấu hình | [EnvironmentConfig · environment_config.py dòng 7–30][environment-config] |

**Ý nghĩa:** terminated là dừng theo bài toán; truncated là dừng bởi giới hạn bên ngoài. Hai cờ được giữ riêng trong các kết quả rollout.

<a id="n03"></a>
### N03 · Q03 — Random Agent baseline

**Chức năng:** Random Policy chọn action đều, chạy 100 episodes cho mỗi môi trường rồi tạo summary, metadata và hai biểu đồ baseline.

**Kết quả lưu:** CartPole mean return **21.2**, sample SD khoảng **9.3041**, min/max **8/70**. MountainCar mean return **−200**, sample SD **0**, mean length **200 bước**.

| Xem gì? | Link |
|---|---|
| Summary | [Output 0 · thống kê hai môi trường][nb-7-out-0] |
| Cấu hình, seeds, thời điểm chạy | [Output 1 · RunMetadata][nb-7-out-1] |
| Biểu đồ | [Output 2 · CartPole][nb-7-out-2] · [Output 3 · MountainCar][nb-7-out-3] |
| Code cell | [n03-baseline · execution 3][nb-7-code] |
| Câu trả lời | [Q03a–d][nb-8] |
| Hàm điều phối | [run_random_baseline() · random_baseline.py dòng 87–149][baseline] |
| Hàm chạy episodes | [run_episode()/run_episodes() · episode_runner.py dòng 53–174][runner] |
| Hàm thống kê | [summarize_episodes() · metrics.py dòng 19–50][summary] |
| Hàm tính đường trung bình | [rolling_mean() · metrics.py dòng 53–75][rolling] |
| Hàm vẽ | [plot_random_baseline() · baseline_plots.py dòng 9–39][baseline-plots] |

**Luồng tính toán:** [BaselineConfig][baseline-config] + [EnvironmentConfig][environment-config] → [seed schedule][baseline-seeds] → [RandomPolicy][random-policy] → EpisodeResult → summary/rolling mean → BaselineResult.

**Cách đọc MountainCar:** raw return và rolling mean trùng tại −200 nên nhìn như một đường. Tất cả episodes trong kết quả tham chiếu chạm giới hạn 200 bước; đường nằm ngang không biểu thị policy đã học hoặc hội tụ.

<a id="n04"></a>
### N04 · Q04A — CartPole dưới dạng MDP

**Chức năng:** mô tả state/action/reward/transition, gamma và mục tiêu planning/evaluation từ metadata môi trường.

**Kết quả lưu:** state liên tục bốn chiều; action 0/1; reward và điều kiện dừng được in lại cùng mô tả MDP.

| Xem gì? | Link |
|---|---|
| Kết quả | [MDP output][nb-10-out-0] |
| Code cell | [fd6d7973 · execution 4][nb-10-code] |
| Câu trả lời | [Q04A][nb-11] |
| Hàm tạo specification | [describe_cartpole_mdp() · specification.py dòng 31–67][specification] |
| Metadata đầu vào | [inspect_environment() · inspection.py][inspection] |

**Ý nghĩa:** state liên tục chưa có bảng hữu hạn trực tiếp. Planning dùng discounted expected return; rollout báo undiscounted episode return.

<a id="n05"></a>
### N05 · Q04B — Discretization và state indexing

**Chức năng:** chia bốn chiều thành bins, ánh xạ observation sang chỉ số C-order và dành một terminal sentinel.

**Kết quả lưu:** **10.000 ordinary states**, terminal index **10000**, flatten (4,2,7,1) = **4271**; unflatten trả lại đúng tuple đó.

| Xem gì? | Link |
|---|---|
| States, fingerprint và ví dụ indexing | [Text output][nb-13-out-0] |
| Figure | [Ảnh discretization/cardinality][nb-13-out-1] |
| Code cell | [da023e6d · execution 5][nb-13-code] |
| Câu trả lời | [Q04B][nb-14] |
| Hàm tạo/đọc discretizer | [build_discretizer(), describe_discretization() · discretization.py dòng 169–217][build-discretizer] |
| Hàm encode/indexing | [StateDiscretizer · discretization.py dòng 40–166][discretizer] |
| Cấu hình | [DiscretizationConfig · discretization_config.py dòng 8–41][discretization-config] |
| Hàm vẽ | [plot_discretization() · discretization_plots.py dòng 8–44][discretization-plots] |

**Ý nghĩa:** tăng bins làm tổng states tăng theo tích số bins các chiều; encode không phải phép inverse duy nhất từ chỉ số về raw observation. Notebook có [một output ảnh lặp][nb-13-out-2]; đó không phải experiment khác.

<a id="n06"></a>
### N06 · Q04C — Thu samples và coverage

**Chức năng:** Random Policy tương tác môi trường qua Episode Runner; sink thu raw transitions rồi encode thành TransitionRecord và tính coverage.

**Kết quả lưu:** **200.000 transitions**, **648 ordinary states**, **1.103 state-action pairs**, **4.214 successor edges**; **93.52%** ordinary states chưa có supported action.

| Xem gì? | Link |
|---|---|
| Coverage | [CoverageDiagnostics][nb-16-out-0] |
| Tổng samples, cutoff và stop reason | [Text output][nb-16-out-1] |
| Code cell | [8cb0128e · execution 6][nb-16-code] |
| Hàm điều phối | [collect_transitions() · sampling.py dòng 147–205][sampling] |
| Hàm encode và tính coverage | [_encode_transitions(), _coverage() · sampling.py dòng 66–144][encode-transitions] |
| Nguồn raw transitions | [Episode Runner · episode_runner.py][runner] |

**Ý nghĩa:** natural termination ánh xạ successor tới terminal sentinel; truncation giữ ordinary encoded next state. Nhiều samples không đồng nghĩa phủ đều toàn bộ states.

<a id="n07"></a>
### N07 · Q04C — Empirical MDP và kiểm chứng model

**Chức năng:** tính transition frequencies và expected rewards; đọc structural report và predictive diagnostics từ một seed stream validation riêng.

**Kết quả lưu:** structural report có is_valid=True, 1.103 known rows, max row-sum error khoảng **2.22e−16**. Held-out report dùng **200.000 transitions**, covered pair rate **0.99867**, successor support rate khoảng **0.99572** và reward MAE **0**.

| Xem gì? | Link |
|---|---|
| Structural validation | [Output 0 · ModelValidationReport][nb-18-out-0] |
| Held-out predictive diagnostics | [Output 1 · ModelPredictionReport][nb-18-out-1] |
| Model fingerprint | [Output 2 · text][nb-18-out-2] |
| Code cell | [e5540fbc · execution 7][nb-18-code] |
| Câu trả lời | [Q04C][nb-25] |
| Hàm ước lượng | [estimate_empirical_mdp() · empirical_model.py dòng 38–105][estimate] |
| Hàm structural validation | [validate_empirical_mdp() · empirical_model.py dòng 108–164][model-validator] |
| Hàm predictive diagnostics | [assess_model_predictions() · empirical_model.py dòng 167–220][predictions] |
| Nguồn validation samples | [collect_transitions() · sampling.py][sampling] |

**Ý nghĩa:** structural validity và predictive support là hai loại thông tin khác nhau. Các số trên mô tả report đã lưu, không chứng minh model bằng true dynamics hay phủ toàn bộ grid.

<a id="n08"></a>
### N08 · Q04D — Value Iteration

**Chức năng:** lặp Bellman optimality backup trên sparse empirical model, tạo policy và báo convergence metadata.

**Kết quả lưu:** converged=True, stop reason TOLERANCE_REACHED, **1.376 sweeps**, final optimality residual khoảng **9.863e−7**, planning wall time **0.3253 giây**.

| Xem gì? | Link |
|---|---|
| Kết quả | [VI output][nb-20-out-0] |
| Code cell | [cef8c7d4 · execution 8][nb-20-code] |
| Solver | [value_iteration() · value_iteration.py dòng 12–59][vi] |
| Phép tính bên dưới | [Bellman backup, greedy policy và residual · bellman.py][bellman] |
| Tham số | [DPConfig · dynamic_programming_config.py dòng 7–69][dp-config] |

**Ý nghĩa:** flag convergence và residual thuộc empirical model cùng gamma=0.99; không phải kết luận tối ưu cho CartPole liên tục.

<a id="n09"></a>
### N09 · Q04D — Policy Iteration

**Chức năng:** đánh giá policy bằng lặp số, cải thiện policy và theo dõi stability/residual.

**Kết quả lưu:** converged=True, stop reason POLICY_STABLE, **8 outer iterations**, **14.672 inner evaluation sweeps**, final residual khoảng **9.884e−9**, planning wall time **1.5595 giây**.

| Xem gì? | Link |
|---|---|
| Kết quả | [PI output][nb-22-out-0] |
| Code cell | [d53bef3d · execution 9][nb-22-code] |
| Solver | [policy_iteration() · policy_iteration.py dòng 66–134][pi] |
| Policy evaluation | [_evaluate_policy() · policy_iteration.py dòng 26–43][pi-evaluation] |
| Phép tính bên dưới | [Policy/optimality backup · bellman.py][bellman] |

**Ý nghĩa:** một PI outer iteration bao gồm nhiều evaluation sweeps, khác đơn vị của một VI sweep.

<a id="n10"></a>
### N10 · Q04D — So sánh planning

**Chức năng:** tổng hợp chi phí/convergence của VI/PI, so sánh value arrays và policy arrays, trình bày figure.

**Kết quả lưu:** max value difference khoảng **9.7646e−5**, **15 policy differences**; agreed_within_tolerance=False tại tolerance **1e−6**.

| Xem gì? | Link |
|---|---|
| Số đếm và thời gian được report | [Planning metrics table][nb-24-out-0] |
| Value/policy differences | [Text output][nb-24-out-1] |
| Figure | [Convergence và cost figure][nb-24-out-2] |
| Code cell | [bb0f447e · execution 10][nb-24-code] |
| Câu trả lời | [Q04D][nb-26] |
| Hàm tạo comparison | [compare_planning_results() · metrics.py dòng 77–124][planning-metrics] |
| Hàm vẽ | [plot_planning_convergence() · dp_plots.py dòng 8–62][planning-plots] |

**Cách đọc:** hai solver đều lưu converged=True theo điều kiện dừng riêng, nhưng không khớp nhau trong tolerance comparison. Các con số cost ở đây là counter do solver report; tài liệu này không đo lại tổng computation. [Output ảnh lặp][nb-24-out-3] là cùng nội dung figure trong lần hiển thị, không phải lần planning khác.

<a id="n11"></a>
### N11 · Q04E — So sánh Random, VI và PI trên môi trường thật

**Chức năng:** chạy 100 CartPole episodes cho mỗi policy trên cùng ordered reset seeds, action seeds riêng, horizon 500; tạo bảng summary và ba loại figure.

**Kết quả lưu:** mean returns **Random 20.79**, **VI 210.57**, **PI 181.13**. Đây là evaluation stream riêng, không phải dữ liệu baseline N03 được dùng lại.

| Tôi cần xem… | Code cell | Output | Source tạo dữ liệu |
|---|---|---|---|
| Config evaluation | [92811131 · execution 11][nb-29-code] | [Config và fingerprint][nb-29-out-0] | [EvaluationConfig · evaluation_config.py dòng 7–42][evaluation-config] |
| Giao thức và danh sách policy | [9db75043 · execution 12][nb-30-code] | [Environment/protocol/policy IDs][nb-30-out-0] | [compare_policies() · evaluate_rollouts.py dòng 164–262][compare] |
| Bảng metrics và chênh lệch | [4f30cb62 · execution 13][nb-31-code] | [Bảng][nb-31-out-0] · [Deltas][nb-31-out-1] | [summarize_evaluation()][evaluation-summary], [build_comparison_table()][comparison-table], [comparison_summary()][comparison-summary] |
| Mean, distribution và traces | [4c0c5757 · execution 14][nb-32-code] | [Mean ± SD][nb-32-out-0] · [Distribution][nb-32-out-1] · [Traces][nb-32-out-2] | [Mean plot][mean-plot] · [Distribution plot][distribution-plot] · [Trace plot][trace-plot] |
| Planning/fallback/seed diagnostics | [627fff6a · execution 15][nb-33-code] | [Diagnostic stream][nb-33-out-0] | [Evaluation orchestrator][compare], [metrics][evaluation-summary], [RunMetadata construction][evaluation-metadata] |

**Luồng tính toán:** [DP policy adapter][adapter] + [shared reset/per-policy action seeds][evaluation-seeds] → [Episode Runner][runner] → EvaluationResult → ComparisonResult → bảng/figures.

**Đơn vị metrics:** return là tổng reward không chiết khấu; sample SD dùng ddof=1; length là số bước; termination/truncation count đếm các cờ tương ứng.

**Đọc fallback:** output lưu frequency=0.0 cho VI/PI và None cho Random. Đây là giá trị đang hiển thị; việc thu thập output không tự xác nhận rằng rollout thực tế không có fallback. Trace dữ liệu qua [compare_policies()][compare], [Episode Runner][runner] và [summarize_evaluation()][evaluation-summary] cho biết nơi tạo từng field.

**Câu trả lời:** [Q04E-0][nb-34] · [Q04E-a][nb-35] · [Q04E-b][nb-36] · [Q04E-c][nb-37].

<a id="n12"></a>
### N12 · Q05 — Bản chất Dynamic Programming

**Chức năng:** giải thích lý thuyết và liên hệ với implementation. N12 gồm các Markdown cells, không có code execution hoặc output riêng.

| Câu hỏi | Mở nội dung | Liên hệ source/kết quả |
|---|---|---|
| DP có cần model không? | [Q05-a][nb-38] | [EmpiricalMDP][contracts] và [expected Bellman backups][bellman] |
| Vì sao ước lượng transition probabilities? | [Q05-b][nb-39] | [Sampling][sampling], [estimation][estimate], [N07](#n07) |
| 100.000 states có khả thi không? | [Q05-c][nb-40] | [Sparse Bellman operations][bellman], [N10](#n10); memory là ước lượng lý thuyết |
| Continuous environment khó ở đâu? | [Q05-d][nb-41] | [StateDiscretizer][discretizer] và [discretization config][discretization-config] |
| Ưu/nhược model-based DP? | [Q05-e][nb-42] | [Coverage](#n06), [model](#n07), [planning](#n08), [evaluation](#n11) |

Các câu trả lời là nội dung giải thích, không phải phép đo mới độc lập với những output đã dẫn chiếu.

<a id="n13"></a>
### N13 — Kết luận toàn bài

**Chức năng:** tổng hợp kết quả Q01–Q05, giới hạn mô hình/thống kê và tài liệu tham khảo.

| Xem gì? | Link |
|---|---|
| Kết luận và hạn chế | [Markdown cell e7cff500][nb-43] |
| Kết quả môi trường | [N02](#n02) |
| Baseline | [N03](#n03) |
| Coverage và model | [N06](#n06) · [N07](#n07) |
| Planning và comparison | [N08](#n08) · [N09](#n09) · [N10](#n10) · [N11](#n11) |

N13 không có output thực thi riêng; các số liệu trong kết luận cần được đọc cùng code/output tương ứng ở trên.

---

<a id="modules"></a>
## 04 Bản đồ modules — file nào làm gì?

| Nhóm chức năng | Vai trò | File/hàm tiêu biểu |
|---|---|---|
| Configuration | Environment IDs/horizons/seeds; budgets/bins/tolerances/protocol | [EnvironmentConfig][environment-config] · [BaselineConfig][baseline-config] · [DiscretizationConfig][discretization-config] · [DPConfig][dp-config] · [EvaluationConfig][evaluation-config] |
| Environments | Đọc runtime, tạo environment và thu metadata | [inspection.py][inspection] · [factory.py][factory] · [runtime report][runtime] |
| Agents | Chọn uniform integer action bằng RNG tường minh | [RandomPolicy/make_random_policy() · random_agent.py][random-policy] |
| Experiments | Quản lý episode lifecycle và điều phối baseline | [episode_runner.py][runner] · [random_baseline.py][baseline] |
| MDP specification | Mô tả state/action/reward và objective | [describe_cartpole_mdp() · specification.py][specification] |
| Discretization | Encode observation, flatten/unflatten và clipping diagnostics | [StateDiscretizer · discretization.py][discretizer] |
| Sampling | Thu raw transitions, encode records và coverage | [collect_transitions() · sampling.py][sampling] |
| Empirical model | Ước lượng sparse P/R, structural/predictive reports | [estimation][estimate] · [validation][model-validator] · [prediction][predictions] |
| Dynamic Programming | Shared Bellman operations, VI và PI | [bellman.py][bellman] · [value_iteration.py][vi] · [policy_iteration.py][pi] |
| Policy adapter | Đổi raw observation thành discrete state/action; theo dõi fallback | [DiscretePolicyAdapter · policy_adapter.py][adapter] |
| Evaluation | Fair seed schedules và rollout comparison | [evaluate_rollouts.py][compare] |
| Metrics | Episode summary, rolling mean, planning/evaluation tables | [summary][summary] · [rolling][rolling] · [planning metrics][planning-metrics] · [evaluation metrics][evaluation-summary] |
| Visualization | Nhận result objects và trả Matplotlib Figure | [baseline][baseline-plots] · [discretization][discretization-plots] · [planning][planning-plots] · [comparison][mean-plot] |
| Shared contracts | Cấu trúc trao đổi dữ liệu giữa các modules | [contracts.py · dòng 15–296][contracts] |

**Notebook làm gì?** Gọi API, giữ result objects, hiển thị bảng/figures và trình bày câu trả lời. Để tìm phép tính, theo link tới source thay vì chỉ đọc lệnh display trong cell.

---

<a id="contracts-map"></a>
## 05 Dữ liệu vào/ra và contracts

| Contract | Chứa thông tin gì? | Nguồn tạo → nơi sử dụng | Định nghĩa |
|---|---|---|---|
| RuntimeReport | Interpreter, versions, mismatch | Runtime inspection → N01 | [contracts.py dòng 132–137][contract-runtime] |
| EnvironmentInfo | Observation/action/reward/lifecycle metadata | Environment inspection → N02, MDP specification | [contracts.py dòng 280–296][contract-environment] |
| Policy | policy_id và callable observation/RNG → action | Random/DP adapter → Episode Runner | [contracts.py dòng 15–19][contract-policy] |
| EpisodeSeeds / SeedSchedule | Ordered reset/action seeds theo env và policy | Baseline/sampling/evaluation → runner | [contracts.py dòng 23–33][contract-seeds] |
| RawTransition | Observation, action, reward, next observation và flags | Runner → optional sink | [contracts.py dòng 37–49][contract-raw] |
| EpisodeResult | Return, length, flags, seeds, fallback của một episode | Runner → baseline/evaluation metrics | [contracts.py dòng 56–66][contract-episode] |
| EpisodeSummary | Count, mean/SD/median/min/max return và length | Metrics → bảng baseline/evaluation | [contracts.py dòng 70–80][contract-summary] |
| RunMetadata | Runtime, configuration, fingerprint, seeds và timestamp | Experiment/evaluation → notebook display | [contracts.py dòng 84–95][contract-metadata] |
| BaselineResult | Episodes, summaries, rolling means và metadata | Baseline → N03, baseline plots | [contracts.py dòng 123–128][contract-baseline] |
| TransitionRecord | Encoded state/action/reward/successor/flags | Sampling encoder → empirical model | [contracts.py dòng 141–150][contract-transition] |
| SamplingResult / CoverageDiagnostics | Encoded records, coverage và sampling metadata | Collection → N06, estimation, predictive report | [contracts.py dòng 154–178][contract-sampling] |
| EmpiricalMDP | Sparse offsets/successors/probabilities/counts/rewards/masks | Estimator → Bellman/VI/PI/adapter | [contracts.py dòng 182–196][contract-model] |
| ModelValidationReport / ModelPredictionReport | Structural issues và predictive support/reward metrics | Model checks → N07 | [contracts.py dòng 200–218][contract-model-reports] |
| DPResult / PlanningComparison | Values/policy/convergence/cost và so sánh solver | VI/PI → N08–N10 và adapter | [contracts.py dòng 222–251][contract-planning] |
| EvaluationResult / ComparisonResult | Rollout summaries, fallback, table/deltas và protocol | Evaluation → N11/plots | [contracts.py dòng 255–276][contract-evaluation] |

---

<a id="cell-registry"></a>
## 06 Tra cứu cell ID khi cần

<details>
<summary><strong>Mở danh sách 44 cells — index, cell ID, loại và execution count</strong></summary>

| Index JSON | Mục | cell_id và link snapshot | Loại | Execution |
|---|---|---|---|---|
| 0 | Header | [lab1-header][nb-0] | markdown | — |
| 1 | N01 | [n01-setup][nb-1] | markdown | — |
| 2 | N01 | [n01-runtime][nb-2] | code | 1 |
| 3 | N02 | [n02-context][nb-3] | markdown | — |
| 4 | N02 | [n02-inspection][nb-4] | code | 2 |
| 5 | Q02a–e | [n02-answers][nb-5] | markdown | — |
| 6 | N03 | [n03-context][nb-6] | markdown | — |
| 7 | N03 | [n03-baseline][nb-7] | code | 3 |
| 8 | Q03a–d | [n03-answers][nb-8] | markdown | — |
| 9 | N04 | [9a7490a6][nb-9] | markdown | — |
| 10 | N04 | [fd6d7973][nb-10] | code | 4 |
| 11 | Q04A | [2123ba18][nb-11] | markdown | — |
| 12 | N05 | [b4720a9b][nb-12] | markdown | — |
| 13 | N05 | [da023e6d][nb-13] | code | 5 |
| 14 | Q04B | [ba9e896e][nb-14] | markdown | — |
| 15 | N06 | [3896f08e][nb-15] | markdown | — |
| 16 | N06 | [8cb0128e][nb-16] | code | 6 |
| 17 | N07 | [22962778][nb-17] | markdown | — |
| 18 | N07 | [e5540fbc][nb-18] | code | 7 |
| 19 | N08 | [17182c23][nb-19] | markdown | — |
| 20 | N08 | [cef8c7d4][nb-20] | code | 8 |
| 21 | N09 | [6b2affbf][nb-21] | markdown | — |
| 22 | N09 | [d53bef3d][nb-22] | code | 9 |
| 23 | N10 | [992fe259][nb-23] | markdown | — |
| 24 | N10 | [bb0f447e][nb-24] | code | 10 |
| 25 | Q04C | [7a8cccee][nb-25] | markdown | — |
| 26 | Q04D | [b6596751][nb-26] | markdown | — |
| 27 | N11 | [4a1644b1][nb-27] | markdown | — |
| 28 | N11 protocol | [df7f91dd][nb-28] | markdown | — |
| 29 | N11 config | [92811131][nb-29] | code | 11 |
| 30 | N11 rollout | [9db75043][nb-30] | code | 12 |
| 31 | N11 table | [4f30cb62][nb-31] | code | 13 |
| 32 | N11 plots | [4c0c5757][nb-32] | code | 14 |
| 33 | N11 diagnostics | [627fff6a][nb-33] | code | 15 |
| 34 | Q04E-0 | [5f9e28bd][nb-34] | markdown | — |
| 35 | Q04E-a | [8586cb85][nb-35] | markdown | — |
| 36 | Q04E-b | [2d53f8a7][nb-36] | markdown | — |
| 37 | Q04E-c | [6722be72][nb-37] | markdown | — |
| 38 | N12 / Q05-a | [04911918][nb-38] | markdown | — |
| 39 | N12 / Q05-b | [446b3757][nb-39] | markdown | — |
| 40 | N12 / Q05-c | [968a2af0][nb-40] | markdown | — |
| 41 | N12 / Q05-d | [34a4f53b][nb-41] | markdown | — |
| 42 | N12 / Q05-e | [496eb283][nb-42] | markdown | — |
| 43 | N13 | [e7cff500][nb-43] | markdown | — |

</details>

---

<a id="references"></a>
## 07 Tài liệu liên quan

| Tài liệu | Dùng để xem gì? |
|---|---|
| [README Lab 1](../../../../src/lab/lab_1/README.md) | Tổng quan khoa học, architecture, APIs và hướng dẫn tái lập |
| [Notebook chính](../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb) | Code cells, output và phần trả lời bài tập |
| [Source README](../../../../src/lab/lab_1/src/README.md) | Trách nhiệm modules và APIs |
| [Configuration README](../../../../src/lab/lab_1/config/README.md) | Ý nghĩa config/defaults |
| [Notebook README](../../../../src/lab/lab_1/notebook/README.md) | Kernel, cách chạy và mục notebook |
| [Requirements](../../../../src/lab/lab_1/requirements.txt) | Ba package pins của Lab 1 |

**REINFORCEMENT_LEARNING · LAB 1 · KẾT QUẢ VÀ NOTEBOOK–SOURCE**

[Tìm kết quả](#quick-results) · [N01–N13](#notebook-map) · [Modules](#modules) · [Contracts](#contracts-map) · [Cell IDs](#cell-registry)

[nb-2-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L66-L76
[nb-4-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L119-L141
[nb-7-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L214-L223
[nb-7-out-2]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L233-L242
[nb-7-out-3]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L243-L252
[nb-10-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L321-L336
[nb-13-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L389-L399
[nb-13-out-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L400-L409
[nb-16-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L473-L481
[nb-18-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L530-L538
[nb-18-out-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L539-L547
[nb-20-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L600-L610
[nb-22-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L646-L657
[nb-24-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L694-L710
[nb-24-out-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L711-L720
[nb-24-out-2]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L721-L730
[nb-31-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L940-L962
[nb-31-out-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L963-L976
[nb-32-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1003-L1012
[nb-32-out-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1013-L1022
[nb-32-out-2]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1023-L1032
[nb-33-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1058-L1078
[nb-38]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1246-L1282
[nb-43]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1430-L1476
[nb-2-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L78-L92
[runtime]: ../../../../src/lab/lab_1/src/environments/inspection.py#L14-L41
[contracts]: ../../../../src/lab/lab_1/src/contracts.py#L15-L296
[nb-4-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L143-L161
[nb-5]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L163-L178
[inspection]: ../../../../src/lab/lab_1/src/environments/inspection.py#L44-L114
[factory]: ../../../../src/lab/lab_1/src/environments/factory.py#L6-L26
[environment-config]: ../../../../src/lab/lab_1/config/environment_config.py#L7-L30
[nb-7-out-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L224-L232
[nb-7-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L254-L278
[nb-8]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L280-L297
[baseline]: ../../../../src/lab/lab_1/src/experiments/random_baseline.py#L87-L149
[runner]: ../../../../src/lab/lab_1/src/experiments/episode_runner.py#L53-L174
[summary]: ../../../../src/lab/lab_1/src/evaluation/metrics.py#L19-L50
[rolling]: ../../../../src/lab/lab_1/src/evaluation/metrics.py#L53-L75
[baseline-plots]: ../../../../src/lab/lab_1/src/visualization/baseline_plots.py#L9-L39
[baseline-config]: ../../../../src/lab/lab_1/src/contracts.py#L99-L119
[baseline-seeds]: ../../../../src/lab/lab_1/src/experiments/random_baseline.py#L26-L54
[random-policy]: ../../../../src/lab/lab_1/src/agents/random_agent.py#L12-L28
[nb-10-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L338-L353
[nb-11]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L355-L365
[specification]: ../../../../src/lab/lab_1/src/mdp/specification.py#L31-L67
[nb-13-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L421-L437
[nb-14]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L439-L449
[build-discretizer]: ../../../../src/lab/lab_1/src/mdp/discretization.py#L169-L217
[discretizer]: ../../../../src/lab/lab_1/src/mdp/discretization.py#L40-L166
[discretization-config]: ../../../../src/lab/lab_1/config/discretization_config.py#L8-L41
[discretization-plots]: ../../../../src/lab/lab_1/src/visualization/discretization_plots.py#L8-L44
[nb-13-out-2]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L410-L419
[nb-16-out-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L482-L490
[nb-16-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L492-L503
[sampling]: ../../../../src/lab/lab_1/src/mdp/sampling.py#L147-L205
[encode-transitions]: ../../../../src/lab/lab_1/src/mdp/sampling.py#L66-L144
[nb-18-out-2]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L548-L554
[nb-18-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L556-L575
[nb-25]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L755-L765
[estimate]: ../../../../src/lab/lab_1/src/mdp/empirical_model.py#L38-L105
[model-validator]: ../../../../src/lab/lab_1/src/mdp/empirical_model.py#L108-L164
[predictions]: ../../../../src/lab/lab_1/src/mdp/empirical_model.py#L167-L220
[nb-20-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L612-L621
[vi]: ../../../../src/lab/lab_1/src/dynamic_programming/value_iteration.py#L12-L59
[bellman]: ../../../../src/lab/lab_1/src/dynamic_programming/bellman.py#L9-L110
[dp-config]: ../../../../src/lab/lab_1/config/dynamic_programming_config.py#L7-L69
[nb-22-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L659-L669
[pi]: ../../../../src/lab/lab_1/src/dynamic_programming/policy_iteration.py#L66-L134
[pi-evaluation]: ../../../../src/lab/lab_1/src/dynamic_programming/policy_iteration.py#L26-L43
[nb-24-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L742-L753
[nb-26]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L766-L791
[planning-metrics]: ../../../../src/lab/lab_1/src/evaluation/metrics.py#L77-L124
[planning-plots]: ../../../../src/lab/lab_1/src/visualization/dp_plots.py#L8-L62
[nb-24-out-3]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L731-L740
[nb-29-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L873-L885
[nb-29-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L864-L871
[evaluation-config]: ../../../../src/lab/lab_1/config/evaluation_config.py#L7-L42
[nb-30-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L911-L925
[nb-30-out-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L900-L909
[compare]: ../../../../src/lab/lab_1/src/evaluation/evaluate_rollouts.py#L164-L262
[nb-31-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L978-L988
[evaluation-summary]: ../../../../src/lab/lab_1/src/evaluation/metrics.py#L135-L165
[comparison-table]: ../../../../src/lab/lab_1/src/evaluation/metrics.py#L168-L198
[comparison-summary]: ../../../../src/lab/lab_1/src/evaluation/metrics.py#L201-L222
[nb-32-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1034-L1043
[mean-plot]: ../../../../src/lab/lab_1/src/visualization/comparison_plots.py#L27-L63
[distribution-plot]: ../../../../src/lab/lab_1/src/visualization/comparison_plots.py#L66-L84
[trace-plot]: ../../../../src/lab/lab_1/src/visualization/comparison_plots.py#L87-L113
[nb-33-code]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1080-L1104
[evaluation-metadata]: ../../../../src/lab/lab_1/src/evaluation/evaluate_rollouts.py#L114-L161
[adapter]: ../../../../src/lab/lab_1/src/evaluation/policy_adapter.py#L13-L54
[evaluation-seeds]: ../../../../src/lab/lab_1/src/evaluation/evaluate_rollouts.py#L32-L69
[nb-34]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1106-L1147
[nb-35]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1148-L1185
[nb-36]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1186-L1217
[nb-37]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1218-L1245
[nb-39]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1283-L1319
[nb-40]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1320-L1360
[nb-41]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1361-L1392
[nb-42]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1393-L1429
[contract-runtime]: ../../../../src/lab/lab_1/src/contracts.py#L132-L137
[contract-environment]: ../../../../src/lab/lab_1/src/contracts.py#L280-L296
[contract-policy]: ../../../../src/lab/lab_1/src/contracts.py#L15-L19
[contract-seeds]: ../../../../src/lab/lab_1/src/contracts.py#L23-L33
[contract-raw]: ../../../../src/lab/lab_1/src/contracts.py#L37-L49
[contract-episode]: ../../../../src/lab/lab_1/src/contracts.py#L56-L66
[contract-summary]: ../../../../src/lab/lab_1/src/contracts.py#L70-L80
[contract-metadata]: ../../../../src/lab/lab_1/src/contracts.py#L84-L95
[contract-baseline]: ../../../../src/lab/lab_1/src/contracts.py#L123-L128
[contract-transition]: ../../../../src/lab/lab_1/src/contracts.py#L141-L150
[contract-sampling]: ../../../../src/lab/lab_1/src/contracts.py#L154-L178
[contract-model]: ../../../../src/lab/lab_1/src/contracts.py#L182-L196
[contract-model-reports]: ../../../../src/lab/lab_1/src/contracts.py#L200-L218
[contract-planning]: ../../../../src/lab/lab_1/src/contracts.py#L222-L251
[contract-evaluation]: ../../../../src/lab/lab_1/src/contracts.py#L255-L276
[nb-0]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L3-L24
[nb-1]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L25-L52
[nb-2]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L53-L93
[nb-3]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L94-L105
[nb-4]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L106-L162
[nb-6]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L179-L200
[nb-7]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L201-L279
[nb-9]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L298-L307
[nb-10]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L308-L354
[nb-12]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L366-L375
[nb-13]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L376-L438
[nb-15]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L450-L459
[nb-16]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L460-L504
[nb-17]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L505-L516
[nb-18]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L517-L576
[nb-19]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L577-L586
[nb-20]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L587-L622
[nb-21]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L623-L632
[nb-22]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L633-L670
[nb-23]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L671-L680
[nb-24]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L681-L754
[nb-27]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L792-L809
[nb-28]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L810-L850
[nb-29]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L851-L886
[nb-30]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L887-L926
[nb-31]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L927-L989
[nb-32]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L990-L1044
[nb-33]: ../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb#L1045-L1105
