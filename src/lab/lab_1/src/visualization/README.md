# visualization/ — Biểu đồ khoa học và báo cáo HTML

- **Motivation/Background**: Kết quả của Lab 1 cần được trình bày trực quan cho người học và cho báo cáo HTML tự chứa. Tách toàn bộ code vẽ khỏi code tính toán đảm bảo hình ảnh chỉ phản ánh result object đã có, không tự chạy lại thí nghiệm ngầm.
- **Purpose**: Cung cấp các hàm vẽ Matplotlib `Figure` từ `BaselineResult`, `DiscretizationReport`, `PlanningComparison`, `ComparisonResult`, và renderer HTML/notebook, cùng pipeline tạo báo cáo HTML.
- **Overview Pipeline**: result object → `plot_*` → `Figure` → (notebook renderer hoặc HTML report) → output.
- **Detailed Plan**: Trách nhiệm; file; nhóm hàm; renderer; báo cáo HTML; quy ước; lỗi.
- **References**: [`baseline_plots.py`](baseline_plots.py), [`discretization_plots.py`](discretization_plots.py), [`dp_plots.py`](dp_plots.py), [`comparison_plots.py`](comparison_plots.py), [`environment_step_plots.py`](environment_step_plots.py), [`notebook_renderers.py`](notebook_renderers.py), [`html_report.py`](html_report.py), [`contracts.py`](../contracts.py).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Trách nhiệm

Chỉ đọc result object và tạo hình/report. Không chạy policy hay solver (ngoại lệ duy nhất là `html_report.py`, là pipeline độc lập tái tạo thí nghiệm để xuất báo cáo). Không import notebook.

## 2. Danh sách file

| File | Vai trò |
|---|---|
| [`baseline_plots.py`](baseline_plots.py) | Return và rolling mean của baseline |
| [`discretization_plots.py`](discretization_plots.py) | Lưới bin 2D, edges, và chi tiết pole-angle |
| [`dp_plots.py`](dp_plots.py) | Hội tụ và chi phí tính toán VI vs PI |
| [`comparison_plots.py`](comparison_plots.py) | So sánh return giữa policy |
| [`environment_step_plots.py`](environment_step_plots.py) | Trace episode, keyframe, GIF và các hình chuyên đề |
| [`notebook_renderers.py`](notebook_renderers.py) | Render HTML cho output notebook |
| [`html_report.py`](html_report.py) | Tạo báo cáo HTML tự chứa từ notebook và assets |

## 3. baseline_plots.py

`plot_random_baseline(result: BaselineResult, env_id: str) -> Figure`

- Lọc episode theo `env_id`; raise nếu rỗng.
- Vẽ episode return và rolling mean.
- Kiểm tra rolling mean tồn tại, đúng độ dài và toàn bộ dữ liệu hữu hạn.
- Trục: episode vs undiscounted episode return.

## 4. discretization_plots.py

| Hàm | Input | Hình |
|---|---|---|
| `plot_discretization(report)` | `DiscretizationReport` | 3 panel: lưới position-angle 2D; edges từng chiều; tăng trưởng `k^4` (log scale) |
| `plot_pole_angle_bins(report)` | `DiscretizationReport` | Dải bin của pole_angle với nhãn bin ID, trục rad và trục độ phụ (secondary axis) |

`plot_pole_angle_bins` chỉ hiển thị lại bin hiện có, không thay đổi cấu hình rời rạc hóa.

## 5. dp_plots.py

`plot_planning_convergence(comparison: PlanningComparison) -> Figure`

- Panel trái: residual history (log scale) của VI và PI.
- Panel phải: bar chart `backups` và `edge evaluations` cho VI/PI.
- Chỉ vẽ lịch sử khi mảng không rỗng.

## 6. comparison_plots.py

| Hàm | Hình |
|---|---|
| `plot_mean_return_comparison(result)` | Bar mean return, error bar là sample SD, nhãn giá trị |
| `plot_return_distribution(result)` | Boxplot returns theo policy |
| `plot_return_traces(result)` | Return theo episode và rolling mean (không phải training curve) |
| `plot_policy_comparison(result)` | Gom ba hình trên thành tuple |

Màu cố định theo `policy_id` (`random`, `value_iteration`, `policy_iteration`) với palette dự phòng. Nhãn lấy từ `policy_id` thay `_` bằng space và title-case.

## 7. environment_step_plots.py

Trace và hình chuyên đề:

| Hàm | Việc làm |
|---|---|
| `StepTrace` | Dataclass lưu observations, actions, rewards, cumulative rewards, cờ, length, return |
| `capture_episode_trace(...)` | Chạy một episode (có `max_steps` tùy chọn) và ghi trace |
| `plot_cartpole_step_trajectory(random_trace, dp_trace=None)` | 2x2: cart position, pole angle, action, cumulative reward |
| `plot_mountaincar_step_trajectory(trace)` | Trajectory MountainCar |
| `plot_step_keyframes(trace, num_frames=6)` | Frame tiêu biểu của episode |
| `render_state_frame(...)` | Vẽ một state thành ảnh |
| `save_episode_gif(...)` | Lưu GIF từ keyframes |
| `plot_dp_value_and_policy_map(...)` | Bản đồ value và policy của DP |
| `plot_sampling_coverage_and_heatmap(...)` | Coverage của mẫu |
| `plot_mountaincar_phase_portrait(trace)` | Phase portrait position–velocity |
| `plot_resource_comparison(vi, pi)` | So sánh tài nguyên VI/PI |
| `plot_discretization_tradeoff(...)` | Đánh đổi số bin và độ chính xác |
| `plot_model_prediction_accuracy(...)` | Độ chính xác dự đoán của model |
| `plot_fallback_locations(...)` | Nơi adapter phải fallback |
| `plot_return_histogram(comparison_res)` | Histogram return |

Helper nội bộ: `_figure_to_pil`. `PIL.Image` dùng cho GIF/frame.

## 8. notebook_renderers.py

Trả về chuỗi HTML (kèm CSS responsive, hỗ trợ dark mode qua `prefers-color-scheme`) để notebook hiển thị kết quả. Không tính metric và không sửa dữ liệu thí nghiệm.

| Nhóm | Hàm |
|---|---|
| Hiển thị | `display_figure(figure)` |
| Environment | `render_environment_inspection(...)` |
| MDP/MDP model | `render_mdp_specification`, `render_discretization_report`, `render_sampling_coverage`, `render_empirical_mdp_reports` |
| Solver | `render_value_iteration_result`, `render_policy_iteration_result`, `render_planning_diagnostics` |
| Evaluation | `render_evaluation_config`, `render_evaluation_identity`, `render_fallback_diagnostics` |
| Baseline | `render_baseline_result(...)` |
| Helper | `_html_text`, `_format_vector`, `_format_box`, `_format_actions` |

## 9. html_report.py

### `Lab1ReportArtifacts`

Dataclass `frozen` gồm `html_path` và `asset_paths`.

### Pipeline

| Hàm | Việc làm |
|---|---|
| `generate_lab1_html_report(output_dir, target_transitions=50_000, eval_episodes=50, baseline_episodes=100)` | Chạy lại thí nghiệm Lab 1 và lưu assets + HTML |
| `build_html_report_from_notebook(...)` | Dựng HTML từ notebook đã chạy |
| `inject_notebook_sections_into_html(...)` | Chèn section notebook vào HTML |
| `extract_notebook_report_html(...)` | Trích HTML output từ notebook |

Helper: `_save_figure` (lưu PNG và trả data-URI base64), `_encode_file_base64`.

`generate_lab1_html_report` import các module của Lab để chạy lại: baseline, discretization, sampling, empirical model, VI/PI, planning comparison, rollout evaluation, và các hàm vẽ. Đây là entry point độc lập tạo artifact `reports/lab1_report.html`, không phải plotting thuần.

## 10. Quy ước

- Hàm `plot_*` nhận result object, không nhận config để tự chạy.
- Màu và nhãn policy nhất quán giữa các hình so sánh.
- Hình không tự ghi ra disk; nơi gọi quyết định lưu.
- Renderer chỉ render; tính toán ở evaluation/metrics.

## 11. Lỗi thường gặp

| Tình huống | Kết quả |
|---|---|
| Không có episode cho `env_id` | `ValueError` |
| Thiếu rolling mean hoặc sai độ dài | `ValueError` |
| Dữ liệu không hữu hạn | `ValueError` |
| `ComparisonResult` không phải 3 policy | `ValueError` từ metrics phía trước |
