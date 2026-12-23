# reports/assets/ — Hình đã xuất của báo cáo Lab 1

- **Motivation/Background**: Báo cáo HTML nhúng hình base64, nhưng reviewer và tài liệu cũng cần bản PNG rời để trích dẫn hoặc kiểm tra từng hình.
- **Purpose**: Lưu các biểu đồ PNG do plotting code của Lab 1 sinh ra.
- **Overview Pipeline**: result object → `plot_*` trong `src/visualization/` → PNG tại đây.
- **Detailed Plan**: Danh mục hình; quy ước đặt tên; lưu ý bằng chứng.
- **References**: [`../lab1_report.html`](../lab1_report.html), [`../../src/visualization/`](../../src/visualization/).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Danh mục hình

Hiện có 20 file PNG, nhóm theo chủ đề:

| Nhóm | Ví dụ file |
|---|---|
| Baseline | `baseline_cartpole.png`, `baseline_mountaincar.png` |
| Discretization | `discretization.png`, `discretization_tradeoff.png` |
| Sampling / model | `sampling_coverage_heatmap.png`, `model_prediction_accuracy.png` |
| Dynamic Programming | `dp_convergence.png`, `dp_value_policy_map.png`, `dp_resource_comparison.png`, `dp_fallback_locations.png` |
| Step / keyframe | `cartpole_step_trajectory.png`, `cartpole_random_keyframes.png`, `cartpole_dp_keyframes.png`, `mountaincar_step_trajectory.png`, `mountaincar_random_keyframes.png`, `mountaincar_phase_portrait.png` |
| So sánh policy | `comparison_mean_return.png`, `comparison_distribution.png`, `comparison_return_traces.png`, `comparison_return_histogram.png` |

## 2. Quy ước đặt tên

`<chủ đề>_<khía cạnh>.png`, chữ thường, phân tách bằng dấu gạch dưới, theo nhóm thí nghiệm.

## 3. Lưu ý bằng chứng

Đây là hình đã lưu của một lần chạy, không phải kết quả tái sinh tự động mỗi lần mở. Số liệu in trong hình thuộc lần chạy tạo ra chúng; không suy diễn chúng là kết quả mới. Tái sinh bằng pipeline trong [`../../src/visualization/html_report.py`](../../src/visualization/html_report.py).
