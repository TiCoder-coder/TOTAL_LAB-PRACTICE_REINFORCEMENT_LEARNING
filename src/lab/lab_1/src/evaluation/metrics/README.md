# Evaluation · Metrics

- **Motivation/Background**: Sau khi policy chạy xong, kết quả thô là danh sách `EpisodeResult` và `DPResult`. Cần một tầng biến chúng thành số liệu so sánh được: trung bình, độ lệch chuẩn mẫu, learning curve, bảng so sánh và chuỗi định dạng.
- **Purpose**: Cung cấp metric mô tả cho episode, planning và policy-level, cùng hàm định dạng số ổn định để báo cáo.
- **Overview Pipeline**: `EpisodeResult[]` → `summarize_episodes()` → `EpisodeSummary`; `DPResult` → `compare_planning_results()` → `PlanningComparison`; `EvaluationResult[]` → `summarize_evaluation()` → `assemble_comparison()` → `ComparisonResult` → `build_comparison_table()` → `format_metric()`.
- **Detailed Plan**: Trách nhiệm từng file; công thức; kiểm tra đầu vào; quy ước standar deviation.
- **References**: [Evaluation package](../README.md), [Contracts](../../contracts/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>∑ EPISODE STATS · PLANNING COMPARISON · POLICY TABLE</strong></div>

## 1. Kiến trúc

```text
evaluation/metrics/
├─ __init__.py          # re-export API ổn định
├─ episode_metrics.py   # summarize_episodes, rolling_mean
├─ planning_metrics.py  # compare_planning_results
├─ comparison_metrics.py# assemble_comparison, summarize_evaluation, comparison_summary, build_comparison_table
└─ formatting.py        # format_metric
```

## 2. Từng file

### `episode_metrics.py`

- `summarize_episodes(episodes)` → `EpisodeSummary`:
  - `mean_return`, `std_return` (ddof=1), `median_return`, `min/max_return`,
  - `mean_length`, `std_length` (ddof=1), `min/max_length`.
  - Raise `ValueError` khi: danh sách rỗng, length không phải số nguyên không âm, return không hữu hạn, hoặc `< 2` episode (không thể tính độ lệch chuẩn mẫu).
- `rolling_mean(values, window)` → trung bình mở rộng rồi trượt; `window` đầu tiên dùng trung bình cộng dồn, sau đó trượt cửa sổ cố định. Validate: 1-D, `window` nguyên dương, toàn bộ giá trị hữu hạn.

### `planning_metrics.py`

`compare_planning_results(vi_result, pi_result)` → `PlanningComparison`: so sánh giá trị tối ưu, residual, số sweep, thời gian CPU/wall và xác định thuật toán nhanh hơn; đòi hỏi hai kết quả đến từ cùng model (fingerprint khớp).

### `comparison_metrics.py`

- `summarize_evaluation(comparison)` / `comparison_summary(...)`: tổng hợp ngắn gọn theo policy.
- `assemble_comparison(evaluations, metadata)` → `ComparisonResult`.
- `build_comparison_table(comparison)`: bảng dạng hàng/cột sẵn sàng render.

### `formatting.py`

`format_metric(value, precision)` chuẩn hóa số thực (giữ dấu, số chữ số thập phân) để bảng báo cáo ổn định giữa các lần chạy.

## 3. Invariant

1. Mọi thống kê độ lệch chuẩn dùng ddof=1 (mẫu), không ddof=0.
2. Không metric nào nuốt dữ liệu lỗi: NaN/inf hoặc shape sai đều raise `ValueError`.
3. Kết quả là object bất biến trong `contracts`; metric không mutate đầu vào.

**Liên kết:** [Evaluation package](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
