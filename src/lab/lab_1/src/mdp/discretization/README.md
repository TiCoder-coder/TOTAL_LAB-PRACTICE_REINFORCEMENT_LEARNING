# MDP · Discretization

- **Motivation/Background**: Observation của CartPole là vector liên tục 4 chiều, không thể dùng trực tiếp làm chỉ số bảng value. Thư mục này chuyển observation thành `state_index` nguyên qua một lưới rời rạc có fingerprint để tái lập.
- **Purpose**: Định nghĩa grid spec bất biến, bộ mã hóa có thống kê clipping, hàm dựng từ config và báo cáo mô tả lưới.
- **Overview Pipeline**: `DiscretizationConfig` → `build_discretizer()` sinh `edges` + `DiscretizationSpec` (kèm SHA-256 fingerprint) → `StateDiscretizer.encode()` ánh xạ observation → `flatten()` ra `state_index` → `describe_discretization()` tổng hợp `DiscretizationReport`.
- **Detailed Plan**: Trách nhiệm từng file; quy ước chỉ số; terminal sentinel; clipping; fingerprint; invariant.
- **References**: [MDP package](../README.md), [Discretization config](../../../config/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>▦ GRID SPEC · ENCODER · TERMINAL SENTINEL</strong></div>

## 1. Kiến trúc

```text
mdp/discretization/
├─ __init__.py           # re-export API ổn định
├─ spec.py               # DiscretizationSpec, ClippingDiagnostics, DiscretizationReport
├─ state_discretizer.py  # StateDiscretizer: encode, flatten, unflatten
└─ builder.py            # build_discretizer, describe_discretization
```

Phụ thuộc một chiều: `builder` → `state_discretizer` → `spec`. Không module nào import ngược lên `sampling` hay `empirical`.

## 2. Từng file

### `spec.py`

| Định nghĩa | Vai trò |
|---|---|
| `DiscretizationSpec` | Contract bất biến của lưới: `dimension_names`, `units`, `bins` (4 chiều), `edges` (mảng biên mỗi chiều), `index_order`, `overflow_strategy`, `num_states = prod(bins)`, `terminal_index = num_states`, `schema_version`, `fingerprint`. |
| `ClippingDiagnostics` | `total_observations`, `clipped_per_dimension`, `clipping_rate_per_dimension` — đo số lần giá trị vượt range cấu hình. |
| `DiscretizationReport` | `spec`, `bin_widths`, `total_value_array_size` (= `num_states + 1`), `cardinality_comparison` cho các mức 5/10/20 bins. |

### `state_discretizer.py`

`StateDiscretizer` giữ spec và bộ đếm clipping. Các thành phần:

| Thành phần | Ý nghĩa |
|---|---|
| `spec`, `num_states`, `terminal_index`, `fingerprint` | Property đọc từ spec. |
| `_bin_indices(arr, clip_counts)` | Logic lõi: clamp về `[low, high]`, `searchsorted(edges, side="right") - 1`, kẹp `[0, n_bins-1]`; giá trị đúng bằng `high` rơi vào bin cuối. Nếu `clip_counts is None` thì không ghi thống kê. |
| `encode_readonly(obs)` | Encode không side effect — dùng trong policy rollout mỗi bước. |
| `encode_tuple(obs)` | Encode và tăng `_total_encoded` / `_clipped_counts`. |
| `encode(obs)` | `flatten(encode_tuple(obs))`. |
| `flatten(bin_indices)` | Row-major: `flat = flat * n_bins + idx`. |
| `unflatten(state_index)` | Nghịch đảo của `flatten` cho state thường. |
| `get_clipping_diagnostics()` | Tổng hợp tỉ lệ clipping trên tổng số observation đã encode. |

### `builder.py`

- `build_discretizer(config)`: sinh `np.linspace(low, high, n_bins + 1)` cho từng chiều, kiểm tra biên hữu hạn và tăng nghiêm ngặt, băm JSON canonical (sort key, separator tối giản) thành fingerprint SHA-256, trả `StateDiscretizer`.
- `describe_discretization(discretizer)`: độ rộng bin mỗi chiều và so sánh cardinality.

## 3. Quy ước và invariant

1. **Không gian state**: `0 .. num_states-1` là state thường; `num_states` là sentinel hấp thụ cho terminal, nên mảng value có kích thước `num_states + 1`.
2. **Row-major (C-order)**: `index_order` khác `"C"` bị từ chối ngay ở config và trong `flatten`.
3. **Clipping minh bạch**: không bao giờ raise khi observation ngoài range; thay vào đó clamp và ghi nhận để báo cáo.
4. **Observation phải hữu hạn** và đúng shape `(4,)`; `NaN`/`inf` hoặc sai chiều raise `ValueError`.
5. **Fingerprint tất định**: cùng config ⇒ cùng hash; mọi artifact phía sau (empirical model, report) tham chiếu fingerprint này để phát hiện lệch pha dữ liệu.

**Liên kết:** [MDP package](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
