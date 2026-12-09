# LAB 1 — PRE-PROCESS PLAN FOR VIÊN Q03

## THÔNG TIN TÀI LIỆU

| Trường | Giá trị |
|---|---|
| Document | `pre_process_vien_q03.md` |
| Document ID | `RL-LAB1-Q03-VIEN-PREPROCESS` |
| Trạng thái | `[STATUS: APPROVED — IMPLEMENTED, REVIEW PENDING]` |
| Người phụ trách | Chủ sở hữu dự án / Viên |
| Ngày tạo | `2026-12-10T00:00:00+07:00` |
| Cập nhật lần cuối | `2026-12-10T01:05:00+07:00` |
| Mốc nhánh | `lab1.v2` tại merge commit `7a3ec5b` |
| Kế hoạch chi tiết liên quan | [Kế hoạch chi tiết Q03](../../../plan_detail/lab/lab1/plan_detail_vien_q03.md) |
| Phê duyệt | `OWNER_APPROVED` |

## 1. HIỆN TRẠNG CƠ SỞ

- Source H01 của Thường đã có trên nhánh local `lab1.v2`.
- H01 gồm `EnvironmentConfig`, `RuntimeReport`, `EnvironmentInfo`, environment factory, module inspection, requirements đã khóa phiên bản và notebook N01–N02.
- H01 đang ở trạng thái `CHẤP_NHẬN_MỘT_PHẦN_ĐANG_CHỜ_SMOKE_VERIFICATION`.
- Hiện chưa có source implementation Q03.
- Plan này không cho phép push lên remote branch.

## 2. CÁC FILE PHẢI ĐỌC TRƯỚC KHI LÀM

- [Lab 1 master plan](../../../plan_overview/lab/lab1/plan_overview.md)
- [Q03 detail plan](../../../plan_detail/lab/lab1/plan_detail_vien_q03.md)
- [EnvironmentConfig](../../../../../src/lab/lab_1/config/environment_config.py)
- [H01 contracts](../../../../../src/lab/lab_1/src/contracts.py)
- [Environment factory](../../../../../src/lab/lab_1/src/environments/factory.py)
- [Environment inspection](../../../../../src/lab/lab_1/src/environments/inspection.py)
- [Lab 1 notebook](../../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb)
- [Logging/checkpoint rules](../../../../../.agents/rules/LOGGING_CHECKPOINT_RULES.md)
- [Notebook header convention](../../../../../.agents/rules/NOTEBOOK_HEADER_CONVENTION.md)
- [Results reporting rules](../../../../../.agents/rules/RESULTS_REPORTING.md)

## 3. DANH SÁCH FILE ĐƯỢC PHÉP GHI CHÍNH XÁC

```text
src/lab/lab_1/config/baseline_config.py
src/lab/lab_1/src/agents/random_agent.py
src/lab/lab_1/src/experiments/episode_runner.py
src/lab/lab_1/src/experiments/random_baseline.py
src/lab/lab_1/src/visualization/baseline_plots.py
src/lab/lab_1/src/contracts.py
src/lab/lab_1/src/evaluation/metrics.py
src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb
```

Không được sửa file nào khác nếu chưa có scope expansion được phê duyệt.

## 4. CÁC THAO TÁC THEO THỨ TỰ

1. Owner review và phê duyệt kế hoạch chi tiết Q03 cùng các contract C03–C05/C12.
2. Kiểm tra baseline H01 và phiên bản shared contract trước khi code.
3. Triển khai configuration và các contract type đã được phê duyệt.
4. Triển khai random policy.
5. Triển khai Episode Runner dùng chung.
6. Tạo implementation ban đầu của `metrics.py` theo API đã freeze để Nhật review và tái sử dụng.
7. Triển khai baseline orchestration ở source và gọi summary/rolling mean từ `metrics.py` dùng chung.
8. Triển khai các helper visualization.
9. Thêm các cell gọi N03 và markdown giải thích vào notebook.
10. Chỉ chạy các bước validation tuần tự đã được phê duyệt.
11. Chuẩn bị bàn giao H02 cho Minh và Nhật.

### Dependency bắt buộc: `metrics.py` của Nhật

Q03 sử dụng `src/lab/lab_1/src/evaluation/metrics.py` làm module dùng chung cho summary statistics và rolling mean. Canonical ownership/review/maintenance vẫn thuộc Nhật; implementation ban đầu được Viên tạo theo owner approval để Nhật tái sử dụng và mở rộng. Việc dùng module chung là bắt buộc trong phạm vi plan này vì:

- Q03 và Q04E/Q05 cần cùng định nghĩa cho mean, độ phân tán và rolling mean.
- Tránh Viên và Nhật triển khai hai logic metrics khác nhau.
- Giữ notebook ở vai trò gọi API và trình bày, không chứa logic tính toán.

Nhật có thể tự đọc các shared contracts và kế hoạch Q03 để review API metrics. Theo owner approval hiện tại, Viên được tạo implementation ban đầu trong write set Q03; Nhật là canonical reviewer/maintainer và có quyền tái sử dụng, điều chỉnh hoặc mở rộng module cho Q04E/Q05 sau handoff.

Gate `METRICS_API_READY` phải đạt trước bước hoàn thiện baseline summary, rolling mean, visualization và N03. Nếu gate chưa đạt, Viên được tiếp tục phần random policy, Episode Runner và episode records, nhưng không được tự tạo metrics thay thế hoặc đánh dấu H02 hoàn tất.

## 5. INVARIANT ĐƯỢC BẢO VỆ

- Behavior và public field của H01 phải giữ tương thích ngược.
- Không định nghĩa training loop hoặc rollout loop trong notebook.
- Không thêm thuật toán Q04 hoặc logic discretization.
- Seed phải tường minh và tái lập được; timestamp không bao giờ là seed.
- `terminated` và `truncated` phải giữ riêng biệt.
- Summary statistics và rolling mean phải đi qua `metrics.py` dùng chung; implementation ban đầu do Viên tạo phải được Nhật review trước khi tái sử dụng cho Q04E/Q05.
- Không âm thầm loại bỏ episode bị lỗi.
- Không âm thầm sửa observation hoặc reward gốc.
- Không thêm comment source, icon hoặc code thử nghiệm đã comment.
- Không đưa secret, credential hoặc dữ liệu production vào project.

## 6. KIỂM CHỨNG VÀ BẰNG CHỨNG

Execution report phải nêu:

- các command chính xác đã dùng;
- phiên bản Python và dependency;
- số episode theo từng environment;
- seed stream và configuration fingerprint;
- summary statistics và đường dẫn artifact;
- thứ tự chạy notebook;
- lỗi, warning và các giới hạn đã biết.

Mọi metric được báo cáo phải có ngữ cảnh What, Why, When, Where, Who và How.

## 7. ĐIỀU KIỆN DỪNG

Phải dừng và báo cáo nếu:

- chưa có Owner approval;
- H01 smoke verification thất bại;
- không có runtime đã khóa phiên bản;
- shared contract cần thay đổi ngoài định nghĩa đã phê duyệt;
- thiếu dependency hoặc file cần thiết;
- `metrics.py` hoặc API metrics chưa sẵn sàng trước bước baseline summary;
- validation thất bại hoặc có warning chưa giải thích;
- task mở rộng ra ngoài Q03.

## 8. TRẠNG THÁI CÁC GATE

```text
RELATED_FILE_READ_COMPLETE=true
WORKING_RULE_READ=true
ARCHITECTURE_RULE_READ=true
RULE_CODE_READ=true
PHASE_DETAIL_READ_COMPLETE=true
UPSTREAM_REQUIRED_PHASES_HEALTHY=pending_h01_smoke_verification
PREPROCESS_PLAN_CREATED=true
USER_APPROVED_PREPROCESS_PLAN=true
NO_OTHER_ACTIVE_EXECUTION_TASK=true
EXECUTION_STATUS=IMPLEMENTED_PENDING_NOTEBOOK_VERIFICATION_AND_NHAT_REVIEW
H01_SMOKE_VERIFICATION=PASS
UPSTREAM_REQUIRED_PHASES_HEALTHY=true
SHARED_CONTRACTS_FROZEN=true
METRICS_API_READY=initial_implementation_created_pending_nhat_review
```
