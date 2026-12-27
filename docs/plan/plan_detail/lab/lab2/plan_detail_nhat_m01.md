# Lab 2 · M01 · Nhật · Environment Foundation & Configuration

- **Motivation/Background**: Minh cần biết kích thước Q và lịch seed trước khi xây dựng policy.
- **Purpose**: Hoàn thành B01A và bàn giao H01 cho Minh.
- **Overview Pipeline**: Thiết kế đã duyệt → Nhật → H01
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.7.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-27T16:03:16+07:00

[Danh sách năm hồ sơ](plan_detail.md) · [Nhiệm vụ](../../../plan_overview/lab/lab2/plan_overview.md#sec-06) · [Kiểm thử](#tests) · [Nghiệm thu](#accept)

**Trạng thái** — DRAFT · Chờ review Plan Detail · NOT_RUN. Người phụ trách Nhật. Người kiểm tra khi nhận Minh.

## 1. Entry criteria

- **Nguồn** — Lab2.pdf tr. 1–2. B01A theo [phân công](../../../plan_overview/lab/lab2/plan_overview.md#assignment).
- **Đầu vào duy nhất** — Thiết kế đã duyệt. Đối chiếu cấu hình và schema đã duyệt trước khi tạo module nền tảng.
- **Hiện trạng khi lập kế hoạch** — [Khung Lab 2](../../../../../src/lab/lab_2/README.md) có README và .gitkeep. Chưa có module Python hoặc notebook thực thi. Các file dưới đây là mục tiêu dự kiến.
- **Trước khi code** — Sau khi duyệt hồ sơ, kiểm tra lại branch, HEAD, working tree và đầu vào thực tế. Lập `pre_process_nhat_m01.md` theo DEC06 khi đường dẫn được chốt. Chờ duyệt pre-process.

## 2. File ownership & API

Đường dẫn module tính từ `src/lab/lab_2/`. File test nằm trong `src/lab/lab_2/__tests__/`.

| ID | Module dự kiến | Phạm vi | Test |
|---|---|---|---|
| F01 | `config/experiment_config.py` | ExperimentConfig, build_seed_schedule | `test_configuration.py` |
| F02 | `src/contracts.py` | D01–D13, kiểm tra schema | `test_contracts.py` |
| F03 | `src/environments/factory.py` | get_runtime_report, make_env, inspect_env | `test_environment.py` |
| F12 | `notebook/lab2_frozenlake.ipynb` | N00–N02 | Chạy từ N00 đến N02 |

### Public API

- `make_env(config) -> Env`
- `inspect_env(env) -> EnvironmentInfo`
- `build_seed_schedule(base_seed, evaluation_episodes) -> SeedSchedule`
- `get_runtime_report() -> RuntimeReport`

### Data contracts

[Schema gốc và quy tắc lỗi](../../../plan_overview/lab/lab2/plan_overview.md#sec-04). Các trường cần đối chiếu trong lượt này được liệt kê dưới đây.

| Kiểu | Trường dữ liệu |
|---|---|
| D01 · EnvironmentInfo | `env_id`, `map_rows`, `n_states`, `n_actions`, `action_labels`, `is_slippery`, `effective_horizon`, `reward_mode` |
| D02 · SeedSchedule | `base_seed`, `train_env_seed`, `train_policy_seed`, `eval_env_seeds`, `eval_policy_seeds`, `derivation_version` |
| D03 · RunKey | `algorithm`, `decay_id`, `base_seed` |
| D04 · Transition | `state`, `action`, `reward`, `next_state`, `terminated`, `truncated` |
| D05 · UpdateTrace | `transition`, `next_action`, `old_q`, `bootstrap_value`, `target`, `td_error`, `new_q` |
| D06 · EpisodeResult | `episode`, `reward_sum`, `steps`, `terminated`, `truncated`, `outcome` |
| D07 · TrainingRow | `run_key`, `result`, `epsilon_used` |
| D08 · QDiagnostic | `episode`, `q_snapshot`, `max_abs_delta`, `visits`, `distinct_pairs` |
| D09 · TrainingResult | `run_key`, `config`, `seeds`, `q_table`, `history`, `q_diagnostics` |
| D10 · EvaluationRow | `run_key`, `eval_index`, `env_seed`, `policy_seed`, `result` |
| D11 · CurveSeries | `run_key`, `window`, `ending_episodes`, `win_rates` |
| D12 · RunSummary | `key`, `phase`, `first_episode`, `last_episode`, `episodes`, `reward_sum`, `goals`, `holes`, `timeouts`, `mean_steps` |
| D13 · RunManifest | `schema_version`, `source_revision`, `working_tree_state`, `runtime_versions`, `config`, `environment`, `seed_schedules`, `artifacts`, `run_keys`, `status` |

## 3. Environment lifecycle

Thứ tự phụ thuộc trong source là F02 → F01 → F03 khi cấu hình cần các kiểu của F02. Bắt đầu bằng kiểm tra runtime độc lập, dựng kiểu tối thiểu rồi nối factory. T01.5 kiểm tra toàn bộ schema trước khi chuyển lượt.

### T01.1 — Runtime & Dependency Specification

[B01A](../../../plan_overview/lab/lab2/plan_overview.md#T01-1) · F03 · N01 · TC24

Ghi interpreter, thư mục làm việc và phiên bản Gymnasium, NumPy, Matplotlib từ kernel rồi đối chiếu với terminal. Tách lỗi import khỏi lỗi tạo env. Nếu kernel sai, chọn lại kernel và chạy N01 từ đầu trước khi đề nghị thay dependency.

**Bằng chứng** — N01 lưu bảng tên, phiên bản, đường dẫn kernel và working directory.

### T01.2 — FrozenLake Configuration

[B01A](../../../plan_overview/lab/lab2/plan_overview.md#T01-2) · F01, F03 · N02 · TC01,04

Tạo ExperimentConfig từ các trường mục 04.1. Kiểm tra số episode và cửa sổ là số nguyên dương, loại bool. Kiểm tra danh sách seed và decay không trùng. Từ chối cấu hình lỗi trước khi tạo env. Ghi riêng giá trị yêu cầu và giới hạn bước thực tế do wrapper áp dụng.

**Bằng chứng** — H01 gồm EnvironmentInfo và ví dụ reset/step.

### T01.3 — Environment Factory & Inspection

[B01A](../../../plan_overview/lab/lab2/plan_overview.md#T01-3) · F03 · N02 · TC01

Tạo một instance mới cho từng lần gọi make_env. Đọc observation_space.n, action_space.n và mô tả bản đồ. Reset trả observation và info. Step trả năm thành phần. Sau step kết thúc phải reset trước bước tiếp. Bên tạo env đóng tài nguyên trong finally, kể cả khi inspect_env lỗi.

**Bằng chứng** — N02 trình bày hình hoặc bảng và chú thích hướng đã chọn.

### T01.4 — Seed Management & Reproducibility

[B01A](../../../plan_overview/lab/lab2/plan_overview.md#T01-4) · F01 · N01 · TC24

Từ một base_seed lập hai seed training và hai dãy seed evaluation cho môi trường và policy. Cố định thứ tự theo eval_index. Ghi derivation_version để phát hiện hai lịch cùng seed gốc nhưng khác cách sinh. Thử thay số lần rút của policy và kiểm tra dãy seed môi trường còn nguyên.

**Bằng chứng** — H01 có lịch tái lập và ví dụ hai lần tạo giống nhau.

### T01.5 — Shared Contracts & Foundation Acceptance

[B01A](../../../plan_overview/lab/lab2/plan_overview.md#T01-5) · F02 · N00–N02 · TC33

Định nghĩa F02 trước khi nối F01 và F03 với các kiểu dùng chung. Không import ngược module môi trường, policy hoặc trainer trong contracts. Dùng fixture thuần dữ liệu để tạo D04, D06 và D09 thu nhỏ. Kiểm tra trường thiếu, chỉ số ngoài miền và RunKey không khớp trong history. H01 chỉ được đóng khi import F01–F03 thành công trong môi trường chưa có F04–F11.

**Bằng chứng** — TC33 chạy độc lập và H01 chạy đến N02.

### Kiểm tra đầu ra H01

1. N02 in bản đồ theo hàng, chú thích S, F, H, G và ánh xạ state = hàng × số cột + cột. Với cấu hình 4×4 dự kiến, kiểm tra 16 hàng Q và 4 cột theo thứ tự 0 trái, 1 xuống, 2 phải, 3 lên. Xác nhận từ runtime trước khi ghi nhận. Ghi horizon hiệu lực và reward terminal.
2. Dùng env minh họa riêng, reset với các seed khác nhau và chọn cùng hướng từ S. Ghi cả hướng yêu cầu lẫn ô đến, hai cờ và reward. Mẫu nhỏ chỉ minh họa trượt. Nếu mọi mẫu trùng nhau, đối chiếu cấu hình trước khi suy luận.
3. Thực hiện seed-v1 theo mục 04.4.2. TC24 dùng chuỗi action cố định khi chưa có policy. So lịch D02 và trace trước, sau khi thêm lượt demo. Đổi số episode đánh giá chỉ được ảnh hưởng độ dài phần đánh giá.
4. TC33 tạo D08 giả có q_snapshot độc lập và D12 cho đoạn 2–4 gồm ba episode với một goal, một hole và một timeout. Kỳ vọng episodes = 3, reward_sum = 1. Từ chối sai shape, chỉ số âm và tổng outcome lệch. Không phụ thuộc trainer.

## 4. Execution cost & failure handling

Với S ô và A action, đọc bản đồ tốn O(S), kiểm tra Q mẫu O(SA). Lịch cho J lượt đánh giá cần O(J) bộ nhớ. Nếu runtime không khớp, dừng trước H01 và lưu thông tin hai interpreter.

## 5. Notebook ownership

| Section | Nội dung | Output cần đọc |
|---|---|---|
| N00 | Introduction & Objectives | Mục tiêu và phân công |
| N01 | Runtime & Dependencies | Cấu hình và kernel |
| N02 | FrozenLake Environment | Metadata, reset và step |

N00 ghi tiêu đề, mục tiêu và phân công. N01 tạo config từ F01. N02 minh họa reset/step trong khối bảo đảm đóng env. Không đọc manifest.

<a id="tests"></a>

## 6. Verification plan

Mỗi ca dưới đây là dự kiến. Ghi kết quả thực tế, lệnh tái hiện và lỗi còn mở khi triển khai.

### [TC01](../../../plan_overview/lab/lab2/plan_overview.md#TC01) · Kiểm tra factory

1. Chuẩn bị — Tạo hai env với cùng cấu hình.
2. Thực hiện — Reset cả hai và step chỉ env thứ nhất.
3. Đối chiếu — Trạng thái env thứ hai không bị thay đổi.

### [TC04](../../../plan_overview/lab/lab2/plan_overview.md#TC04) · Chặn ngân sách sai

1. Chuẩn bị — Các giá trị 0, -1, 1.5 và True.
2. Thực hiện — Tạo config cho từng giá trị.
3. Đối chiếu — Từ chối trước khi tạo môi trường.

### [TC24](../../../plan_overview/lab/lab2/plan_overview.md#TC24) · Tính độc lập của RNG

1. Chuẩn bị — Giữ nguyên seed và runtime.
2. Thực hiện — Thêm một lượt minh họa trước training bằng RNG riêng.
3. Đối chiếu — Trace với action cố định và lịch D02 không đổi.

### [TC33](../../../plan_overview/lab/lab2/plan_overview.md#TC33) · Kiểm tra contracts độc lập

1. Chuẩn bị — Chỉ dùng F01–F03, D01 có 16 state và 4 action.
2. Thực hiện — Kiểm tra transition với action 3, sau đó thử action 4 và state 16.
3. Đối chiếu — Nhận mẫu hợp lệ, từ chối từng chỉ số ngoài miền và nêu trường sai. Test không import policy, trainer hoặc runner.

<a id="accept"></a>

## 7. Acceptance & handoff

- [ ] Kiểm tra các ca trên và lưu bằng chứng theo revision. TC33 chạy khi chưa có F04–F11.
- [ ] Chạy kernel mới từ N00 đến N02, lưu output và kiểm tra diff các cell đã nhận.
- [ ] Đối chiếu README module và danh mục test với code thực tế.
- [ ] Chuyển **H01** cho **Minh** cùng phiên bản tích lũy, file thay đổi, lệnh chạy, kết quả, giới hạn và vấn đề còn mở.

**Cần chốt trước phần liên quan** — DEC02 giới hạn bước, DEC03 lịch seed, DEC07 ngân sách và phiên bản cấu hình. Xem [sổ quyết định](../../../plan_overview/lab/lab2/plan_overview.md#sec-16).

Nếu đầu vào chưa đạt, ghi ví dụ tối thiểu tái hiện lỗi và giữ nguyên mốc hiện tại. Thay đổi API dùng chung cần review lại trước khi sửa.
