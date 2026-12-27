# Lab 2 · M04 · Lạc · SARSA

- **Motivation/Background**: Thường cần hai trainer có cùng giao diện nhưng chọn target theo hai quy tắc khác nhau.
- **Purpose**: Hoàn thành B02A, C02 và bàn giao H04 cho Thường.
- **Overview Pipeline**: H03 từ Viên → Lạc → H04
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.7.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-27T16:03:16+07:00

[Danh sách năm hồ sơ](plan_detail.md) · [Nhiệm vụ](../../../plan_overview/lab/lab2/plan_overview.md#sec-09) · [Kiểm thử](#tests) · [Nghiệm thu](#accept)

**Trạng thái** — DRAFT · Chờ review Plan Detail · NOT_RUN. Người phụ trách Lạc. Người kiểm tra khi nhận Thường.

## 1. Entry criteria

- **Nguồn** — Lab2.pdf tr. 2–4. B02A, C02 theo [phân công](../../../plan_overview/lab/lab2/plan_overview.md#assignment).
- **Đầu vào duy nhất** — H03 từ Viên. Tái hiện V03 trên dữ liệu mẫu của Viên. Chỉ dùng chung F01–F05, không import Q-learning vào SARSA.
- **Hiện trạng khi lập kế hoạch** — [Khung Lab 2](../../../../../src/lab/lab_2/README.md) có README và .gitkeep. Chưa có module Python hoặc notebook thực thi. Các file dưới đây là mục tiêu dự kiến.
- **Trước khi code** — Sau khi duyệt hồ sơ, kiểm tra lại branch, HEAD, working tree và đầu vào thực tế. Lập `pre_process_lac_m04.md` theo DEC06 khi đường dẫn được chốt. Chờ duyệt pre-process.

## 2. File ownership & API

Đường dẫn module tính từ `src/lab/lab_2/`. File test nằm trong `src/lab/lab_2/__tests__/`.

| ID | Module dự kiến | Phạm vi | Test |
|---|---|---|---|
| F07 | `src/algorithms/sarsa.py` | train_sarsa | `test_sarsa.py` |
| F12 | `notebook/lab2_frozenlake.ipynb` | N08–N09 | Chạy từ N00 đến N09 |

### Public API

- `train_sarsa(env, config, seeds) -> TrainingResult`

### Data contracts

[Schema gốc và quy tắc lỗi](../../../plan_overview/lab/lab2/plan_overview.md#sec-04). Các trường cần đối chiếu trong lượt này được liệt kê dưới đây.

| Kiểu | Trường dữ liệu |
|---|---|
| D02 · SeedSchedule | `base_seed`, `train_env_seed`, `train_policy_seed`, `eval_env_seeds`, `eval_policy_seeds`, `derivation_version` |
| D03 · RunKey | `algorithm`, `decay_id`, `base_seed` |
| D04 · Transition | `state`, `action`, `reward`, `next_state`, `terminated`, `truncated` |
| D05 · UpdateTrace | `transition`, `next_action`, `old_q`, `bootstrap_value`, `target`, `td_error`, `new_q` |
| D06 · EpisodeResult | `episode`, `reward_sum`, `steps`, `terminated`, `truncated`, `outcome` |
| D07 · TrainingRow | `run_key`, `result`, `epsilon_used` |
| D08 · QDiagnostic | `episode`, `q_snapshot`, `max_abs_delta`, `visits`, `distinct_pairs` |
| D09 · TrainingResult | `run_key`, `config`, `seeds`, `q_table`, `history`, `q_diagnostics` |

## 3. On-policy TD control

Fixture V04 dùng cùng hàng [0.1, 0.2, 0.8, 0.3], α = 0.5, γ = 0.9, r = 0 và Q cũ = 0.2. Với a′ = 1, Y = 0.18, δ = −0.02 và Q mới = 0.19. Đặt lại Q trước khi thử a′ = 2 để nhận 0.46.

### T04.1 — On-policy Control

[B02A](../../../plan_overview/lab/lab2/plan_overview.md#T04-1) · F07 · N08 · TC14–15

Đọc H03 để lấy cấu hình và dạng D09. Tạo Q mới bằng init_q, tuyệt đối không tiếp tục học từ Q của Viên. Đặt behavior policy ε-greedy làm policy cung cấp cả action thực thi và action trong target.

**Bằng chứng** — Xác định đúng action tạo target.

### T04.2 — On-policy TD Target

[B02A](../../../plan_overview/lab/lab2/plan_overview.md#T04-2) · F07 · N08 · TC14–15

Khi chưa terminated, lấy a′ đúng một lần rồi tính Y = r + γ Q[s′,a′]. Ghi Q[s,a] = old_q + α(Y − old_q). Khi terminated, Y = r và next_action trong D05 là None. So hai bản Q độc lập cho hai lựa chọn a′.

**Bằng chứng** — V04 cho hai Q mới 0.19 và 0.46.

### T04.3 — State-Action Transition Lifecycle

[B02A](../../../plan_overview/lab/lab2/plan_overview.md#T04-3) · F07 · N08 · TC17

Sau reset lấy a đầu tiên. Mỗi lần step tạo D04, giữ s và a cũ đến khi ghi xong Q. Tính a′ trên hàng chưa bị sửa kể cả khi s′ = s. Nếu tiếp tục, gán đồng thời (s,a) ← (s′,a′).

**Bằng chứng** — N08 mô tả vai trò của từng phần tử S, A, R, S′, A′.

### T04.4 — Next-action Selection & Reuse

[B02A](../../../plan_overview/lab/lab2/plan_overview.md#T04-4) · F07 · N09 · TC16

Dùng RNG giả tạo chuỗi action 3, 1, 2. Nếu bước đầu thực thi 3 và target dùng 1 thì bước thứ hai phải thực thi 1. So action chuyển vào step với next_action của trace trước. Đếm số lần gọi policy, tách khỏi số lần RNG rút bên trong.

**Bằng chứng** — H04 chứng minh a′ và action ở bước sau trùng nhau.

### T04.5 — Training Algorithm

[B02A](../../../plan_overview/lab/lab2/plan_overview.md#T04-5) · F07 · N09 · TC25

Khởi tạo Q và RNG theo RunKey. Chọn action đầu bên trong mỗi episode. Sau vòng bước, lưu D07 với ε vừa dùng, ghi D08 theo mốc rồi giảm ε. Kiểm tra độ dài history và RunKey trong D09 bằng cùng quy tắc như H03.

**Bằng chứng** — N09 hiển thị Q cuối, history và diễn giải riêng.

### T04.6 — Terminal & Truncation Handling

[B02A](../../../plan_overview/lab/lab2/plan_overview.md#T04-6) · F07 · N09 · TC18–20

Với DEC02 bật và T bước kết thúc tự nhiên, có T lần chọn action. Timeout thuần cần T+1 lần chọn để tính bootstrap cuối, nhưng chỉ T lần step. Khi cả hai cờ bật, dùng T lần chọn. Bắt đầu episode sau bằng action mới.

**Bằng chứng** — Trace mô tả cả số action chọn và số step thật.

### T04.7 — Behavioral Analysis & C02

[C02](../../../plan_overview/lab/lab2/plan_overview.md#T04-7) · F12 · MD09 · TC14–16

MD09 so V04 với V03 khi a′ thấp hơn cực đại và khi a′ bằng cực đại. Nêu khả năng giá trị học phản ánh chi phí khám phá. Để kết luận về mức an toàn cho phần đánh giá có đủ dữ liệu tại N13.

**Bằng chứng** — MD09 nêu hệ quả đối với chiến lược học và ví dụ số.

### Kiểm chứng N09 và C02

- Ghi trace D05 hai bước. Với TC16, policy giả cấp 0, 2, 1. Bước đầu thực thi 0, chọn 2 trước khi ghi Q. Bước sau thực thi 2 rồi kết thúc tự nhiên. Action 1 phải còn nguyên trong hàng đợi. Thử lại với self-loop để phát hiện chọn a′ sau khi sửa Q.
- TC18–20 kiểm tra cả hai cờ cùng bật cho đích và hố. Nếu timeout thuần và tắt bootstrap, dùng r, không lấy a′, V04 cho 0.1. Nếu bật, chọn thêm đúng một lần nhưng không step. TC25 thử mốc 2, 4, 5 khi E = 5 và khoảng 2, đối chiếu q_snapshot với visits.
- C02 đặt hai phép cập nhật cạnh nhau, cùng Q cũ, r, γ và α. Q-learning dùng max, SARSA dùng Q của a′ theo hành vi. Nêu trường hợp bằng nhau khi a′ cực đại và khi terminal. Với ε dương, hành động khám phá có thể kéo giảm target SARSA, ảnh hưởng lựa chọn đường đi. N13 kiểm tra bằng tỷ lệ hố, goal và timeout.
- Đối chiếu bảy bước SARSA trang 3. H04 bàn giao bước 1–6 cùng D09 mới. Bước 7 do Thường thực hiện qua F08 trên Q đóng băng.

## 4. Execution cost & failure handling

Với T bước, A action, J timeout thuần và K mốc, thời gian O((T+J)A + KSA). Lưu Q, visits, E dòng và K snapshot tốn O(SA + E + KSA). Nếu V04 đúng nhưng TC16 sai, kiểm tra chuỗi gọi policy trước khi sửa công thức.

## 5. Notebook ownership

| Section | Nội dung | Output cần đọc |
|---|---|---|
| N08 | SARSA Theory | Target V04 |
| N09 | SARSA Training & C02 | Trace và kết quả riêng |

N08 so cùng transition với N06. N09 gọi train_sarsa trên env mới, ghi trace và phân tích kết quả riêng mà không đọc manifest.

<a id="tests"></a>

## 6. Verification plan

Mỗi ca dưới đây là dự kiến. Ghi kết quả thực tế, lệnh tái hiện và lỗi còn mở khi triển khai.

### [TC14](../../../plan_overview/lab/lab2/plan_overview.md#TC14) · Action khám phá

1. Chuẩn bị — Bộ V04 với a′ = 1.
2. Thực hiện — Tính TD và ghi trace.
3. Đối chiếu — Target 0.18, error −0.02, Q mới 0.19.

### [TC15](../../../plan_overview/lab/lab2/plan_overview.md#TC15) · Action cực đại

1. Chuẩn bị — Cùng dữ liệu ban đầu với a′ = 2.
2. Thực hiện — So với V03.
3. Đối chiếu — Target 0.72, Q mới 0.46.

### [TC16](../../../plan_overview/lab/lab2/plan_overview.md#TC16) · Không chọn lại a′

1. Chuẩn bị — Policy giả lần lượt trả 0, 2, 1. Env kết thúc ở step 2.
2. Thực hiện — Ghi action thực thi.
3. Đối chiếu — Hai action là 0 và 2, policy được gọi đúng hai lần.

### [TC17](../../../plan_overview/lab/lab2/plan_overview.md#TC17) · Action mới sau reset

1. Chuẩn bị — Hai episode đều kết thúc ở bước đầu.
2. Thực hiện — Cấp hai action khác nhau theo thứ tự.
3. Đối chiếu — Mỗi episode dùng action đầu của chính nó.

### [TC18](../../../plan_overview/lab/lab2/plan_overview.md#TC18) · Đến đích

1. Chuẩn bị — Q cũ 0.2, α = 0.5, r = 1, terminated.
2. Thực hiện — Cho hàng kế tiếp có Q rất lớn.
3. Đối chiếu — Cả hai cập nhật thành 0.6.

### [TC19](../../../plan_overview/lab/lab2/plan_overview.md#TC19) · Rơi xuống hố

1. Chuẩn bị — Giống ca đích nhưng r = 0.
2. Thực hiện — Cập nhật terminal.
3. Đối chiếu — Q mới bằng 0.1, outcome hole.

### [TC20](../../../plan_overview/lab/lab2/plan_overview.md#TC20) · Chỉ hết giờ

1. Chuẩn bị — V03 và V04 với truncated bật, terminated tắt.
2. Thực hiện — Dùng quy tắc bootstrap đề xuất.
3. Đối chiếu — 0.46 và 0.19, không có step kế tiếp.

### [TC25](../../../plan_overview/lab/lab2/plan_overview.md#TC25) · Khởi tạo lại từ đầu

1. Chuẩn bị — Hai lượt cùng config, seed và runtime.
2. Thực hiện — Tạo mới Q và env cho từng lượt.
3. Đối chiếu — So Q, outcome và history, loại thời gian đo khỏi so sánh.

<a id="accept"></a>

## 7. Acceptance & handoff

- [ ] Kiểm tra các ca trên và lưu bằng chứng theo revision. Tái hiện V04 và đối chiếu số lần chọn action với số bước.
- [ ] Chạy kernel mới từ N00 đến N09, lưu output và kiểm tra diff các cell đã nhận.
- [ ] Đối chiếu README module và danh mục test với code thực tế.
- [ ] Chuyển **H04** cho **Thường** cùng phiên bản tích lũy, file thay đổi, lệnh chạy, kết quả, giới hạn và vấn đề còn mở.

**Cần chốt trước phần liên quan** — DEC01 hòa điểm, DEC02 xử lý timeout và DEC07 ngân sách. Xem [sổ quyết định](../../../plan_overview/lab/lab2/plan_overview.md#sec-16).

Nếu đầu vào chưa đạt, ghi ví dụ tối thiểu tái hiện lỗi và giữ nguyên mốc hiện tại. Thay đổi API dùng chung cần review lại trước khi sửa.
