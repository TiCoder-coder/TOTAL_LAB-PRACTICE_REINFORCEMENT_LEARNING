# Lab 2 · M03 · Viên · Q-learning

- **Motivation/Background**: Lạc cần một kết quả tham chiếu để đối chiếu phép tính TD.
- **Purpose**: Hoàn thành B01C, C01 và bàn giao H03 cho Lạc.
- **Overview Pipeline**: H02 từ Minh → Viên → H03
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.7.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-27T16:03:16+07:00

[Danh sách năm hồ sơ](plan_detail.md) · [Nhiệm vụ](../../../plan_overview/lab/lab2/plan_overview.md#sec-08) · [Kiểm thử](#tests) · [Nghiệm thu](#accept)

**Trạng thái** — DRAFT · Chờ review Plan Detail · NOT_RUN. Người phụ trách Viên. Người kiểm tra khi nhận Lạc.

## 1. Entry criteria

- **Nguồn** — Lab2.pdf tr. 1–2 và 4. B01C, C01 theo [phân công](../../../plan_overview/lab/lab2/plan_overview.md#assignment).
- **Đầu vào duy nhất** — H02 từ Minh. Kiểm tra hai biên ε và history mẫu. Nếu hai lần init_q dùng chung vùng nhớ, giữ H02 để xử lý.
- **Hiện trạng khi lập kế hoạch** — [Khung Lab 2](../../../../../src/lab/lab_2/README.md) có README và .gitkeep. Chưa có module Python hoặc notebook thực thi. Các file dưới đây là mục tiêu dự kiến.
- **Trước khi code** — Sau khi duyệt hồ sơ, kiểm tra lại branch, HEAD, working tree và đầu vào thực tế. Lập `pre_process_vien_m03.md` theo DEC06 khi đường dẫn được chốt. Chờ duyệt pre-process.

## 2. File ownership & API

Đường dẫn module tính từ `src/lab/lab_2/`. File test nằm trong `src/lab/lab_2/__tests__/`.

| ID | Module dự kiến | Phạm vi | Test |
|---|---|---|---|
| F06 | `src/algorithms/q_learning.py` | train_q_learning | `test_q_learning.py` |
| F12 | `notebook/lab2_frozenlake.ipynb` | N06–N07 | Chạy từ N00 đến N07 |

### Public API

- `train_q_learning(env, config, seeds) -> TrainingResult`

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

## 3. Off-policy TD control

Fixture V03 dùng α = 0.5, γ = 0.9, r = 0, Q cũ = 0.2 và hàng kế tiếp [0.1, 0.2, 0.8, 0.3]. Kết quả chuẩn là Y = 0.72, δ = 0.52, Q mới = 0.46. Các số này chỉ dùng kiểm chứng.

### T03.1 — Off-policy Control

[B01C](../../../plan_overview/lab/lab2/plan_overview.md#T03-1) · F06 · N06 · TC10

Tách hành động thực thi do choose_action chọn khỏi giá trị bootstrap. Với cùng transition, thay action dự kiến ở state sau phải giữ nguyên target. Lưu hàng Q trước cập nhật để có thể giải thích phép tính trong N06.

**Bằng chứng** — N06 giải thích policy tạo trải nghiệm và policy mục tiêu.

### T03.2 — Bellman Optimality Target

[B01C](../../../plan_overview/lab/lab2/plan_overview.md#T03-2) · F06 · N06 · TC10–13

Nếu terminated, Y = r. Các trường hợp còn lại dùng Y = r + γ max_b Q[s′,b]. Chỉ đọc hàng s′. Đặt cực đại rất lớn ở một state khác để phát hiện phép max sai trục.

**Bằng chứng** — V03 cho target 0.72 độc lập với action khám phá.

### T03.3 — Temporal Difference Error

[B01C](../../../plan_overview/lab/lab2/plan_overview.md#T03-3) · F06 · N06 · TC10–13

Tính δ = Y − old_q trước khi sửa bảng. Giữ dấu của sai số. Thử thêm transition r = 0 kết thúc tại hố với old_q = 0.2. δ phải bằng −0.2. Dùng trị tuyệt đối ở bước này sẽ làm tăng sai giá trị của action dẫn tới hố.

**Bằng chứng** — δ = 0.52 với V03.

### T03.4 — Q-value Update

[B01C](../../../plan_overview/lab/lab2/plan_overview.md#T03-4) · F06 · N06 · TC10–13

Ghi Q[s,a] = old_q + αδ đúng một lần. Với self-loop, tính Y trên hàng chưa sửa. So snapshot trước và sau theo mặt nạ loại ô (s,a). Nếu một ô khác đổi, kiểm tra lỗi chỉ mục hoặc cập nhật cả hàng bằng broadcasting.

**Bằng chứng** — Chỉ ô đích đổi thành 0.46 với V03.

### T03.5 — Training Algorithm

[B01C](../../../plan_overview/lab/lab2/plan_overview.md#T03-5) · F06 · N07 · TC25

Khởi tạo Q, visits và RNG một lần cho RunKey. Reset env ở đầu episode. Trong vòng bước, chọn a, gọi step, tính target, ghi Q và tăng bộ đếm. Khi dừng, ghi D07 và cập nhật ε. Trả D09 sau episode cuối. Bên gọi đóng env.

**Bằng chứng** — H03 có TrainingResult từ lượt ngắn kết thúc hợp lệ.

### T03.6 — Terminal & Truncation Handling

[B01C](../../../plan_overview/lab/lab2/plan_overview.md#T03-6) · F06 · N07 · TC18–20

Thử bốn tổ hợp cờ kết thúc. Cả hai cờ bật thì terminated quyết định target. Nếu chỉ truncated, đọc max ở state cuối để bootstrap nhưng kết thúc vòng bước ngay. Không dùng observation của reset kế tiếp làm s′.

**Bằng chứng** — V05 ghi target thực tế cho cả bốn trường hợp.

### T03.7 — Convergence Diagnostics

[B01C](../../../plan_overview/lab/lab2/plan_overview.md#T03-7) · F06 · N07 · TC25

Tại mỗi mốc, so bảng hiện tại với bản sao ở mốc trước bằng max độ lệch tuyệt đối. Ghi số cặp đã thăm và snapshot visits độc lập. Nếu reward và độ lệch đều bằng 0, kiểm tra số lượt tới đích trước khi diễn giải mức ổn định.

**Bằng chứng** — N07 có bảng theo mốc và nhận xét trên từng seed.

### T03.8 — Off-policy Interpretation & C01

[C01](../../../plan_overview/lab/lab2/plan_overview.md#T03-8) · F12 · MD07 · TC10–13

MD07 dùng V03 và một transition của lượt minh họa để giải thích off-policy. Ghi seed, decay và ngân sách của ví dụ. Nếu chưa quan sát được phần thưởng, ghi rõ giới hạn và dùng fixture cho phép tính tay, tách biệt với kết quả học.

**Bằng chứng** — MD07 gồm công thức, phép thay số và lý do off-policy.

### Kiểm chứng N07 và C01

- Dựng D03 theo mục 04.4.2 từ cấu hình một decay và D02. Dùng hàm cập nhật của trainer để lấy D05 cho V03. Ghi state, action đã chọn, ô thực tế đến, old_q, bootstrap_value, target, td_error và new_q. Khi bị trượt vẫn ghi đúng cột đã chọn.
- TC18–20 thử thêm goal và hole có cả hai cờ bật. Với timeout thuần khi tắt bootstrap, V03 cho 0.1. Dừng sau bước đó trong cả hai chế độ. TC25 thử E = 5, khoảng 2, đối chiếu mốc 2, 4, 5 bằng bản sao Q và visits.
- C01 nối chuỗi reset → chọn ε-greedy → step → cập nhật → giảm ε cuối episode. Khi a′ thực tế có Q = 0.2 nhưng max = 0.8, target vẫn dùng 0.8 cho phần tương lai trước chiết khấu. Đây là lý do off-policy.
- Dùng D08 vẽ tập hướng greedy cho mỗi ô hợp lệ, đánh dấu ô chưa thăm. Báo K10, K11 và tỷ lệ thắng đầu/cuối nếu đủ ngân sách demo. Thường dùng [cùng phép đo](../../../plan_overview/lab/lab2/plan_overview.md#evidence-b1) trên lưới chính thức. Không suy ra tối ưu từ một đường thắng.

## 4. Execution cost & failure handling

Với T bước toàn lượt, A action, K mốc và S state, thời gian O(TA + KSA). Q và visits tốn O(SA), lưu E dòng và K snapshot tốn O(E + KSA). Nếu V03 sai, kiểm tra target trước δ rồi mới kiểm tra phép ghi.

## 5. Notebook ownership

| Section | Nội dung | Output cần đọc |
|---|---|---|
| N06 | Q-learning Theory | Target V03 |
| N07 | Q-learning Training & C01 | Kết quả riêng và giải thích off-policy |

N06 tính tay, N07 gọi train_q_learning trên một cấu hình một decay. Ghi bảng Q, lịch sử và số cặp đã thăm. Không import F08–F11.

<a id="tests"></a>

## 6. Verification plan

Mỗi ca dưới đây là dự kiến. Ghi kết quả thực tế, lệnh tái hiện và lỗi còn mở khi triển khai.

### [TC10](../../../plan_overview/lab/lab2/plan_overview.md#TC10) · Cập nhật chuẩn

1. Chuẩn bị — Dữ liệu V03 ở đầu mục.
2. Thực hiện — Tính target, TD error, giá trị mới.
3. Đối chiếu — 0.72, 0.52, 0.46 trong dung sai đã chọn.

### [TC11](../../../plan_overview/lab/lab2/plan_overview.md#TC11) · Sai trục max

1. Chuẩn bị — Thêm hàng không liên quan có Q bằng 100.
2. Thực hiện — Lặp lại V03.
3. Đối chiếu — Q mới vẫn bằng 0.46.

### [TC12](../../../plan_overview/lab/lab2/plan_overview.md#TC12) · Self-loop

1. Chuẩn bị — s′ = s, Q[s,a] = max hàng = 0.8, α = 0.5, γ = 0.9, r = 0.
2. Thực hiện — Cập nhật một bước.
3. Đối chiếu — Q mới bằng 0.76.

### [TC13](../../../plan_overview/lab/lab2/plan_overview.md#TC13) · Không dùng giá trị tương lai

1. Chuẩn bị — γ = 0, Q cũ = 0.2, α = 0.5, r = 0.
2. Thực hiện — Lặp lại với hai hàng Q kế tiếp khác nhau.
3. Đối chiếu — Cả hai cho 0.1.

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

- [ ] Kiểm tra các ca trên và lưu bằng chứng theo revision. Tái hiện V03 và kiểm tra Q không reset giữa các episode.
- [ ] Chạy kernel mới từ N00 đến N07, lưu output và kiểm tra diff các cell đã nhận.
- [ ] Đối chiếu README module và danh mục test với code thực tế.
- [ ] Chuyển **H03** cho **Lạc** cùng phiên bản tích lũy, file thay đổi, lệnh chạy, kết quả, giới hạn và vấn đề còn mở.

**Cần chốt trước phần liên quan** — DEC02 xử lý timeout và DEC07 ngân sách học. Xem [sổ quyết định](../../../plan_overview/lab/lab2/plan_overview.md#sec-16).

Nếu đầu vào chưa đạt, ghi ví dụ tối thiểu tái hiện lỗi và giữ nguyên mốc hiện tại. Thay đổi API dùng chung cần review lại trước khi sửa.
