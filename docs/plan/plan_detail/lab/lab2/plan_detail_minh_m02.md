# Lab 2 · M02 · Minh · Q-table & Exploration

- **Motivation/Background**: Hai trainer cần cùng quy tắc lựa chọn action và cùng định dạng history.
- **Purpose**: Hoàn thành B01B, C03 và bàn giao H02 cho Viên.
- **Overview Pipeline**: H01 từ Nhật → Minh → H02
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.7.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-27T16:03:16+07:00

[Danh sách năm hồ sơ](plan_detail.md) · [Nhiệm vụ](../../../plan_overview/lab/lab2/plan_overview.md#sec-07) · [Kiểm thử](#tests) · [Nghiệm thu](#accept)

**Trạng thái** — DRAFT · Chờ review Plan Detail · NOT_RUN. Người phụ trách Minh. Người kiểm tra khi nhận Viên.

## 1. Entry criteria

- **Nguồn** — Lab2.pdf tr. 1–2 và 4. B01B, C03 theo [phân công](../../../plan_overview/lab/lab2/plan_overview.md#assignment).
- **Đầu vào duy nhất** — H01 từ Nhật. Tái hiện reset/step, kiểm tra S, A và lịch seed trước khi cấp phát Q.
- **Hiện trạng khi lập kế hoạch** — [Khung Lab 2](../../../../../src/lab/lab_2/README.md) có README và .gitkeep. Chưa có module Python hoặc notebook thực thi. Các file dưới đây là mục tiêu dự kiến.
- **Trước khi code** — Sau khi duyệt hồ sơ, kiểm tra lại branch, HEAD, working tree và đầu vào thực tế. Lập `pre_process_minh_m02.md` theo DEC06 khi đường dẫn được chốt. Chờ duyệt pre-process.

## 2. File ownership & API

Đường dẫn module tính từ `src/lab/lab_2/`. File test nằm trong `src/lab/lab_2/__tests__/`.

| ID | Module dự kiến | Phạm vi | Test |
|---|---|---|---|
| F04 | `src/policies/epsilon_greedy.py` | init_q, choose_action, next_epsilon | `test_policy.py` |
| F05 | `src/experiments/history.py` | summarize, kiểm tra TrainingRow | `test_history.py` |
| F12 | `notebook/lab2_frozenlake.ipynb` | N03–N05 | Chạy từ N00 đến N05 |

### Public API

- `init_q(n_states, n_actions) -> QTable`
- `choose_action(q, state, epsilon, rng) -> int`
- `next_epsilon(epsilon, decay, floor) -> float`
- `summarize(history, window) -> CurveSeries`

### Data contracts

[Schema gốc và quy tắc lỗi](../../../plan_overview/lab/lab2/plan_overview.md#sec-04). Các trường cần đối chiếu trong lượt này được liệt kê dưới đây.

| Kiểu | Trường dữ liệu |
|---|---|
| D01 · EnvironmentInfo | `env_id`, `map_rows`, `n_states`, `n_actions`, `action_labels`, `is_slippery`, `effective_horizon`, `reward_mode` |
| D03 · RunKey | `algorithm`, `decay_id`, `base_seed` |
| D06 · EpisodeResult | `episode`, `reward_sum`, `steps`, `terminated`, `truncated`, `outcome` |
| D07 · TrainingRow | `run_key`, `result`, `epsilon_used` |
| D11 · CurveSeries | `run_key`, `window`, `ending_episodes`, `win_rates` |

## 3. Policy & history

Dùng RNG được truyền vào. Policy không gọi env.step. Hàm tổng hợp chỉ đọc dữ liệu đã kết thúc. Mọi ví dụ ở N03–N05 chạy được khi chưa có trainer.

### T02.1 — Q-table Data Structure

[B01B](../../../plan_overview/lab/lab2/plan_overview.md#T02-1) · F04 · N03 · TC02–03

Lấy S và A từ D01. Tạo ma trận số thực mới cho mỗi lần init_q. Kiểm tra số chiều, giá trị ban đầu và khả năng ghi. Gán Q[14,2] ở bảng thứ nhất rồi quan sát cùng vị trí ở bảng thứ hai. Chỉ dùng chỉ số ví dụ này cho bản đồ 4×4.

**Bằng chứng** — N03 cho thấy shape, dtype và hàng mẫu trước khi học.

### T02.2 — ε-greedy Distribution

[B01B](../../../plan_overview/lab/lab2/plan_overview.md#T02-2) · F04 · N04 · TC08–09

Gọi G là tập chỉ số đạt max trong hàng hiện tại. Mỗi action nhận ε/A từ nhánh khám phá. Action thuộc G nhận thêm (1−ε)/|G|. Với ε = 0.2, A = 4 và cực đại duy nhất, phân phối có một giá trị 0.85 và ba giá trị 0.05. Kiểm tra tổng trước khi thử RNG.

**Bằng chứng** — Tổng xác suất bằng 1.

### T02.3 — Action Selection Algorithm

[B01B](../../../plan_overview/lab/lab2/plan_overview.md#T02-3) · F04 · N04 · TC05,08–09

Kiểm tra ε hữu hạn trong [0,1], state trong miền và hàng Q hữu hạn. Lấy u từ RNG do bên gọi cấp. Nếu u < ε, lấy đều trên toàn bộ action, kể cả action tốt nhất. Ngược lại lấy đều trong G. Trả chỉ số nguyên, giữ nguyên hàng Q.

**Bằng chứng** — N04 mô tả một nhánh khám phá và một nhánh khai thác.

### T02.4 — Tie-breaking Strategy

[B01B](../../../plan_overview/lab/lab2/plan_overview.md#T02-4) · F04 · N04 · TC09

Dùng hàng [0,1,1,0] và ép RNG chọn lần lượt hai vị trí trong G. Với ε = 0, kết quả phải lần lượt là 1 và 2. Nếu trả 0 và 1, kiểm tra việc chuyển vị trí trong danh sách ứng viên về chỉ số action thật. Nếu mọi Q bằng nhau, mọi action đều có cơ hội được chọn.

**Bằng chứng** — Chọn được cả hai cực đại.

### T02.5 — Epsilon Decay Schedule & C03

[B01B,C03](../../../plan_overview/lab/lab2/plan_overview.md#T02-5) · F04, F12 · N05 · TC06–09

Đánh số episode từ 1. Tính ε(e) = max(floor, ε₁ × d^(e−1)). Dùng ε(e) đến hết episode, kể cả a′ ở bước timeout. Chỉ sau khi lưu history mới trả ε(e+1). N05 đối chiếu d = 0.999 và 0.9999. C03 giải thích vì sao giảm nhanh có thể khóa sớm một lựa chọn chưa tốt.

**Bằng chứng** — H02 có bảng ε tại episode 1, 2 và mốc chạm sàn. MD05 mô tả trường hợp ε quá cao và quá thấp.

### T02.6 — Training History Contract

[B01B](../../../plan_overview/lab/lab2/plan_overview.md#T02-6) · F05 · N05 · TC27

Mỗi D07 gắn một D06 và epsilon_used với đúng RunKey. Chấp nhận episode timeout như một dòng hoàn chỉnh. Từ chối episode trùng, thiếu hoặc trộn seed. Giữ nguyên thứ tự đầu vào khi báo lỗi để người viết trainer tìm được dòng sai.

**Bằng chứng** — H02 có fixture history hợp lệ và trường hợp thiếu dòng.

### T02.7 — Statistical Aggregation

[B01B](../../../plan_overview/lab/lab2/plan_overview.md#T02-7) · F05 · N05 · TC26–27

Chuyển outcome thành chỉ báo về đích, cộng cửa sổ đầu rồi trừ phần tử rời cửa sổ và cộng phần tử mới. Với W = 2 và [0,1,1,0], trả mốc [2,3,4] và giá trị [0.5,1,0.5]. Kiểm tra W = 1, W = E và từ chối W > E. Không nối hai seed trước khi tính.

**Bằng chứng** — N05 nhận đúng E − W + 1 điểm cho mỗi đường theo seed.

### Bảng kiểm N04–N05 và C03

| Tình huống | Kỳ vọng độc lập |
|---|---|
| Q toàn 0, ε bất kỳ | Bốn xác suất đều 0.25 nếu DEC01 dùng uniform_max |
| Hàng [0,1,1,0], ε = 0.2 | [0.05, 0.45, 0.45, 0.05]. TC09 ép chọn từng cực đại khi ε = 0 |
| ε đầu 1, sàn 0.05 | Với d = 0.999, episode 2.995 còn khoảng 0.050012 và 2.996 dùng 0.05. Với d = 0.9999, episode 20.000 dùng khoảng 0.135335 |

C03 giải thích ε lớn kéo dài khiến agent tiếp tục chọn hướng kém dù Q đã phân biệt được. ε quá nhỏ sớm có thể khiến agent ít thử đường khác khi reward thưa. Cả hai dùng ε cho hành vi, SARSA còn dùng a′ lấy mẫu trong target. Khi ε = 0 vẫn có thể hòa điểm và trượt. N05 minh họa bằng xác suất và lịch, N12 mới dùng số liệu học.

TC27 từ chối thứ tự 2,1,3. F05 kiểm tra tính liên tục từ 1, bên có ngân sách E kiểm tra cả episode cuối. Phân biệt đoạn ngắn hợp lệ với lượt chính thức bị thiếu dữ liệu.

## 4. Execution cost & failure handling

Khởi tạo Q tốn O(SA). Chọn action tốn O(A) để tìm đủ cực đại. Với E episode, rolling sum tốn O(E) thời gian và lưu E − W + 1 điểm. Nếu history thiếu dòng, trả lỗi kèm RunKey thay vì nội suy.

## 5. Notebook ownership

| Section | Nội dung | Output cần đọc |
|---|---|---|
| N03 | Q-table Initialization | Q toàn 0 |
| N04 | ε-greedy Policy | Ví dụ chọn action |
| N05 | Epsilon Decay & C03 | Hai lịch ε và history mẫu |

Dùng Q và history mẫu. N05 phân biệt xác suất lý thuyết với tỷ lệ thắng thực nghiệm ở N12.

<a id="tests"></a>

## 6. Verification plan

Mỗi ca dưới đây là dự kiến. Ghi kết quả thực tế, lệnh tái hiện và lỗi còn mở khi triển khai.

### [TC02](../../../plan_overview/lab/lab2/plan_overview.md#TC02) · Tách Q giữa các lần chạy

1. Chuẩn bị — Hai lần init_q(16,4).
2. Thực hiện — Gán Q thứ nhất tại [14,2] bằng 1.
3. Đối chiếu — Bảng thứ hai vẫn toàn 0.

### [TC03](../../../plan_overview/lab/lab2/plan_overview.md#TC03) · Kích thước theo metadata

1. Chuẩn bị — Dùng fixture 64 state và 4 action.
2. Thực hiện — Khởi tạo bảng rồi truy cập hàng 63.
3. Đối chiếu — Shape là (64,4), không gắn cứng 16.

### [TC05](../../../plan_overview/lab/lab2/plan_overview.md#TC05) · Chặn ε sai

1. Chuẩn bị — ε lần lượt là -0.01, 1.01 và NaN.
2. Thực hiện — Gọi hàm chọn action.
3. Đối chiếu — Báo rõ ε không hợp lệ, không trả action.

### [TC06](../../../plan_overview/lab/lab2/plan_overview.md#TC06) · Kiểm tra decay

1. Chuẩn bị — d lần lượt bằng 0, -1, 1.1 và 1.
2. Thực hiện — Tính ε kế tiếp.
3. Đối chiếu — Ba trường hợp đầu lỗi, d = 1 giữ nguyên ε hợp lệ.

### [TC07](../../../plan_overview/lab/lab2/plan_overview.md#TC07) · Chạm sàn

1. Chuẩn bị — ε = 0.051, d = 0.9, floor = 0.05.
2. Thực hiện — Giảm hai lần.
3. Đối chiếu — Cả hai lần trả 0.05.

### [TC08](../../../plan_overview/lab/lab2/plan_overview.md#TC08) · Phân nhánh ε

1. Chuẩn bị — Hàng có cực đại ở action 2 và RNG giả cho action ngẫu nhiên 0.
2. Thực hiện — Dùng ε = 0 rồi ε = 1.
3. Đối chiếu — Lần đầu chọn 2, lần sau chọn 0.

### [TC09](../../../plan_overview/lab/lab2/plan_overview.md#TC09) · Hòa điểm

1. Chuẩn bị — Hàng [0, 1, 1, 0], ε = 0.
2. Thực hiện — Điều khiển RNG lấy lần lượt hai cực đại.
3. Đối chiếu — Chọn lần lượt 1 rồi 2, không chọn 0 hay 3.

### [TC26](../../../plan_overview/lab/lab2/plan_overview.md#TC26) · Cửa sổ tối thiểu

1. Chuẩn bị — Dãy [0,1,1] với W = 1 rồi W = 3.
2. Thực hiện — Tính rolling mean.
3. Đối chiếu — Dãy gốc và một điểm 2/3 tại episode 3.

### [TC27](../../../plan_overview/lab/lab2/plan_overview.md#TC27) · History lỗi

1. Chuẩn bị — Episode 1,2,4 hoặc 1,2,2.
2. Thực hiện — Gọi summarize.
3. Đối chiếu — Chỉ ra khóa và vị trí thiếu hoặc trùng.

<a id="accept"></a>

## 7. Acceptance & handoff

- [ ] Kiểm tra các ca trên và lưu bằng chứng theo revision. Kiểm tra W = E và W > E trên dữ liệu mẫu.
- [ ] Chạy kernel mới từ N00 đến N05, lưu output và kiểm tra diff các cell đã nhận.
- [ ] Đối chiếu README module và danh mục test với code thực tế.
- [ ] Chuyển **H02** cho **Viên** cùng phiên bản tích lũy, file thay đổi, lệnh chạy, kết quả, giới hạn và vấn đề còn mở.

**Cần chốt trước phần liên quan** — DEC01 hòa điểm và DEC04 cửa sổ thống kê. Xem [sổ quyết định](../../../plan_overview/lab/lab2/plan_overview.md#sec-16).

Nếu đầu vào chưa đạt, ghi ví dụ tối thiểu tái hiện lỗi và giữ nguyên mốc hiện tại. Thay đổi API dùng chung cần review lại trước khi sửa.
