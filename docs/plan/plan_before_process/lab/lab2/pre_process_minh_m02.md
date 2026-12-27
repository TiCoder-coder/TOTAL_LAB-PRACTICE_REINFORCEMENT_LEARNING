# LAB 2 — PRE-PROCESS PLAN FOR MINH M02 (Q-TABLE & EXPLORATION)

- **Motivation/Background**: Hai trainer Q-learning và SARSA cần cùng quy tắc ε-greedy, cùng định dạng training history và cùng cách tính đường tỉ lệ thắng trước khi bước vào training.
- **Purpose**: Ghi lại hiện trạng H01, phạm vi ghi file, bất biến cần bảo vệ và kế hoạch kiểm chứng để owner duyệt trước khi triển khai M02.
- **Overview Pipeline**: Đọc Lab2.pdf Bài 1 + plan M02 → đối chiếu output H01 từ Nhật → kiểm tra runtime `.venv` và test H01 → lập kế hoạch này chờ owner phê duyệt.
- **Detailed Plan**: §1 Thông tin tài liệu; §2 Hiện trạng cơ sở (H01); §3 Môi trường runtime; §4 Quyết định đã chốt và cần chốt; §5 Danh sách file được phép ghi; §6 Invariant; §7 Thứ tự triển khai dự kiến; §8 Chiến lược kiểm chứng; §9 Điều kiện dừng; §10 Trạng thái gate và câu hỏi owner.
- **References**:  [Master Plan Lab 2](../../../plan_overview/lab/lab2/plan_overview.md) · [Plan Detail M02](../../../plan_detail/lab/lab2/plan_detail_minh_m02.md) · [Plan Detail M01](../../../plan_detail/lab/lab2/plan_detail_nhat_m01.md) · [Plan Detail tổng](../../../plan_detail/lab/lab2/plan_detail.md) · [MD Convention](../../../../../.agents/rules/MD_CONVENTION.md) · [AGENT_AI](../../../../../.agents/rules/AGENT_AI.md)
- **Created**: 2026-12-27T21:50:52+07:00
- **Last Updated**: 2026-12-27T22:02:00+07:00

---

## 1. THÔNG TIN TÀI LIỆU

| Trường | Giá trị |
|---|---|
| Document | `pre_process_minh_m02.md` |
| Document ID | `RL-LAB2-M02-MINH-PREPROCESS` |
| Trạng thái | `[STATUS: APPROVED — DONE]` |
| Người phụ trách | Minh (M02) |
| Mốc nhánh | `lab2.v2` tại `d128818` |
| Working tree | Clean (`git status --short` rỗng) |
| Kế hoạch chi tiết liên quan | [Plan Detail M02 · Q-table & Exploration](../../../plan_detail/lab/lab2/plan_detail_minh_m02.md) |
| Phê duyệt | OWNER_APPROVED (2026-12-27): write set chính xác, tạo/chạy test trong policies/tests và experiments/tests, cập nhật __tests__/README.md, chạy lại N01 trong .venv, ghi nhận DEC06 tại đường dẫn này |

## 2. HIỆN TRẠNG CƠ SỞ (H01 TỪ NHẬT)

Đối chiếu trực tiếp trên nhánh `lab2.v2` (`d128818`):

| Hạng mục | Bằng chứng thực tế |
|---|---|
| F01 · `config/experiment_config.py` | `ExperimentConfig` có `env_id="FrozenLake-v1"`, `map_name="4x4"`, `is_slippery=True`, `alpha=0.1`, `gamma=0.99`, `epsilon_start=1.0`, `epsilon_floor=0.05`, `decays=(0.999, 0.9999)`, `training_episodes=20000`, `evaluation_episodes=1000`, `base_seeds=(0,1,2,3,4)`, `window=500`, `diagnostic_interval=1000`, `tie_break="uniform_max"`, `bootstrap_on_timeout=True`; `build_seed_schedule(base_seed, evaluation_episodes)` sinh `seed-v1` với bốn luồng RNG độc lập. |
| F02 · `src/contracts.py` | Đủ D01–D13, không import policy/trainer/runner; các kiểu M02 cần: `EnvironmentInfo`, `RunKey`, `EpisodeResult`, `TrainingRow`, `CurveSeries`. `TrainingRow` gồm `run_key`, `result`, `epsilon_used`. |
| F03 · `src/environments/factory.py` | `get_runtime_report()`, `make_env(config)`, `inspect_env(env)`; trả `EnvironmentInfo` kèm `action_labels=("left", "down", "right", "up")` và `reward_mode="default: +1 goal, 0 otherwise"`. |
| F12 · `notebook/lab2_frozenlake.ipynb` | Có N00–N02 với output HTML thật (execution_count 1, 2). N01 báo Python 3.11.17 / Gymnasium 1.2.3 / numpy 2.4.6; config và bốn luồng seed `seed-v1`. N02 báo 16 state, 4 action, horizon 100, `is_slippery=True`, bản đồ 4×4 (`S`=0, `G`=15), ánh xạ action `0 left, 1 down, 2 right, 3 up`, ba ví dụ reset→step với cùng action 1 cho ra ô 4 (seed 11) và ô 1 (seed 12, 13) nhờ trượt. |
| `__tests__/` | 8 test (TC01, TC04, TC24, TC33, 8×8, runtime, HTML). Chạy `.venv/Scripts/python.exe -m pytest -q src/lab/lab_2/__tests__` → **8 passed in 2.22s**. |
| F04, F05, N03–N05 | Chưa tồn tại; đúng như mô tả "M02–M05 sẽ bổ sung policy, trainer, evaluation và hình" trong `src/lab/lab_2/README.md`. |

**Kết luận entry criteria**: Đạt phép thử ngay khi nhận của M02 trong `plan_detail.md` — từ H01 tạo được hai env độc lập, đọc D01 và dựng lại D02; đủ điều kiện triển khai T02.1–T02.7.

## 3. MÔI TRƯỜNG RUNTIME

Đã kiểm tra `.venv` tại root repo bằng `.venv/Scripts/python.exe`:

| Thành phần | Local `.venv` | `requirements.txt` | Ghi chú |
|---|---|---|---|
| Python | 3.12.10 | README hướng dẫn 3.11 | Lệch minor so với yêu cầu README |
| gymnasium | 1.4.0 | `1.2.3` | Lệch version |
| numpy | 2.5.5 | `2.4.6` | Lệch version |
| matplotlib | 3.11.2 | `3.10.8` | Lệch version |
| ipykernel | 7.4.0 | `7.4.0` | Khớp |
| pytest | 9.2.0 | `9.2.0` | Khớp |

- Lệnh kiểm chứng đã chạy: `.venv/Scripts/python.exe -m pytest -q src/lab/lab_2/__tests__` → `8 passed in 2.22s`.
- Không thay đổi `requirements.txt` trong task này. Các lệch phiên bản chỉ ảnh hưởng báo cáo runtime, không chặn F04/F05 vì hai module này thuần NumPy/Python và không gọi `env.step`.
- Notebook N03–N05 nếu chạy trong kernel `.venv` sẽ ghi interpreter/version khác với output N01 của Nhật (3.11.17 / gymnasium 1.2.3); cần owner xác nhận có chạy lại cả N01 trong kernel local để đồng nhất artifact hay giữ nguyên output N01 của Nhật và chỉ chạy N03–N05.

## 4. QUYẾT ĐỊNH ĐÃ CHỐT VÀ CẦN CHỐT

### 4.1. Đã chốt bởi owner

- **DEC01 (tie-break)**: bám giá trị đã ngầm dùng `tie_break = "uniform_max"` trong `ExperimentConfig` — bốc đều trong tập cực đại G bằng RNG do bên gọi truyền vào.
- **DEC04 (cửa sổ thống kê)**: bám `window = 500` trong `ExperimentConfig`; `summarize` vẫn phải nhận `window` linh hoạt để kiểm tra W = 1, W = E và từ chối W > E.

### 4.2. Còn chờ owner (trong sổ quyết định `plan_overview.md#sec-16`)

| DEC | Trạng thái sổ | Hướng đề xuất cho M02 |
|---|---|---|
| DEC06 | Chờ duyệt | Lập file này tại `docs/plan/plan_before_process/lab/lab2/pre_process_minh_m02.md`, nối tiếp cây thư mục lab1 đã dùng. |
| DEC02, DEC03, DEC05, DEC07, DEC08 | Chờ duyệt | Không thuộc phạm vi ghi của M02; giữ nguyên, không tự ý quyết định thay. |

## 5. DANH SÁCH FILE ĐƯỢC PHÉP GHI CHÍNH XÁC

Đề xuất, chờ phê duyệt:

```text
src/lab/lab_2/src/policies/epsilon_greedy.py
src/lab/lab_2/src/policies/tests/test_epsilon_greedy.py
src/lab/lab_2/src/experiments/history.py
src/lab/lab_2/src/experiments/tests/test_history.py
src/lab/lab_2/src/policies/README.md
src/lab/lab_2/src/experiments/README.md
src/lab/lab_2/notebook/lab2_frozenlake.ipynb
```

Có điều kiện, cần phê duyệt riêng nếu muốn đồng bộ danh mục test:

```text
src/lab/lab_2/__tests__/README.md
`

**Đã chốt bởi owner (2026-12-27)**: cả nhóm file chính xác ở trên, kể cả src/lab/lab_2/__tests__/README.md.``

**Không được sửa** `config/experiment_config.py`, `src/contracts.py`, `src/environments/factory.py`, `requirements.txt`, các file plan của Nhật/Viên/Lạc/Thường, và không `git add`/`commit`/`push`.

## 6. INVARIANT ĐƯỢC BẢO VỆ

- D01–D13 giữ nguyên; M02 chỉ tạo object theo schema có sẵn, không mở rộng contract dùng chung.
- `init_q(n_states, n_actions)` trả ma trận `float64` mới mỗi lần gọi, shape lấy từ tham số/D01, không hard-code 16×4.
- `choose_action(q, state, epsilon, rng)` chỉ dùng RNG do bên gọi cấp; không gọi `env.step`, không đọc global RNG, không sửa hàng Q; từ chối ε không hữu hạn hoặc ngoài `[0, 1]`, state ngoài miền, hàng Q có NaN/inf.
- Tie-break `uniform_max`: khi `u < ε` bốc đều trên toàn A (kể cả action tốt nhất); khi `u >= ε` bốc đều trong tập chỉ số đạt max; đổi bốc trong tập ứng viên sang chỉ số action thật.
- `next_epsilon(epsilon, decay, floor)` trả `max(floor, epsilon * decay)`; từ chối `decay <= 0`, `decay > 1`, ε/floor không hợp lệ; `decay = 1` giữ nguyên ε hợp lệ.
- `summarize(history, window)` chỉ đọc dữ liệu đã kết thúc; kiểm tra `RunKey` đồng nhất và episode liên tục bắt đầu từ 1; giữ nguyên thứ tự đầu vào khi báo lỗi; từ chối `W > E`; không nối hai seed; trả `E - W + 1` điểm.
- Không comment dòng code trong source; docstring theo phong cách đã duyệt nếu có yêu cầu riêng.
- Không tự ý `git add`, `commit`, `push`, `stash`, `reset`.

## 7. THỨ TỰ TRIỂN KHAI DỰ KIẾN (CHƯA THỰC HIỆN)

| Bước | Nội dung | Task | TC |
|---|---|---|---|
| 1 | `src/policies/epsilon_greedy.py`: `init_q`, `choose_action`, `next_epsilon` | T02.1–T02.5 | TC02, TC03, TC05, TC06, TC07, TC08, TC09 |
| 2 | `src/experiments/history.py`: `summarize` + kiểm tra `TrainingRow` | T02.6–T02.7 | TC26, TC27 |
| 3 | Test trong `src/policies/tests/` và `src/experiments/tests/` (`__init__.py` nếu cần cho import) | T02.1–T02.7 | như trên |
| 4 | Thêm N03 (Q-table), N04 (ε-greedy), N05 (decay + C03) vào notebook chung | T02.1–T02.7, C03 | chạy từ N00 đến N05 |
| 5 | Cập nhật README hai module, đối chiếu danh mục test | Acceptance | — |
| 6 | Chạy全套 test và notebook, ghi bằng chứng, bàn giao H02 cho Viên | Acceptance | TC02–TC09, TC26–TC27 |

Công thức và ví dụ đối chiếu đã chốt trong M02:
- ε(e) = max(floor, ε₁ × d^(e−1)), đánh số episode từ 1; ε(e) dùng đến hết episode kể cả `a′` ở timeout; chỉ trả ε(e+1) sau khi lưu history.
- Với ε = 0.2, A = 4, cực đại duy nhất: `[0.05, 0.05, 0.85, 0.05]` (tổng 1).
- Hàng `[0,1,1,0]`, ε = 0.2: `[0.05, 0.45, 0.45, 0.05]`; ε = 0 phải chọn được cả 1 và 2.
- `d = 0.999`: episode 2995 ≈ 0.050012, episode 2996 chạm sàn 0.05. `d = 0.9999`: episode 20000 ≈ 0.135335.
- `W = 2`, outcome `[0,1,1,0]`: `ending_episodes = [2,3,4]`, `win_rates = [0.5, 1.0, 0.5]`.

## 8. CHIẾN LƯỢC KIỂM CHỨNG

- **Upstream regression**: `.venv/Scripts/python.exe -m pytest -q src/lab/lab_2/__tests__` (đã baseline 8 passed) và import F01–F03 trong môi trường chưa có F04–F11 (TC33).
- **Current phase**: chạy test mới cho từng TC02–TC09, TC26–TC27; kiểm chứng tay phân phối xác suất, chặn ε/decay, tie-break, chạm sàn, history thiếu/trùng/thứ tự sai, `W = 1`, `W = E`, `W > E`.
- **Notebook**: chạy kernel mới từ N00 đến N05, lưu output, kiểm tra diff các cell của Nhật không bị thay đổi nội dung.
- **Downstream compatibility**: chỉ bảo đảm API `init_q`, `choose_action`, `next_epsilon`, `summarize` và kiểu trả về khớp D01–D11 cho Viên (M03).

## 9. ĐIỀU KIỆN DỪNG

Dừng và báo cáo nếu:

- Owner chưa phê duyệt pre-process plan này hoặc yêu cầu đổi `uniform_max` / `window = 500`.
- Upstream test hoặc smoke H01 thất bại.
- Cần sửa shared contract, config, factory hoặc file ngoài write set.
- Output N01/N02 của Nhật bị đổi ngoài ý muốn khi chạy notebook.
- Phát hiện lỗi thuộc phạm vi M01/M03 cần báo Nhật/Viên thay vì tự sửa.
- Không có quyền tạo/chạy test theo write set đã duyệt.

## 10. TRẠNG THÁI CÁC GATE

```text
RELATED_FILE_READ_COMPLETE=true
WORKING_RULE_READ=true
ARCHITECTURE_RULE_READ=true
RULE_CODE_READ=true
PHASE_DETAIL_READ_COMPLETE=true
UPSTREAM_REQUIRED_PHASES_HEALTHY=true
UPSTREAM_EVIDENCE=pytest 8 passed in 2.22s; N01/N02 outputs present
PREPROCESS_PLAN_CREATED=true
USER_APPROVED_PREPROCESS_PLAN=true
NO_OTHER_ACTIVE_EXECUTION_TASK=true
TIE_BREAK_FROZEN=uniform_max
WINDOW_FROZEN=500
EXECUTION_STATUS=DONE_M02_CORE
```

## 11. QUYẾT ĐỊNH ĐÃ DUYỆT

1. Write set mục 5 đã được chốt để triển khai T02.1–T02.7.
2. Có cho phép tạo/chạy test trong `src/policies/tests/` và `src/experiments/tests/` không, và có cần cập nhật `src/lab/lab_2/__tests__/README.md` không.
3. Có cho phép chạy lại N01 trong kernel `.venv` (Python 3.12.10 / gymnasium 1.4.0) để đồng nhất runtime report hay giữ nguyên output N01 của Nhật (Python 3.11.17 / gymnasium 1.2.3) và chỉ thêm N03–N05.
4. Xác nhận ghi nhận DEC06 tại đường dẫn `docs/plan/plan_before_process/lab/lab2/pre_process_minh_m02.md`.

---

## 12. KẾT QUẢ THỰC THI M02 CỐT LÕI

- Đã triển khai F04 `epsilon_greedy.py`, F05 `history.py`, 2 file test mới, 3 README và N03–N05 trong notebook.
- Đã chạy lại N01–N05 trên kernel `.venv` (Python 3.12.10, Gymnasium 1.4.0, numpy 2.5.5); không có cell lỗi.
- `pytest -q src/lab/lab_2/src/policies/tests src/lab/lab_2/src/experiments/tests src/lab/lab_2/__tests__`: 25 passed (M01 active + M02).
- `pytest -q src/lab/lab_2 --import-mode=importlib`: 36 passed, 1 failure kế thừa từ stub `config/tests/test_experiment_config.py` (`ExperimentConfig.seed` không tồn tại); không thuộc write set M02 nên không chỉnh sửa.
- Chưa commit; chưa chạy training N12.
