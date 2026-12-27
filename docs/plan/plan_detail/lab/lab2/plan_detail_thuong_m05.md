# Lab 2 · M05 · Thường · Evaluation, Comparison & Integration

- **Motivation/Background**: Nhóm cần kết luận có thể truy về từng seed, lượt đánh giá và đường học.
- **Purpose**: Hoàn thành B02B, B02C, C04, C05 và bàn giao FINAL cho Nhóm nghiệm thu.
- **Overview Pipeline**: H04 từ Lạc → Thường → FINAL
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.7.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-27T16:03:16+07:00

[Danh sách năm hồ sơ](plan_detail.md) · [Nhiệm vụ](../../../plan_overview/lab/lab2/plan_overview.md#sec-10) · [Kiểm thử](#tests) · [Nghiệm thu](#accept)

**Trạng thái** — DRAFT · Chờ review Plan Detail · NOT_RUN. Người phụ trách Thường. Người kiểm tra khi nhận Nhóm nghiệm thu.

## 1. Entry criteria

- **Nguồn** — Lab2.pdf tr. 2–4. B02B, B02C, C04, C05 theo [phân công](../../../plan_overview/lab/lab2/plan_overview.md#assignment).
- **Đầu vào duy nhất** — H04 từ Lạc. Xác nhận V04 và đọc thử kết quả của cả hai trainer bằng cùng cấu trúc D09.
- **Hiện trạng khi lập kế hoạch** — [Khung Lab 2](../../../../../src/lab/lab_2/README.md) có README và .gitkeep. Chưa có module Python hoặc notebook thực thi. Các file dưới đây là mục tiêu dự kiến.
- **Trước khi code** — Sau khi duyệt hồ sơ, kiểm tra lại branch, HEAD, working tree và đầu vào thực tế. Lập `pre_process_thuong_m05.md` theo DEC06 khi đường dẫn được chốt. Chờ duyệt pre-process.

## 2. File ownership & API

Đường dẫn module tính từ `src/lab/lab_2/`. File test nằm trong `src/lab/lab_2/__tests__/`.

| ID | Module dự kiến | Phạm vi | Test |
|---|---|---|---|
| F08 | `src/evaluation/evaluate.py` | evaluate_greedy | `test_evaluation.py` |
| F09 | `src/experiments/comparison.py` | run_comparison, compare_by_seed | `test_comparison.py` |
| F10 | `src/experiments/results.py` | read_manifest, load_runs, load_evaluation | `test_results.py` |
| F11 | `src/visualization/learning_curves.py` | plot_learning_curves, plot_decay_comparison | `test_visualization.py` |
| F12 | `notebook/lab2_frozenlake.ipynb` | N10–N15 | `test_notebook.py` · TC32 |

### Public API

- `evaluate_greedy(env, q, seeds) -> sequence[EpisodeResult]`
- `run_comparison(config) -> RunManifest`
- `load_runs(manifest, algorithm) -> sequence[TrainingResult]`
- `plot_learning_curves(series, decay) -> Figure`
- `read_manifest(run_path) -> RunManifest`
- `load_evaluation(manifest) -> sequence[EvaluationRow]`
- `compare_by_seed(all_runs, eval_rows) -> ComparisonSummary`
- `plot_decay_comparison(series) -> Figure`

### Data contracts

[Schema gốc và quy tắc lỗi](../../../plan_overview/lab/lab2/plan_overview.md#sec-04). Các trường cần đối chiếu trong lượt này được liệt kê dưới đây.

| Kiểu | Trường dữ liệu |
|---|---|
| D02 · SeedSchedule | `base_seed`, `train_env_seed`, `train_policy_seed`, `eval_env_seeds`, `eval_policy_seeds`, `derivation_version` |
| D03 · RunKey | `algorithm`, `decay_id`, `base_seed` |
| D06 · EpisodeResult | `episode`, `reward_sum`, `steps`, `terminated`, `truncated`, `outcome` |
| D09 · TrainingResult | `run_key`, `config`, `seeds`, `q_table`, `history`, `q_diagnostics` |
| D10 · EvaluationRow | `run_key`, `eval_index`, `env_seed`, `policy_seed`, `result` |
| D11 · CurveSeries | `run_key`, `window`, `ending_episodes`, `win_rates` |
| D12 · RunSummary | `key`, `phase`, `first_episode`, `last_episode`, `episodes`, `reward_sum`, `goals`, `holes`, `timeouts`, `mean_steps` |
| D13 · RunManifest | `schema_version`, `source_revision`, `working_tree_state`, `runtime_versions`, `config`, `environment`, `seed_schedules`, `artifacts`, `run_keys`, `status` |

## 3. Experimental protocol

Kiểm tra ngắn → một cặp cùng seed → xác minh lưu và đọc lại → chạy ma trận → so sánh → clean run. Lượt ngắn và dữ liệu N07, N09 nằm ngoài ma trận báo cáo. Tham số đề xuất ở [mục 14](../../../plan_overview/lab/lab2/plan_overview.md#sec-14).

### T05.1 — Integration Readiness

[B02B](../../../plan_overview/lab/lab2/plan_overview.md#T05-1) · F09 · N10 · TC25

Đọc H04 và kiểm tra cấu hình, schema, chữ ký API, seed và hai D09 mẫu. Chạy từng trainer với cùng ngân sách ngắn, kiểm tra Q không chia sẻ vùng nhớ. Nếu hai trainer trả trường khác nhau, dừng ở biên D09 trước khi chạy lưới.

**Bằng chứng** — Chạy thử hai trainer trên H04 và đối chiếu D09.

### T05.2 — Greedy Evaluation Runner

[B02B](../../../plan_overview/lab/lab2/plan_overview.md#T05-2) · F08 · N10 · TC21–23

Tạo env đánh giá riêng. Giữ bản sao Q và dùng choose_action với ε = 0 theo lịch seed đánh giá. Không cập nhật Q. Ghi số bước, reward và hai cờ. Kết thúc tự nhiên có ưu tiên khi cả hai cờ bật. Đóng env trong finally ở bên gọi.

**Bằng chứng** — F08 bảo toàn Q và phân loại ba kết cục.

### T05.3 — Experiment Orchestration

[B02B](../../../plan_overview/lab/lab2/plan_overview.md#T05-3) · F09, F10 · N10 · TC28–29,31

Sinh trước tập RunKey từ tích Descartes thuật toán, decay và seed. Với từng khóa tạo config một decay, lịch seed, env training mới và trainer đúng thuật toán. Đóng env, kiểm tra D09, chạy F08 và ghép D10. Xác nhận đọc lại kết quả trước khi đánh dấu hoàn tất.

**Bằng chứng** — D13 đủ 20 RunKey duy nhất.

### T05.4 — Evaluation Methodology

[B02B](../../../plan_overview/lab/lab2/plan_overview.md#T05-4) · F08, F10 · N10 · TC21–23,29

Đối chiếu từng eval_index với hai dãy seed của D02. Đếm goal, hole và timeout sao cho tổng bằng số episode. Tỷ lệ thắng dùng toàn bộ số lượt làm mẫu số. Tách training và evaluation thành hai nhóm D12 ngay từ đầu.

**Bằng chứng** — N10 có đủ lượt greedy ở từng khóa.

### T05.5 — Statistical Comparison

[B02B](../../../plan_overview/lab/lab2/plan_overview.md#T05-5) · F09, F10 · N10 · TC28–29

Ghép theo decay và base_seed sau khi xác nhận cùng môi trường, reward, ngân sách và quy tắc hòa điểm. Lấy p_Q − p_S từng cặp rồi mới lấy trung bình. Ví dụ 0.60 − 0.50 cho +10 điểm phần trăm. Giữ cả các cặp có chênh lệch âm.

**Bằng chứng** — Bảng ghi chiều trừ và chênh lệch từng cặp.

### T05.6 — Visualization Specification

[B02B](../../../plan_overview/lab/lab2/plan_overview.md#T05-6) · F11 · N11 · TC30

Dùng summarize trên từng history. Căn theo ending_episodes và lấy trung bình giữa các seed ở cùng mốc. Hình 1 đặt hai thuật toán cùng trục tại decay 0.999. Kiểm tra điểm đầu, giữa, cuối bằng cách tính trực tiếp từ outcome. Ghi rõ dải ±1 độ lệch chuẩn.

**Bằng chứng** — N11 đối chiếu ba điểm của hình 1 với D11.

### T05.7 — Epsilon Decay Experiment

[B02C](../../../plan_overview/lab/lab2/plan_overview.md#T05-7) · F11 · N12 · TC30

Hình 2 chia hai ô theo thuật toán. Trong từng ô chỉ thay decay, giữ chung thang trục. Đọc cùng bảng greedy theo seed để phân biệt thay đổi hành vi khi khám phá với thay đổi chất lượng policy cuối.

**Bằng chứng** — N12 so hai decay cho từng thuật toán.

### T05.8 — Risk Analysis & C04

[C04](../../../plan_overview/lab/lab2/plan_overview.md#T05-8) · F12 · MD13 · TC21–23

Tính tỷ lệ rơi hố theo từng cặp cùng điều kiện. Nếu tỷ lệ hố giảm, kiểm tra phần chênh lệch chuyển thành goal hay timeout. Ví dụ 60 goal, 25 hole và 15 timeout cho 25% rơi hố và 40% không thành công. Đây là fixture cho C04.

**Bằng chứng** — MD13 tách timeout khỏi rơi hố.

### T05.9 — Notebook Integration & C05

[C05](../../../plan_overview/lab/lab2/plan_overview.md#T05-9) · F12 · MD14 · TC10,14,27

Đối chiếu reward dao động với biến thiên theo seed, độ phủ dưới hai lịch ε và test cập nhật TD. Với mỗi giả thuyết trong C05 ghi bằng chứng ủng hộ, bằng chứng ngược và phép kiểm tra tiếp theo. Giữ nguyên tác giả của N00–N09.

**Bằng chứng** — MD14 nêu bằng chứng và giới hạn của từng giả thuyết.

### T05.10 — Final Acceptance

[B02B,B02C](../../../plan_overview/lab/lab2/plan_overview.md#T05-10) · F12 · N10–N15 · TC31–32

Chạy từ kernel mới theo N00–N15. Mở lại bản lưu, đối chiếu một cặp tỷ lệ với D10 và một điểm trên mỗi hình với D07. Ghi revision, lệnh, phiên bản, giới hạn, test chưa đạt và khóa bị thiếu. Chỉ trình FINAL khi có đủ bằng chứng.

**Bằng chứng** — N15 và FINAL qua kiểm tra từ kernel mới.

### Trình tự kiểm tra từ H04 đến N15

1. F09 chiếu cấu hình, tạo D03 và ghép D10 theo mục 04.4.2. Đọc lại từng khóa bằng kiểm tra nội bộ trước khi công bố complete. TC31 thử thiếu file, sai checksum và manifest partial. F10 phải từ chối cả ba.
2. N10 kiểm tra 20 khóa, mỗi khóa 20 mốc Q, 20.000 D07 và 1.000 D10. Tạo D12 cho training toàn kỳ, episode 1–500, 19.501–20.000 và greedy toàn kỳ. In tổng reward, trung bình reward, goal, hole, timeout và mean_steps. So reward_sum với goals.
3. N11–N12 tính K08 và K09 theo từng khoảng, mỗi hiệu ứng có hai nhóm năm cặp. Báo trung bình, SD mẫu, số cặp tăng, hòa và giảm. Mỗi đường có 19.501 mốc. Kiểm tra x = 500, 10.250, 20.000 từ đúng 500 dòng D07 kết thúc tại x. Dải ±1 SD giữa seed không biểu diễn khoảng tin cậy.
4. N13 giải thích SARSA có thể phản ánh chi phí khám phá qua a′, trong khi max giả định khai thác ở bước kế. Cả hai vẫn chịu trượt. Tính hiệu tỷ lệ hố, đích, timeout cùng chiều, tổng phải bằng 0 trước làm tròn. Báo riêng training và greedy, kể cả khi dữ liệu trái kỳ vọng.
5. N14 trả lời cả reward dao động mạnh và không tăng. Với nhiễu do trượt, xem tỷ lệ theo seed và tăng mẫu đánh giá nếu được duyệt. Với khám phá lệch, xem visits và so hai decay. Với lỗi TD, kiểm tra V03–V05 và Q qua reset, sửa nguyên nhân đã tái hiện rồi chạy lại khóa ảnh hưởng. Báo phép đo lại theo [mục 17.2](../../../plan_overview/lab/lab2/plan_overview.md#sec-17).
6. N15 đối chiếu [đường đi, ổn định Q và xu hướng thắng](../../../plan_overview/lab/lab2/plan_overview.md#evidence-b1). Tái hiện eval_index 1 từ D02 và Q cuối, so D10. Kết luận theo từng decay, ghi mức xác minh tối ưu và giới hạn năm seed. Liên hệ việc thay bảng bằng hàm xấp xỉ Q khi số trạng thái lớn.

## 4. Execution cost & failure handling

Theo cấu hình dự kiến, 2 thuật toán × 2 decay × 5 seed tạo 20 khóa. Tổng 400.000 episode học và 20.000 episode đánh giá. Với giới hạn L bước, tối đa 420.000 × L bước. Mỗi đường có 19.501 điểm khi E = 20.000 và W = 500. Nếu thiếu khóa, cô lập phiên chưa đủ, chạy lại khóa thiếu từ Q mới và xác minh manifest trước khi vẽ.

## 5. Notebook ownership

| Section | Nội dung | Output cần đọc |
|---|---|---|
| N10 | Greedy Evaluation | Bảng greedy từng seed |
| N11 | Q-learning vs SARSA | Hình 1 |
| N12 | Epsilon Decay Experiment | Hình 2 |
| N13 | Risk Analysis & C04 | Goal, hole, timeout |
| N14 | Diagnostics & C05 | Ba giả thuyết |
| N15 | Conclusion | Giới hạn và kết luận |

Từ N10 mới đọc manifest. Đối chiếu runtime với N01. Mỗi nhận xét ở N13–N15 dẫn đến bảng hoặc hình cụ thể. Ghi giới hạn của năm seed.

<a id="tests"></a>

## 6. Verification plan

Mỗi ca dưới đây là dự kiến. Ghi kết quả thực tế, lệnh tái hiện và lỗi còn mở khi triển khai.

### [TC21](../../../plan_overview/lab/lab2/plan_overview.md#TC21) · Hai cờ cùng bật

1. Chuẩn bị — Reward bằng 1 ở bước cuối đúng horizon.
2. Thực hiện — Phân loại episode.
3. Đối chiếu — Ghi goal một lần, giữ hai cờ.

### [TC22](../../../plan_overview/lab/lab2/plan_overview.md#TC22) · Bảo toàn Q

1. Chuẩn bị — Tạo snapshot Q và lịch seed đánh giá.
2. Thực hiện — Chạy evaluation rồi so từng phần tử.
3. Đối chiếu — Q giữ nguyên và đúng số episode.

### [TC23](../../../plan_overview/lab/lab2/plan_overview.md#TC23) · Đếm kết cục

1. Chuẩn bị — Fixture một goal, một hole, một timeout.
2. Thực hiện — Chạy runner giả lập.
3. Đối chiếu — Mỗi loại bằng 1, tổng steps có tính bước cuối.

### [TC25](../../../plan_overview/lab/lab2/plan_overview.md#TC25) · Khởi tạo lại từ đầu

1. Chuẩn bị — Hai lượt cùng config, seed và runtime.
2. Thực hiện — Tạo mới Q và env cho từng lượt.
3. Đối chiếu — So Q, outcome và history, loại thời gian đo khỏi so sánh.

### [TC28](../../../plan_overview/lab/lab2/plan_overview.md#TC28) · Lưới thừa thiếu

1. Chuẩn bị — Thay R11 bằng bản sao R01.
2. Thực hiện — Kiểm tra manifest.
3. Đối chiếu — Phát hiện cả R11 thiếu và R01 trùng dù đủ 20 dòng.

### [TC29](../../../plan_overview/lab/lab2/plan_overview.md#TC29) · Sai điều kiện so sánh

1. Chuẩn bị — Đổi gamma của một seed.
2. Thực hiện — Gộp theo nhóm chuẩn.
3. Đối chiếu — Dừng tổng hợp và nêu trường gamma.

### [TC30](../../../plan_overview/lab/lab2/plan_overview.md#TC30) · Kiểm tra hình

1. Chuẩn bị — Fixture có W = 2 và reward [1,0,0].
2. Thực hiện — Đọc dữ liệu đường trước khi lưu.
3. Đối chiếu — Hai điểm tại x = 2,3 và y = 0.5,0.

### [TC31](../../../plan_overview/lab/lab2/plan_overview.md#TC31) · Thiếu dữ liệu

1. Chuẩn bị — Manifest trỏ đến kết quả bị thiếu.
2. Thực hiện — Gọi loader từ notebook.
3. Đối chiếu — Chỉ ra lượt thiếu, không tự chạy bù.

### [TC32](../../../plan_overview/lab/lab2/plan_overview.md#TC32) · Clean run

1. Chuẩn bị — Kernel mới và manifest đầy đủ.
2. Thực hiện — Chạy các cell theo thứ tự và mở lại bản lưu.
3. Đối chiếu — Đủ N00–N15, không lỗi và đủ năm câu trả lời.

<a id="accept"></a>

## 7. Acceptance & handoff

- [ ] Kiểm tra các ca trên và lưu bằng chứng theo revision. Kiểm tra tập khóa, đủ episode, hai hình và năm câu trả lời.
- [ ] Chạy kernel mới từ N00 đến N15, lưu output và kiểm tra diff các cell đã nhận.
- [ ] Đối chiếu README module và danh mục test với code thực tế. Cập nhật hướng dẫn chạy và notebook sau clean run.
- [ ] Chuyển **FINAL** cho **Nhóm nghiệm thu** cùng phiên bản tích lũy, file thay đổi, lệnh chạy, kết quả, giới hạn và vấn đề còn mở.

**Cần chốt trước phần liên quan** — DEC03 lịch đánh giá, DEC04 cửa sổ, DEC05 dòng lệnh và đường dẫn kết quả, DEC07 ngân sách, DEC08 cách đo rủi ro. Xem [sổ quyết định](../../../plan_overview/lab/lab2/plan_overview.md#sec-16).

Nếu đầu vào chưa đạt, ghi ví dụ tối thiểu tái hiện lỗi và giữ nguyên mốc hiện tại. Thay đổi API dùng chung cần review lại trước khi sửa.
