# Lab 2 · M05 · Thường · Evaluation, Comparison & Integration

- **Motivation/Background**: Nhóm cần kết luận có thể truy về từng seed, lượt đánh giá và đường học.
- **Purpose**: Hoàn thành B02B, B02C, C04, C05 và bàn giao FINAL cho Nhóm nghiệm thu.
- **Overview Pipeline**: H04 từ Lạc → Thường → FINAL
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.7.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-28T20:40:36+07:00

[Danh sách năm hồ sơ](plan_detail.md) · [Nhiệm vụ](../../../plan_overview/lab/lab2/plan_overview.md#sec-10) · [Kiểm thử](#tests) · [Nghiệm thu](#accept)

**Trạng thái** — Giai đoạn 04 · Đã cập nhật IMP-01–IMP-10 · Benchmark và thực nghiệm M05 chưa chạy. Thường phụ trách, nhóm nghiệm thu kiểm tra FINAL.

## 1. Entry criteria

- **Nguồn** — Lab2.pdf tr. 2–4. B02B, B02C, C04, C05 theo [phân công](../../../plan_overview/lab/lab2/plan_overview.md#assignment).
- **Đầu vào duy nhất** — H04 từ Lạc. Xác nhận V04 và đọc thử kết quả của cả hai trainer bằng cùng cấu trúc D09.
- **IMP-01 · Baseline local** — `lab2.v6` tại `bf72f5b`, working tree sạch trước khi sửa hồ sơ. H01 cung cấp config, môi trường và contracts. H02 cung cấp policy và history. H03 và H04 cung cấp hai trainer. N00–N09 đã có. Dùng [requirements.txt](../../../../../src/lab/lab_2/requirements.txt) và ghi lại phiên bản thực tế khi chạy.
- **R04 · Đã đối chiếu** — `lab2.v6` cập nhật lên `5c81d4f` từ `origin/lab2.v5`. Commit chỉ sửa [H04](../../../plan_before_process/lab/lab2/pre_process_lac_m04.md). N07 và N09 đọc demo 20.000 episode, decay 0.999, seed 0. Hai history đủ dòng, 12 checksum khớp. Trace N09 có next_action bước đầu và action bước sau cùng bằng 2. Giữ kết quả smoke test ở mốc cũ vì trainer và notebook không đổi.
- **Bằng chứng Giai đoạn 03** — Hai trainer × hai decay với seed 0, 100 episode, window 10 trả 100 dòng, 91 điểm và Q độc lập 16 × 4. Các cell Python N01–N09 chạy tuần tự thành công. Kiểm tra kernel mới còn chờ TC32.
- **Trước khi code** — Sau khi duyệt hồ sơ, kiểm tra lại branch, HEAD, working tree và đầu vào thực tế. Lập `pre_process_thuong_m05.md` theo DEC06 khi đường dẫn được chốt. Chờ duyệt pre-process.

## 2. File ownership & API

Đường dẫn module tính từ `src/lab/lab_2/`. File test nằm trong `src/lab/lab_2/__tests__/`.

| ID | Module dự kiến | Phạm vi | Test |
|---|---|---|---|
| F08 | `src/evaluation/evaluate.py` | evaluate_greedy | `test_evaluation.py` |
| F09 | `src/experiments/comparison.py` | run_comparison, compare_by_seed | `test_comparison.py` |
| F10 | `src/experiments/results.py` | read_manifest, load_runs, load_evaluation | `test_results.py` |
| F11 | `src/visualization/learning_curves.py` | plot_learning_curves, plot_decay_comparison | `test_visualization.py` |
| D20–D23 | `src/visualization/terminal.py` | Rich, tiến độ từng RunKey và tổng kết phiên local | `test_visualization.py`, `test_comparison.py` |
| F12 | `notebook/lab2_frozenlake.ipynb` | N10–N15 | `test_notebook.py` · TC32 |

### Public API

- `evaluate_greedy(env, q, seeds) -> sequence[EpisodeResult]`
- `run_comparison(config, *, max_workers=1) -> RunManifest` (F09 mở rộng bằng tham số tùy chọn, giữ cách gọi cũ)
- `load_runs(manifest, algorithm) -> sequence[TrainingResult]`
- `plot_learning_curves(series, decay) -> Figure`
- `read_manifest(run_path) -> RunManifest`
- `load_evaluation(manifest) -> sequence[EvaluationRow]`
- `compare_by_seed(all_runs, eval_rows) -> ComparisonSummary`
- `plot_decay_comparison(series) -> Figure`

### IMP-02 · Upstream API

| Module tính từ lab_2 | API và kết quả | Trách nhiệm của M05 |
|---|---|---|
| config/experiment_config.py | build_seed_schedule(base_seed, evaluation_episodes) → D02 | Đối chiếu độ dài hai dãy seed và base_seed |
| src/environments/factory.py | make_env(config) → env, inspect_env(env) → D01 | Kiểm tra môi trường, đóng từng env trong finally kể cả khi lỗi |
| src/policies/epsilon_greedy.py | choose_action(q, state, epsilon, rng) → action | Giữ uniform_max khi hòa |
| src/experiments/history.py | summarize(history, window) → D11 | Mỗi lần truyền history của đúng một D03 |
| src/algorithms/q_learning.py | train_q_learning(env, config, seeds) → D09 | So khóa và cấu hình với lượt được giao |
| src/algorithms/sarsa.py | train_sarsa(env, config, seeds) → D09 | Kiểm tra cùng contract, Q độc lập |

**R11 · Đã chọn RandomState** — Master Plan §04.4.2 ghi Generator PCG64. M05 giữ RandomState cho policy như M03 và M04, dùng eval_policy_seeds riêng khi đánh giá. Ghi RNG và phiên bản NumPy, kiểm tra nhánh randint và hòa điểm. Không thay RNG nội bộ của Gymnasium.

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

### IMP-03 · Local execution

F09 tạo danh sách theo thứ tự thuật toán (q_learning, sarsa), decay rồi base_seed. Dùng `replace(config, decays=(decay,), base_seeds=(base_seed,))` cho từng khóa. Kiểm tra trùng trước khi lập tập khóa. So tập kết quả với tập dự kiến, từ chối cả khóa thừa và thiếu. RNG phụ thuộc lịch D02 của khóa, độc lập với PID và thứ tự hoàn thành.

- Một worker chạy tuần tự. Với nhiều worker, ProcessPoolExecutor giao mỗi tác vụ một RunKey. Mỗi tiến trình tạo env, Q và RNG riêng, chạy các episode training theo thứ tự rồi đánh giá và ghi vào thư mục riêng. Hàm worker đặt ở cấp module để có thể import khi macOS khởi tạo tiến trình mới.
- Tiến trình chính nhận metadata, gắn lỗi với RunKey, cập nhật manifest và sắp kết quả theo danh sách ban đầu. Chỉ tổng hợp sau khi xác minh đủ lưới. Từ chối max_workers không phải số nguyên dương.
- Benchmark local B01/B02/B03 lần lượt 1/2/4 worker trên cùng 4 khóa (hai thuật toán × hai decay × seed 0), mỗi khóa 2.000 episode training. Giữ nguyên ngân sách đánh giá và môi trường giữa các phép đo. Tách thư mục benchmark khỏi phiên chính.
- Đo thời gian training và evaluation từng khóa, thời gian thực từ đầu đến cuối và đỉnh RAM của cả nhóm tiến trình. Tính speedup = T1/Tw. Đối chiếu Q, history, diagnostics và evaluation theo khóa, bỏ qua PID và thời gian. Chỉ tăng worker khi kết quả khớp, nhanh hơn và RAM đáp ứng. Nếu chưa đủ bằng chứng, giữ 1.

### IMP-04 · ComparisonSummary

F09 định nghĩa ComparisonSummary trong comparison.py. summaries chứa D12 theo khóa, phase và khoảng episode. contrasts ghép cùng seed, phase, khoảng và điều kiện cố định. CP01/02 lấy Q-learning trừ SARSA ở 0.999/0.9999. CP03/04 lấy decay chậm trừ decay nhanh cho từng thuật toán theo chiều K09 của Master Plan. Kiểm tra đủ năm cặp, báo chênh lệch tỷ lệ theo điểm phần trăm và SD mẫu (ddof=1). Một seed chỉ dùng kiểm tra chức năng.

### IMP-05 và IMP-06 · Persistence & recovery

F09 điều phối, F10 dùng chung một bộ ghi và đọc cho hai trainer. Trong `experiments/runs/<timestamp>_m05_comparison/`, đặt manifest.json ở gốc và dữ liệu từng khóa trong `runs/<algorithm>/decay_<decay_id>/seed_<base_seed>/`. Lưu q_table.npz, history.jsonl, diagnostics.jsonl và evaluation.jsonl. Khôi phục D09 từ dữ liệu cùng cấu hình và D02 trong manifest. Bảo toàn float64. Không trộn checkpoint demo vào phiên chính.

Ghi D13 dạng partial, lưu mapping theo danh sách bản ghi D03, đường dẫn tương đối, số byte và SHA-256. Đọc lại từng khóa, đối chiếu schema, seed, số dòng, snapshot Q cuối và D10. Chỉ tiến trình chính thay manifest qua tệp tạm cùng thư mục. Chỉ công bố complete sau khi đủ khóa. API báo cáo từ chối partial.

Khi khôi phục, kiểm tra revision, runtime, config và seed trước khi dùng lại khóa đã xác minh. Nếu khác điều kiện, tách phiên. Giữ khóa hợp lệ, chạy lại khóa thiếu hoặc lỗi từ Q mới với đúng seed. Ví dụ sau khi 14 khóa hợp lệ, chỉ chạy 6 khóa còn lại dù thứ tự hoàn thành khác thứ tự giao.

**R06 · Đã chọn Git attributes** — Khi triển khai, đặt text eol=lf cho *.json và *.jsonl, binary cho *.npz dưới `experiments/runs/**/metrics/` và `experiments/runs/*_m05_comparison/runs/**/`. Writer M05 ghi UTF-8 LF. Kiểm tra số byte và SHA-256 trên byte gốc. Kiểm tra git check-attr, diff và checksum trước/sau checkout thử với autocrlf=true. Giữ nguyên loader demo.

**Theo dõi local** — Intel i5-8257U, 4 nhân vật lý, 8 CPU logic, RAM 8 GiB. Chọn số worker sau benchmark. Cả hai trainer có episode_callback. M03 gửi mốc 0 khi chạy mới, M04 bắt đầu từ 1. Bỏ qua history rỗng, lấy completed làm số episode đã xong, history[-1].epsilon_used cho ε vừa dùng. Snapshot epsilon đã decay cho lượt sau. Worker chỉ gửi chỉ số gọn theo đợt về tiến trình chính. Đo chi phí tạo snapshot khi benchmark.

### D20–D23 · Terminal dashboard

- **D20 · Rich** — Khai báo Rich trực tiếp trong requirements.txt của Lab 2 khi triển khai. Chọn phiên bản sau khi kiểm tra tương thích với môi trường hiện tại.
- **D21 · Phân trách nhiệm** — F09 điều phối và nhận sự kiện. Chỉ tiến trình chính gọi src/visualization/terminal.py để vẽ bảng tổng và từng worker. Hiển thị RunKey, PID, phase, số episode đã xong trên tổng số, thời gian và lỗi. F10 xác minh artifact trước khi F09 tăng số run hoàn thành.
- **D22 · Level 2** — Dùng episode_callback hiện có cho cả hai trainer. Tính win rate trên tối đa 500 episode vừa hoàn thành và ghi số mẫu thực. Tách tiến độ greedy khỏi training, hiển thị goal, hole, timeout từ kết quả đánh giá. Chỉ chuyển số liệu tổng hợp, không đưa Q, history hay trạng thái RNG vào hàng đợi.
- **D23 · Nhịp cập nhật** — Trong mỗi phase, gửi tiến độ khi completed > 0 và (completed chia hết cho 100 hoặc completed bằng tổng episode). Mốc cuối chỉ gửi một lần. Gửi ngay sự kiện lỗi kèm RunKey và phase, không gán 100% cho lượt lỗi.

Kiểm tra với 50, 200 và 250 episode phải nhận lần lượt [50], [100, 200] và [100, 200, 250]. Bỏ qua snapshot 0 của M03. Kiểm tra sự kiện xen kẽ từ hai worker không cộng nhầm khóa và kết quả số học không đổi khi bật dashboard.

### T05.1 — Integration Readiness

[B02B](../../../plan_overview/lab/lab2/plan_overview.md#T05-1) · F09 · N10 · TC25

Đọc H04 và kiểm tra cấu hình, schema, chữ ký API, seed và hai D09 mẫu. Chạy từng trainer với cùng ngân sách ngắn, kiểm tra Q không chia sẻ vùng nhớ. Nếu hai trainer trả trường khác nhau, dừng ở biên D09 trước khi chạy lưới.

**Bằng chứng** — Chạy thử hai trainer trên H04 và đối chiếu D09.

### T05.2 — Greedy Evaluation Runner

**IMP-07** — Kiểm tra Q hữu hạn, đúng kích thước D01, hai dãy seed đủ độ dài và Q giữ nguyên sau đánh giá. Với mỗi i từ 1 đến 1.000, reset env theo eval_env_seeds[i−1], khởi tạo RNG theo eval_policy_seeds[i−1]. Dùng RNG đó suốt episode. F09 ghép D06 vào D10 với eval_index = episode = i.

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

**IMP-08 · Diagnostics** — Đọc max_abs_delta giữa các snapshot liên tiếp cùng visits và distinct_pairs. Độ ổn định thực nghiệm chưa chứng minh hội tụ. N13 tách rủi ro training và greedy. N14 giữ ba hướng kiểm tra tại bước 5 ở trên. Nếu xét thêm alpha quá lớn hoặc ngân sách học quá ngắn, ghi là giả thuyết cần thử đối chứng, tránh suy ra nguyên nhân chỉ từ đường reward.

**IMP-10 · Presentation** — Giữ N00–N09 và phong cách bảng HTML hiện có. N10–N15 đọc phiên đã xác minh, gọi module để tính và vẽ, không tự khởi chạy lại training. Gắn từng kết luận với bảng hoặc hình, chạy kernel mới và lưu output khi nghiệm thu.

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

**IMP-09 · Regression baseline** — Tại bf72f5b, pytest từ gốc repo lỗi collection do trùng test_contracts.py. Với --import-mode=importlib có 88 pass, 1 fail, 1 skip. R02 chọn đổi tên src/tests/test_contracts.py thành src/tests/test_contract_availability.py trong lab_2, giữ __tests__/test_contracts.py. R01 ghi nhận config/tests/test_experiment_config.py:10 đọc seed thay vì base_seeds. Sau xử lý chạy lại pytest mặc định từ gốc repo.

**D24 · R01 đã duyệt** — Trong `config/tests/test_experiment_config.py`, giữ so sánh hai cấu hình mặc định và thay `first.seed` bằng kiểm tra `first.base_seeds` khác rỗng, chỉ gồm số nguyên không âm và không trùng. Đối chiếu với validation tại `config/experiment_config.py`. Giữ nguyên API cấu hình. Kiểm tra lại bằng `python -m pytest src/lab/lab_2/config/tests/test_experiment_config.py -q`, sau đó chạy `python -m pytest src/lab/lab_2 -q` từ gốc repo sau khi xử lý R02.

Kiểm tra theo thứ tự unit → integration → tái lập 1/2/4 worker → toàn vẹn artifact và recovery → notebook → FINAL. Dùng test gọi API thật, kiểm tra Q trước/sau, seed, tie, khóa thiếu/trùng, file bị sửa cùng kích thước và điểm vẽ. Các test chỉ tự so tập hằng số không đủ bằng chứng.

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
- [x] Chạy kernel mới từ N00 đến N15, lưu output và kiểm tra diff các cell đã nhận.
- [x] Đối chiếu README module và danh mục test với code thực tế. Cập nhật hướng dẫn chạy và notebook sau clean run.
- [ ] Chuyển **FINAL** cho **Nhóm nghiệm thu** cùng phiên bản tích lũy, file thay đổi, lệnh chạy, kết quả, giới hạn và vấn đề còn mở.

[FINAL M05](../../../plan_before_process/lab/lab2/pre_process_thuong_m05.md#final) · E01 dùng 1.000 episode greedy/run, W = 500, 20.000 episode training/run và 4 worker. Đọc riêng tỷ lệ rơi hố và hết thời gian. TC29 đã đạt kiểm thử local ở §14.4 của biên bản FINAL.

Nếu đầu vào chưa đạt, ghi ví dụ tối thiểu tái hiện lỗi và giữ nguyên mốc hiện tại. Thay đổi API dùng chung cần review lại trước khi sửa.
