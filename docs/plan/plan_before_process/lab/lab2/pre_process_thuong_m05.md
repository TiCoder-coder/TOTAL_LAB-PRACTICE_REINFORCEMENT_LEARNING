# Lab 2 · Pre-process M05 · Thường · Evaluation, Comparison & Integration

- **Motivation/Background**: H04 đã bàn giao hai trainer. Hai demo cùng dùng seed 0 và decay 0.999 nên chưa đủ để so sánh đa seed hoặc đánh giá chính sách cuối.
- **Purpose**: Phạm Xuân Thường (ThuongFEAI) chuẩn bị B02B, B02C, C04, C05 và bàn giao FINAL cho nhóm nghiệm thu.
- **Overview Pipeline**: H04 → kiểm tra đầu vào → đánh giá greedy → lưu và đọc lại một cặp → benchmark local → 20 lượt chính thức → N10–N15 → FINAL.
- **Detailed Plan**: §1 Mốc tiếp nhận · §2 Phạm vi · §3 Thứ tự triển khai · §4 Thực nghiệm · §5 Notebook · §6 Kiểm thử · §7–13 Bằng chứng · §14 Biên bản FINAL.
- **References**: [Master Plan §10](../../../plan_overview/lab/lab2/plan_overview.md#sec-10) · [Plan Detail M05](../../../plan_detail/lab/lab2/plan_detail_thuong_m05.md) · [H04](pre_process_lac_m04.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-28T14:21:48+07:00
- **Last Updated**: 2026-12-28T20:40:36+07:00

[STATUS: ACTIVE]

**Giai đoạn 09B · Đã kiểm chứng artifact và phân tích theo seed.** Xem §9–10. Bảng §6 dành cho nghiệm thu chính thức. Chưa cập nhật notebook.

## 1. Hiện trạng và tiếp nhận H04

| Đầu vào | Bằng chứng đã có | Việc cần kiểm tra trước khi triển khai |
|---|---|---|
| Git | lab2.v6 tại 5c81d4f. So với bf72f5b, chỉ H04 thay đổi. Plan Detail M05 đã có chỉnh sửa local | Ghi HEAD và git status, giữ nguyên thay đổi ngoài phạm vi. Nếu trainer đổi, đối chiếu lại API và chạy thử trước khi tiếp tục |
| H01 · Nhật | [Config](../../../../../src/lab/lab_2/config/experiment_config.py), [factory](../../../../../src/lab/lab_2/src/environments/factory.py) và [contracts D01–D13](../../../../../src/lab/lab_2/src/contracts.py) | FrozenLake-v1, 4×4, slippery, 16 state, 4 action, reward mặc định. Ghi giới hạn bước thực tế từ inspect_env |
| H02 · Minh | [Policy](../../../../../src/lab/lab_2/src/policies/epsilon_greedy.py) và [history](../../../../../src/lab/lab_2/src/experiments/history.py) | Tái sử dụng choose_action và summarize. Không ghép lịch sử của nhiều seed vào một cửa sổ |
| H03 · Viên | [Q-learning](../../../../../src/lab/lab_2/src/algorithms/q_learning.py) và [loader N07](../../../../../src/lab/lab_2/src/algorithms/run_q_learning_demo.py) | M03 trả TrainingResult, callback khi chạy mới có mốc 0 |
| H04 · Lạc | [SARSA](../../../../../src/lab/lab_2/src/algorithms/sarsa.py) và [loader N09](../../../../../src/lab/lab_2/src/algorithms/run_sarsa_demo.py) | M04 trả cùng kiểu, callback đầu tiên sau episode 1. Trace N09 có hành động kế tiếp và hành động thực thi cùng bằng 2 |
| Demo | [N07](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/metrics/manifest.json) và [N09](../../../../../experiments/runs/20261228_035435_688472_sarsa_demo/metrics/manifest.json) mỗi bên 20.000 episode, 12/12 checksum khớp khi tiếp nhận | Giữ hai demo riêng. Dùng Q cuối của từng lượt mới cho đánh giá chính thức |

**Mốc kiểm tra cũ tại bf72f5b.** Bốn lượt thử 100 episode với seed 0, hai decay và hai trainer trả Q độc lập 16 × 4, 100 dòng history, 91 điểm với window 10. Các cell N01–N09 đã chạy trong một tiến trình Python. Kiểm tra kernel mới còn chờ TC32.

Pytest mặc định dừng khi thu thập test trùng tên. Với --import-mode=importlib có 88 pass, 1 fail, 1 skip. Đây là kết quả trước M05. Khi chạy lại cần ghi tên, lý do của mọi test bị bỏ qua và các lỗi mới.

## 2. Phạm vi file và trách nhiệm

Các liên kết trỏ đến source hiện tại. Test mới nằm trong [__tests__](../../../../../src/lab/lab_2/__tests__/).

| Thứ tự | File hoặc thư mục | Chức năng và điều kiện hoàn thành |
|---|---|---|
| 1 · D24 | [test_experiment_config.py](../../../../../src/lab/lab_2/config/tests/test_experiment_config.py) | Giữ so sánh hai cấu hình mặc định. Thay first.seed bằng kiểm tra base_seeds khác rỗng, toàn số nguyên không âm và duy nhất. Không thêm seed vào config |
| 2 · R02 | [src/tests/test_contract_availability.py](../../../../../src/lab/lab_2/src/tests/test_contract_availability.py) | Đã đổi tên từ test_contracts.py. Giữ [bộ test hợp đồng chính](../../../../../src/lab/lab_2/__tests__/test_contracts.py). Pytest mặc định phải thu thập đủ test |
| 3 · R06, D20 | [Gốc repo](../../../../../) và [requirements.txt](../../../../../src/lab/lab_2/requirements.txt) | Bổ sung .gitattributes theo §3.1. Kiểm tra tương thích, ghim phiên bản Rich và ghi lại runtime dùng thử |
| 4 · F08 | [evaluation/evaluate.py](../../../../../src/lab/lab_2/src/evaluation/evaluate.py) | evaluate_greedy(env, q, seeds) → chuỗi EpisodeResult. Kiểm tra bằng test_evaluation.py |
| 5 · F10 | [experiments/results.py](../../../../../src/lab/lab_2/src/experiments/results.py) | Ghi dữ liệu chung, read_manifest(run_path), load_runs(manifest, algorithm), load_evaluation(manifest). Kiểm tra bằng test_results.py |
| 6 · F09 | [experiments/comparison.py](../../../../../src/lab/lab_2/src/experiments/comparison.py) | run_comparison(config, *, max_workers=1) → RunManifest. compare_by_seed(all_runs, eval_rows) → ComparisonSummary nội bộ F09. Kiểm tra bằng test_comparison.py |
| 7 · D21–D23 | [visualization/terminal.py](../../../../../src/lab/lab_2/src/visualization/terminal.py) | Dashboard Rich ở tiến trình chính. Kiểm tra bằng test_visualization.py và test_comparison.py |
| 8 · F11 | [visualization/learning_curves.py](../../../../../src/lab/lab_2/src/visualization/learning_curves.py) | plot_learning_curves(series, decay) và plot_decay_comparison(series) trả Figure. Kiểm tra bằng test_visualization.py |
| 9 · F12 | [Notebook](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) và [README Lab 2](../../../../../src/lab/lab_2/README.md) | Thêm N10–N15, test_notebook.py và hướng dẫn chạy đã xác minh. Giữ phần tác giả N00–N09 |

## 3. Thứ tự triển khai và kiểm tra

### 3.1. T05.1 · Tích hợp trước khi chạy lưới

1. Từ gốc repo, xác nhận môi trường Python và phiên bản dependencies. Xử lý hai lỗi test ở §2 rồi chạy lại pytest mặc định. Ghi lỗi còn lại trước khi thử hai trainer.
2. Dùng Git attributes đặt text eol=lf cho JSON và JSONL, binary cho NPZ trong các thư mục metrics của [các phiên demo](../../../../../experiments/runs/) và dữ liệu từng khóa của phiên M05. Bao gồm manifest gốc M05. Chỉ áp dụng pattern cho các đường dẫn liên quan.
3. Dùng git check-attr và git diff để kiểm tra phạm vi. Kiểm tra lại 12 checksum trên checkout thử có core.autocrlf=true. Không thay cấu hình Git toàn cục, không ghi lại checksum để bỏ qua lỗi.
4. Tạo một cặp cùng seed và decay, dùng hai env mới. Kiểm tra D09 đúng khóa, cấu hình, lịch D02, số dòng, Q hữu hạn và không chia sẻ bộ nhớ. Snapshot cuối phải khớp Q cuối. Nếu lệch, báo khóa và trường sai rồi dừng trước benchmark.

### 3.2. T05.2 và T05.4 · Đánh giá greedy

- F09 đóng env training trong finally rồi mở env đánh giá riêng cùng D01. F09 chịu trách nhiệm đóng env cả khi F08 phát sinh lỗi.
- F08 kiểm tra kích thước Q, giá trị hữu hạn và độ dài hai dãy seed. Với mỗi episode i từ 1, reset bằng eval_env_seeds[i−1], tạo RandomState từ eval_policy_seeds[i−1] và dùng suốt episode. Chọn action bằng choose_action với ε = 0 và uniform_max. Không cập nhật Q.
- **R11 đã chốt** — M05 giữ RandomState tương thích M03–M04 và randint của M02. Ghi khác biệt với PCG64 trong Master Plan §04.4.2 vào thông tin tái lập. Giữ RNG nội bộ Gymnasium.
- Khi terminated, reward 1 là goal, reward 0 là hole, kể cả khi truncated cùng bật. Chỉ truncated với reward 0 là timeout. Giữ cả hai cờ. Từ chối kết quả không phù hợp reward mặc định.
- F08 trả D06. F09 ghép D03, eval_index = episode = i và đúng hai seed thành D10. Đối chiếu Q trước/sau, tổng ba kết cục và phát lại lượt đầu từ Q cuối.

### 3.3. T05.3 · Ghi dữ liệu và phục hồi từng RunKey

1. F09 tạo khóa (algorithm, decay_id, base_seed). Dùng replace(config, decays=(decay,), base_seeds=(base_seed,)) và build_seed_schedule cho từng lượt. Giữ lưới gốc trong D13. Mọi lượt bắt đầu từ Q mới.
2. Trong [experiments/runs](../../../../../experiments/runs/), tách phiên thử, benchmark và phiên chính. Với phiên chính, dùng tên kết thúc bằng _m05_comparison. Mỗi khóa có thư mục riêng theo thuật toán, decay và seed. F10 lưu Q cuối dạng NPZ, history, diagnostics và evaluation dạng JSONL UTF-8 LF. Bảo toàn float64.
3. Chỉ tiến trình chính cập nhật manifest. Ghi trạng thái partial, schema, revision, working tree, runtime, config, D01, D02, danh sách khóa, đường dẫn tương đối, kích thước và SHA-256 byte gốc. Biểu diễn mapping có khóa D03 bằng danh sách bản ghi, kiểm tra trùng trước khi dựng lại.
4. Đọc lại một cặp và đối chiếu D09, D10 với dữ liệu trong bộ nhớ trước khi mở rộng. Khi chạy đủ lưới, kiểm tra tập khóa, đúng thứ tự episode trong từng khóa, checksum, số dòng, seed và Q cuối. Thay manifest qua tệp tạm cùng thư mục. Chỉ chuyển complete sau khi mọi kiểm tra đạt.
5. Khi gián đoạn, giữ partial và khóa lỗi. Kiểm tra lại từng khóa theo revision, config, runtime và seed. Tái sử dụng khóa hợp lệ, chạy lại khóa thiếu hoặc hỏng từ đầu. Tách phiên nếu điều kiện thay đổi. API báo cáo từ chối partial. Không ghép checkpoint demo vào phiên chính.

### 3.4. D20–D23 · Dashboard local

| Thành phần | Quy tắc |
|---|---|
| Main process | Hiển thị phiên, cấu hình, kiểm tra đầu vào, ma trận, worker đang chạy, kết quả từng lượt, lỗi và tổng kết. Chỉ tăng số lượt hoàn tất sau khi xác minh artifact |
| Worker | Gửi RunKey, PID, phase, completed, total, thời gian và chỉ số cần hiển thị. Không gửi toàn bộ snapshot qua hàng đợi |
| Training | Bỏ mốc 0, đọc epsilon_used của dòng cuối, tính win rate trên tối đa 500 dòng gần nhất và ghi số mẫu. Epsilon trong snapshot đã dành cho lượt sau |
| Evaluation | Đếm riêng goal, hole, timeout. Cập nhật theo số D06 đã hoàn thành trong vòng lặp đánh giá |
| Nhịp gửi | Mỗi 100 episode và mốc cuối từng phase, tránh lặp mốc cuối chia hết cho 100. Gửi lỗi ngay cùng khóa và phase, không gán 100% cho lượt lỗi |

Dùng cùng logic tính tiến độ ở chế độ tuần tự và song song. Với 50, 200, 250 episode, các mốc lần lượt là [50], [100, 200], [100, 200, 250]. Kiểm tra hai worker gửi xen kẽ và trường hợp lỗi trước mốc đầu. Đo cả chi phí tạo snapshot mỗi episode khi bật callback.

## 4. Benchmark và thực nghiệm chính

Máy local Intel i5-8257U, 4 nhân vật lý, 8 CPU logic, 8 GiB RAM. Một worker chạy tuần tự. Với nhiều worker, ProcessPoolExecutor giao một RunKey cho mỗi tác vụ. Hàm worker đặt ở cấp module, có thể import khi macOS khởi tạo process. Các episode của cùng một Q-table luôn chạy tuần tự.

| Phiên | Workers | Khóa | Training/khóa | Evaluation/khóa | Kết quả |
|---|---:|---:|---:|---:|---|
| B01 | 1 | 4 | 2.000 | 1.000 | PASS |
| B02 | 2 | 4 | 2.000 | 1.000 | PASS |
| B03 | 4 | 4 | 2.000 | 1.000 | PASS |
| Chính thức | 4 | 20 | 20.000 | 1.000 | COMPLETE |

- B01–B03 cùng hai thuật toán, hai decay và seed 0. Tổng 36.000 episode. Ghi thời gian thực toàn phiên, thời gian từng phase, đỉnh RAM của nhóm process và speedup = T1/Tw. Giữ cùng cấu hình dashboard.
- Ghép theo khóa, so Q, history, diagnostics và evaluation với B01. Bỏ qua PID, timestamp và thứ tự hoàn tất. Nếu kết quả lệch, dừng để tìm nguyên nhân. Khi tương đương, chỉ tăng worker nếu nhanh hơn và RAM đáp ứng. Ghi lựa chọn cùng bằng chứng trước full run.
- Phiên chính dùng q_learning và sarsa, decay 0.999 và 0.9999, seed 0–4. Giữ α = 0.1, γ = 0.99, ε đầu 1.0, sàn 0.05, window 500, diagnostic_interval 1.000. Xác minh 400.000 D07, 20.000 D10, 20 mốc Q mỗi khóa. Loại dữ liệu demo và benchmark khỏi báo cáo.

## 5. T05.5–T05.10 · Notebook và kết luận

| Section | Công việc | Tiêu chí kiểm chứng |
|---|---|---|
| N10 · T05.5 | Đọc D13 complete, đối chiếu runtime N01. Tạo D12 cho toàn kỳ training, 1–500, 19.501–20.000 và toàn kỳ greedy | Đủ 20 khóa. Tổng reward bằng số goal. Báo mean_steps và tỷ lệ từng kết cục |
| N11 · T05.6 | So Q-learning và SARSA chung trục tại decay 0.999 | Mỗi đường 19.501 điểm. Tính lại từ history ở episode 500, 10.250, 20.000 |
| N12 · T05.7 | Hai ô theo thuật toán, cùng thang trục, mỗi ô so hai decay | Đọc cùng bảng greedy để phân biệt thay đổi khi khám phá và chất lượng policy cuối |
| N13 · T05.8 · C04 | So tỷ lệ rơi hố cùng goal và timeout cho training lẫn greedy | Ba chênh lệch cùng chiều có tổng 0 trước làm tròn. Giải thích chi phí khám phá và tác động của trượt |
| N14 · T05.9 · C05 | Xem nhiễu do trượt, độ phủ khám phá và lỗi TD | Mỗi giả thuyết có bằng chứng thuận, nghịch, cách xử lý và phép đo lại. Không suy ra nguyên nhân từ một đường reward |
| N15 · T05.10 | Tổng kết đường đi, max_abs_delta, visits, xu hướng thắng và giới hạn năm seed | Tách bằng chứng ổn định Q khỏi tuyên bố hội tụ hoặc tối ưu. Mỗi kết luận dẫn đến số liệu |

F09 giữ ComparisonSummary trong phạm vi M05. Ghép cùng phase, khoảng episode và seed. K08 lấy Q-learning trừ SARSA tại từng decay. K09 lấy 0.9999 trừ 0.999 theo từng thuật toán. Báo chênh lệch theo điểm phần trăm, trung bình, SD mẫu với ddof=1 và số cặp tăng, hòa, giảm. Dải ±1 SD giữa seed mô tả độ phân tán. Không ước lượng SD mẫu từ một seed.

## 6. Kiểm chứng và bàn giao FINAL

Chạy từ gốc repo sau khi được duyệt triển khai. Lệnh đầu cô lập R01, lệnh thứ hai kiểm tra collection và toàn bộ Lab 2 sau R02.

~~~bash
python -m pytest src/lab/lab_2/config/tests/test_experiment_config.py -q
python -m pytest src/lab/lab_2 -q -rs
~~~

| Kiểm tra | Bằng chứng cần lưu | Trạng thái M05 |
|---|---|---|
| TC25 | Hai trainer khởi tạo độc lập, D09 đúng cấu hình và seed | §8, §10 |
| TC21–23 | Q bất biến, hòa điểm, hai cờ cùng bật, ba outcome, từ chối Q sai shape hoặc không hữu hạn | test_evaluation.py · §14 |
| TC28–29 | Bắt khóa thiếu, thừa, trùng và gamma khác nhau. Đảo thứ tự kết quả vẫn ghép đúng | TC28 §8 · TC29 PASS §14.4 |
| TC31 | Mất file, sửa file cùng số byte, manifest partial, khởi động lại chỉ chạy khóa lỗi | test_results.py · §8, §13 |
| D20–D23 | Đúng mốc callback, cách ly worker, kết quả tương đương khi thay số worker | §8–9 |
| TC30 | Hai hình đúng dữ liệu, trục, nhãn, ba điểm đối chứng, SD giữa seed | §13–14 |
| TC10, TC14, TC27 | Đối chiếu TD và từ chối history sai thứ tự hoặc thiếu episode cuối | §8, §14 |
| TC32 | Kernel mới chạy N00–N15, lưu output, so diff phần nhận bàn giao, đủ C01–C05 | PASS · §11 |

- [x] **Giai đoạn 06** — Thường duyệt phạm vi, thứ tự và tiêu chí trên trước thay đổi source.
- [x] **Giai đoạn 07–08** — Ghi revision, file thay đổi, lệnh thực tế, kết quả test, benchmark và số worker được chọn.
- [x] **Giai đoạn 09** — Lưu manifest phiên chính, hai hình và notebook đã chạy. Mở lại kết quả từ artifact mà không training lại.
- [ ] **Giai đoạn 10** — Cập nhật hướng dẫn chạy đã kiểm chứng, báo test skip, giới hạn và lỗi còn mở. Thường bàn giao FINAL cho nhóm nghiệm thu.

## 7. Nhật ký triển khai Giai đoạn 07

Mốc 5c81d4f cùng thay đổi local chưa commit. Đã triển khai F08–F11, Rich 14.2.0, D20–D24 và [quy tắc Git](../../../../../.gitattributes). Chưa sửa N00–N09, chưa tạo dữ liệu báo cáo chính thức.

~~~bash
uv run --no-cache --with-requirements src/lab/lab_2/requirements.txt --python /usr/local/bin/python3 python -B -m pytest -p no:cacheprovider -q -rs src/lab/lab_2 --tb=short
~~~

- 100 passed, 1 skipped trong 28,06 giây. [Test M03](../../../../../src/lab/lab_2/__tests__/test_q_learning_workflow.py) dòng 168 bỏ qua do thiếu artifact cục bộ cũ. R01 và R02 đã qua pytest mặc định.
- [Greedy](../../../../../src/lab/lab_2/__tests__/test_evaluation.py) kiểm tra hòa điểm, ba kết cục, Q bất biến và Q không hợp lệ. [So sánh](../../../../../src/lab/lab_2/__tests__/test_comparison.py) kiểm tra 8 khóa × 18 episode học × 2 chế độ (1 và 2 worker), mỗi khóa đánh giá 4 lượt mỗi chế độ. Q, history, evaluation, visits và snapshot khớp. Đã thử ngắt SARSA và tiếp tục, giữ nguyên khóa Q-learning hợp lệ.
- [Lưu trữ](../../../../../src/lab/lab_2/__tests__/test_results.py) phát hiện thay đổi cùng kích thước, thiếu tệp và trạng thái partial. Kiểm tra checkout-index tạm với core.autocrlf=true trên macOS cho 12/12 checksum demo khớp.
- [Hiển thị](../../../../../src/lab/lab_2/__tests__/test_visualization.py) kiểm tra mốc 50/200/250, dữ liệu đường trung bình, dải SD và thiếu seed. Chưa nghiệm thu trực quan terminal hoặc notebook.

Lệnh benchmark dùng module src.lab.lab_2.src.experiments.comparison với --benchmark --workers N tại gốc repo. Dùng --resume kèm thư mục partial và cùng chế độ khi cần phục hồi.

## 8. Giai đoạn 08 · Kết quả kiểm thử và benchmark local

Mốc 5c81d4f cùng thay đổi local Giai đoạn 07. Cả ba manifest có cùng source_sha256 là 47881ca8bc16c28c95a3676b2112808358bfcf8546d2e6e22eadd2f05b126fff. Chạy tuần tự B01 → B02 → B03 với cấu hình §4 trong cùng môi trường uv tạm. Mỗi cấu hình đo một lần, tổng 24.000 episode học và 12.000 lượt greedy. Không đưa dữ liệu này vào N10–N15.

| Phiên | Worker | Thời gian thực (s) | Tăng tốc so với B01 | Đỉnh tổng RSS (MiB) | ID trong [kho phiên local](../../../../../experiments/runs/) |
|---|---:|---:|---:|---:|---|
| B01 | 1 | 26,126 | 1,00× | 51,24 | 20261228_145242_115481_m05_comparison |
| B02 | 2 | 16,149 | 1,62× | 213,39 | 20261228_145304_596784_m05_comparison |
| B03 | 4 | 13,026 | 2,01× | 289,31 | 20261228_145320_811482_m05_comparison |

Đo bằng perf_counter từ khi tạo tiến trình gọi comparison.main() đến khi tiến trình thoát, gồm khởi động, ghi, đọc lại và tổng hợp. Không tính cài dependencies. Lấy mẫu psutil mỗi khoảng 100 ms trên tiến trình chính và các tiến trình con. Tổng RSS có thể đếm trùng vùng nhớ chia sẻ và bỏ sót đỉnh ngắn. Git bỏ qua ba thư mục benchmark local.

### Thời gian theo RunKey

Mỗi ô ghi số giây **training / evaluation** của hai lời gọi tương ứng, gồm callback. Các worker chạy đồng thời nên không cộng các ô để suy ra thời gian thực.

| Thuật toán · decay · seed 0 | B01 | B02 | B03 |
|---|---|---|---|
| Q-learning · 0.999 | 3,357 / 2,541 | 4,026 / 2,995 | 5,669 / 2,936 |
| Q-learning · 0.9999 | 2,218 / 3,383 | 2,401 / 2,875 | 3,403 / 3,583 |
| SARSA · 0.999 | 3,200 / 2,346 | 4,275 / 2,718 | 5,120 / 3,064 |
| SARSA · 0.9999 | 2,126 / 1,236 | 2,654 / 1,430 | 3,211 / 2,099 |

### Bằng chứng và quyết định

- Cả ba manifest complete, đủ 4 khóa mỗi phiên. Đọc lại qua F10 và ghép theo RunKey. B02 và B03 khớp chính xác B01 về lịch seed, Q cuối, toàn bộ history, từng EvaluationRow và mọi trường QDiagnostic.
- Pytest từ gốc repo theo §7 đạt 100 pass, 1 skip trong 21,67 giây. Cùng lý do bỏ qua test M03 đã nêu ở §7.
- Kiểm tra Rich riêng bằng terminal giả lập 120 cột, 4 PID, 250 episode học và 150 lượt greedy mỗi khóa. Quan sát mốc học 100/200/250, mốc đánh giá 100/150 và tổng 4/4. Đường dẫn dài xuống dòng. Dữ liệu kiểm tra giao diện được dọn sau khi chạy.
- **Chọn 4 worker cho Giai đoạn 09** vì thời gian giảm 19,3% so với 2 worker và dữ liệu khớp. Mức RAM và tốc độ trên 20.000 episode mỗi khóa chưa đo. Theo dõi áp lực bộ nhớ khi chạy dài. Nếu cần giảm tải, dùng 2 worker với cùng cấu hình và cơ chế phục hồi partial.

## 9. Giai đoạn 09A · Full Training

[Manifest local](../../../../../experiments/runs/20261228_160001_715441_m05_comparison/manifest.json) · lab2.v6 · 5c81d4f cùng thay đổi local. Source SHA-256 trùng §8. Git ignore thư mục phiên khoảng 54 MiB. Lệnh dưới đây tạo phiên mới, chỉ cần đọc manifest để dùng lại kết quả.

~~~bash
python -B -u -m src.lab.lab_2.src.experiments.comparison --workers 4
~~~

Runner kết thúc mã 0, manifest complete, failure null, xác minh nội bộ 20/20 khóa. Tổng 400.000 episode training và 20.000 lượt greedy. Thời gian toàn tiến trình 973,60 giây gồm đọc lại và tổng hợp, ngoài thời gian cài dependencies. Đỉnh tổng RSS 298,08 MiB theo mẫu khoảng 250 ms của process chính và con.

| Greedy · trung bình 5 seed | Decay | Goal | Hole | Timeout | Bước trung bình |
|---|---:|---:|---:|---:|---:|
| Q-learning | 0.999 | 66,44% | 26,86% | 6,70% | 40,13 |
| Q-learning | 0.9999 | 69,26% | 18,96% | 11,78% | 45,81 |
| SARSA | 0.999 | 72,50% | 19,16% | 8,34% | 42,69 |
| SARSA | 0.9999 | 68,84% | 24,44% | 6,72% | 39,87 |

Kết quả của runner được đối chiếu độc lập ở §10.

## 10. Giai đoạn 09B · Kiểm chứng độc lập và thống kê

**Đạt kiểm chứng dữ liệu của phiên §9.** Đọc trực tiếp JSONL và NPZ, không gọi loader F10 hoặc compare_by_seed để tính lại các bảng. Giữ nguyên toàn bộ 5 seed. Không training lại và không ghi đè artifact.

| Hạng mục | Kết quả |
|---|---|
| Manifest | Khớp revision, dấu kiểm source, Python 3.12.7, NumPy 2.4.6, Gymnasium 1.2.3, config, lịch seed và 20 khóa |
| Artifact | Đúng 80 đường dẫn, kích thước và SHA-256 khớp manifest |
| Training | 400.000 dòng đúng thứ tự, epsilon, số bước, outcome, reward và cờ kết thúc |
| Diagnostics | 400 mốc đúng shape, số lần ghé lũy kế khớp tổng bước, tính lại max_abs_delta và distinct_pairs. 20 Q cuối khớp snapshot cuối |
| Greedy | 20.000/20.000 lượt tái chạy khớp số bước, reward, terminated, truncated và kết cục. Không lưu chuỗi trạng thái để so từng bước |

Tái chạy trực tiếp Gymnasium với map 4×4, slippery và giới hạn 100 bước. Mỗi lượt dùng env_seed và policy_seed đã đối chiếu với D02. Tại mỗi bước lấy một mẫu random trước khi dùng RandomState.choice trên tập action cực đại để giữ đúng thứ tự tiêu thụ RNG của M02 khi ε = 0. So sánh từng episode với D10. Phép kiểm tra này xác nhận policy đánh giá lại được trên cùng runtime, chưa kiểm chứng việc huấn luyện lại từ đầu.

### Kết quả theo từng nhóm

Q là Q-learning, S là SARSA. Tỷ lệ tính bằng %, số bước tính theo episode. Mỗi ô là trung bình ± SD mẫu giữa 5 seed, không phải khoảng tin cậy.

| Giai đoạn | Nhóm | Goal | Hole | Timeout | Bước |
|---|---|---|---|---|---|
| 1–500 | Q 0.999 | 2.28 ± 0.66 | 97.72 ± 0.66 | 0.00 ± 0.00 | 8.22 ± 0.16 |
| 1–500 | Q 0.9999 | 1.36 ± 0.38 | 98.64 ± 0.38 | 0.00 ± 0.00 | 7.67 ± 0.23 |
| 1–500 | S 0.999 | 2.20 ± 0.95 | 97.80 ± 0.95 | 0.00 ± 0.00 | 7.89 ± 0.15 |
| 1–500 | S 0.9999 | 1.52 ± 0.52 | 98.48 ± 0.52 | 0.00 ± 0.00 | 7.59 ± 0.29 |
| 19.501–20.000 | Q 0.999 | 52.20 ± 3.32 | 42.12 ± 3.33 | 5.68 ± 0.81 | 38.46 ± 1.04 |
| 19.501–20.000 | Q 0.9999 | 31.08 ± 2.05 | 67.52 ± 1.73 | 1.40 ± 0.42 | 28.11 ± 0.97 |
| 19.501–20.000 | S 0.999 | 52.64 ± 2.72 | 43.08 ± 3.04 | 4.28 ± 1.89 | 36.04 ± 2.47 |
| 19.501–20.000 | S 0.9999 | 30.08 ± 3.83 | 69.32 ± 4.18 | 0.60 ± 0.51 | 24.06 ± 0.93 |
| Training | Q 0.999 | 48.27 ± 0.29 | 47.18 ± 0.68 | 4.55 ± 0.44 | 34.39 ± 0.69 |
| Training | Q 0.9999 | 13.06 ± 0.31 | 86.65 ± 0.26 | 0.29 ± 0.06 | 16.76 ± 0.11 |
| Training | S 0.999 | 46.80 ± 0.40 | 49.84 ± 0.99 | 3.36 ± 0.64 | 32.46 ± 0.95 |
| Training | S 0.9999 | 12.05 ± 0.19 | 87.85 ± 0.19 | 0.10 ± 0.01 | 14.76 ± 0.07 |
| Greedy | Q 0.999 | 66.44 ± 11.70 | 26.86 ± 14.83 | 6.70 ± 3.40 | 40.13 ± 5.79 |
| Greedy | Q 0.9999 | 69.26 ± 7.42 | 18.96 ± 3.59 | 11.78 ± 3.91 | 45.81 ± 3.56 |
| Greedy | S 0.999 | 72.50 ± 1.37 | 19.16 ± 3.38 | 8.34 ± 2.26 | 42.69 ± 1.46 |
| Greedy | S 0.9999 | 68.84 ± 7.52 | 24.44 ± 10.53 | 6.72 ± 3.21 | 39.87 ± 5.98 |

### Chênh lệch ghép cặp theo seed

K08 lấy Q trừ S tại cùng decay. K09 lấy 0.9999 trừ 0.999 trong cùng thuật toán. Đơn vị là điểm phần trăm. Các cột seed và số cặp dương/bằng/âm áp dụng cho Goal.

| Giai đoạn | Hiệu | 0 | 1 | 2 | 3 | 4 | ΔGoal ± SD | Dương/bằng/âm | ΔHole ± SD | ΔTimeout ± SD |
|---|---|---|---|---|---|---|---|---|---|---|
| 1–500 | K08 0.999 | +0.20 | -0.20 | +0.40 | -0.80 | +0.80 | 0.08 ± 0.61 | 3/0/2 | -0.08 ± 0.61 | 0.00 ± 0.00 |
| 1–500 | K08 0.9999 | +0.00 | -0.40 | -0.40 | -0.20 | +0.20 | -0.16 ± 0.26 | 1/1/3 | 0.16 ± 0.26 | 0.00 ± 0.00 |
| 1–500 | K09 Q | -1.00 | -0.20 | -0.60 | -1.20 | -1.60 | -0.92 ± 0.54 | 0/0/5 | 0.92 ± 0.54 | 0.00 ± 0.00 |
| 1–500 | K09 S | -0.80 | +0.00 | +0.20 | -1.80 | -1.00 | -0.68 ± 0.81 | 1/1/3 | 0.68 ± 0.81 | 0.00 ± 0.00 |
| 19.501–20.000 | K08 0.999 | +5.20 | +1.80 | -8.80 | -2.40 | +2.00 | -0.44 ± 5.40 | 3/0/2 | -0.96 ± 6.10 | 1.40 ± 1.44 |
| 19.501–20.000 | K08 0.9999 | -1.20 | -0.60 | +5.00 | +2.40 | -0.60 | 1.00 ± 2.64 | 2/0/3 | -1.80 ± 3.04 | 0.80 ± 0.72 |
| 19.501–20.000 | K09 Q | -25.80 | -21.00 | -17.60 | -20.80 | -20.40 | -21.12 ± 2.95 | 0/0/5 | 25.40 ± 3.14 | -4.28 ± 0.77 |
| 19.501–20.000 | K09 S | -19.40 | -18.60 | -31.40 | -25.60 | -17.80 | -22.56 ± 5.82 | 0/0/5 | 26.24 ± 7.07 | -3.68 ± 2.01 |
| Training | K08 0.999 | +1.29 | +1.52 | +1.54 | +1.10 | +1.88 | 1.47 ± 0.29 | 5/0/0 | -2.66 ± 0.63 | 1.19 ± 0.37 |
| Training | K08 0.9999 | +1.16 | +0.81 | +1.28 | +1.41 | +0.36 | 1.00 ± 0.42 | 5/0/0 | -1.20 ± 0.39 | 0.20 ± 0.06 |
| Training | K09 Q | -34.61 | -35.44 | -35.41 | -35.02 | -35.56 | -35.21 ± 0.39 | 0/0/5 | 39.47 ± 0.57 | -4.26 ± 0.49 |
| Training | K09 S | -34.48 | -34.72 | -35.16 | -35.32 | -34.05 | -34.74 ± 0.52 | 0/0/5 | 38.01 ± 1.09 | -3.26 ± 0.64 |
| Greedy | K08 0.999 | +0.00 | -28.60 | +1.20 | +1.50 | -4.40 | -6.06 ± 12.82 | 2/1/2 | 7.70 ± 16.67 | -1.64 ± 4.24 |
| Greedy | K08 0.9999 | +1.80 | +0.50 | -1.20 | +1.00 | +0.00 | 0.42 ± 1.12 | 3/1/1 | -5.48 ± 7.07 | 5.06 ± 6.81 |
| Greedy | K09 Q | +0.10 | +9.90 | -1.20 | +0.00 | +5.30 | 2.82 ± 4.68 | 3/1/1 | -7.90 ± 11.38 | 5.08 ± 6.84 |
| Greedy | K09 S | -1.70 | -19.20 | +1.20 | +0.50 | +0.90 | -3.66 ± 8.76 | 3/0/2 | 5.28 ± 12.82 | -1.62 ± 4.46 |

### K10 · Độ biến động của Q

Đo max |Q mới − Q trước| trên 64 phần tử mỗi 1.000 episode, mốc đầu so với bảng 0. Mỗi nhóm 5 mốc được lấy trung bình trong từng seed trước khi tổng hợp giữa seed. Cột cuối là khoảng số cặp state/action đã ghé ở mốc 20.000.

| Nhóm | 1–5k | 6–10k | 11–15k | 16–20k | Riêng mốc 20k | Cặp đã ghé |
|---|---|---|---|---|---|---|
| Q 0.999 | 0.3351 ± 0.0175 | 0.2137 ± 0.0107 | 0.2089 ± 0.0196 | 0.2167 ± 0.0273 | 0.2063 ± 0.0328 | 44–44 |
| Q 0.9999 | 0.3105 ± 0.0164 | 0.2069 ± 0.0238 | 0.2210 ± 0.0188 | 0.2229 ± 0.0187 | 0.2310 ± 0.0583 | 44–44 |
| S 0.999 | 0.3756 ± 0.0496 | 0.1807 ± 0.0198 | 0.1726 ± 0.0222 | 0.1702 ± 0.0104 | 0.1507 ± 0.0502 | 44–44 |
| S 0.9999 | 0.2407 ± 0.0295 | 0.1882 ± 0.0334 | 0.1678 ± 0.0180 | 0.1686 ± 0.0234 | 0.1433 ± 0.0150 | 44–44 |

### Greedy theo từng seed

| Thuật toán | Decay | Seed | Goal (%) | Hole (%) | Timeout (%) | Bước |
|---|---|---|---|---|---|---|
| q_learning | 0.999 | 0 | 72.6 | 18.8 | 8.6 | 42.541 |
| q_learning | 0.999 | 1 | 46.1 | 51.9 | 2.0 | 30.568 |
| q_learning | 0.999 | 2 | 73.7 | 17.2 | 9.1 | 43.361 |
| q_learning | 0.999 | 3 | 73.0 | 17.4 | 9.6 | 45.143 |
| q_learning | 0.999 | 4 | 66.8 | 29.0 | 4.2 | 39.034 |
| q_learning | 0.9999 | 0 | 72.7 | 17.6 | 9.7 | 43.313 |
| q_learning | 0.9999 | 1 | 56.0 | 25.3 | 18.7 | 52.056 |
| q_learning | 0.9999 | 2 | 72.5 | 16.5 | 11.0 | 44.581 |
| q_learning | 0.9999 | 3 | 73.0 | 17.4 | 9.6 | 45.143 |
| q_learning | 0.9999 | 4 | 72.1 | 18.0 | 9.9 | 43.958 |
| sarsa | 0.999 | 0 | 72.6 | 18.8 | 8.6 | 42.541 |
| sarsa | 0.999 | 1 | 74.7 | 15.3 | 10.0 | 43.627 |
| sarsa | 0.999 | 2 | 72.5 | 16.5 | 11.0 | 44.581 |
| sarsa | 0.999 | 3 | 71.5 | 22.6 | 5.9 | 41.872 |
| sarsa | 0.999 | 4 | 71.2 | 22.6 | 6.2 | 40.849 |
| sarsa | 0.9999 | 0 | 70.9 | 22.9 | 6.2 | 40.134 |
| sarsa | 0.9999 | 1 | 55.5 | 42.8 | 1.7 | 29.484 |
| sarsa | 0.9999 | 2 | 73.7 | 17.2 | 9.1 | 43.361 |
| sarsa | 0.9999 | 3 | 72.0 | 21.3 | 6.7 | 42.402 |
| sarsa | 0.9999 | 4 | 72.1 | 18.0 | 9.9 | 43.958 |

### Kết luận phục vụ N11–N15

- Với decay 0.999, SARSA đạt 72,50% và SD thấp nhất (1,37 điểm %). Hai thuật toán mỗi bên thắng hai cặp và hòa một. Ở seed 1, SARSA hơn 28,60 điểm %, đóng góp 5,72 trong 6,06 điểm % chênh lệch trung bình. Chỉ để kiểm tra độ nhạy, nếu bỏ cặp này hiệu trung bình SARSA trừ Q còn 0,425 điểm %. Báo cáo chính giữ đủ năm cặp.
- Ở decay 0.9999, Q-learning hơn 0,42 điểm % Goal, ít Hole hơn 5,48 điểm % nhưng nhiều Timeout hơn 5,06 điểm %. Trong training, Q-learning có tỷ lệ Hole thấp hơn SARSA ở cả hai decay. C04 cần nói rõ giai đoạn và loại rủi ro.
- Cả bốn nhóm tăng Goal từ 500 episode đầu tới 500 episode cuối. Tại cuối training, ε còn khoảng 0,1353 với decay 0.9999 và 0,05 với decay 0.999. Cần phân biệt hành vi còn khám phá với đánh giá greedy.
- 44 cặp đã ghé tương ứng 11 ô có thể hành động × 4 hướng. Độ phủ không cho biết mỗi cặp được thăm đủ thường xuyên. Q vẫn biến động ở mốc cuối, chưa đủ cơ sở khẳng định hội tụ hoặc tối ưu.

## 11. 09C–09D · Tích hợp E01

Phiên `20261228_160001_715441_m05_comparison` dùng Slippery ON khi học và đánh giá. N10 đối chiếu manifest và phiên bản runtime trước khi đọc kết quả. N11–N14 dựng sáu hình từ dữ liệu đã xác minh. N15 tái hiện lượt greedy đầu của từng khóa và đối chiếu reward, số bước, kết cục cùng hai cờ kết thúc. Dữ liệu gốc chỉ lưu kết quả episode nên phép đối chiếu này không xác nhận từng bước trung gian.

TC32 chạy từ kernel mới bằng Python 3.12.7 với requirements của Lab 2. Notebook có 36 cell, giữ nguyên 19 cell đầu so với HEAD, đủ C01–C05 và sáu PNG 1755 × 985. Kiểm thử Lab 2 đạt 101 passed, 1 skipped do thiếu artifact gốc của M03. Cấu hình kernel cũ ghi Python 3.11.16. Ở mốc 09D, E01 còn nằm ngoài Git. Xem §12 để chạy phiên hiện tại.

[Notebook](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) nhúng [bảng tương tác](../../../../../src/lab/lab_2/notebook/policy.html) vào N15. Nếu trình xem chặn JavaScript, mở file HTML riêng. OFF chỉ mô phỏng trên Q học với ON. E02–E04 chưa thực hiện.

## 12. 09E.6 · Runtime và khả năng tái lập E01

- Kernel [Lab 2](../../../../../src/lab/lab_2/README.md) dùng Python 3.12.7, tên đăng ký `rl-lab2-312`. Manifest giữ nguyên thông tin training. N10 kiểm tra phiên bản khi đọc và cảnh báo nếu khác bản vá Python 3.12. Kiểm tra khi resume vẫn áp dụng quy tắc gốc.
- Phiên E01 có 81 file, tổng cộng 56.068.444 byte. Đã kiểm tra SHA-256 manifest, checksum và kích thước 80 file dữ liệu. Đối chiếu từng byte của 81 file với Git index. Chỉ stage E01, `.gitignore` và `.gitattributes`. Chưa commit hoặc push.
- Hai lượt chạy đủ 42 cell trên macOS dùng kernel mới. Bản kiểm tra thứ hai dùng source Lab 2 hiện tại và 99 file dữ liệu xuất từ index, gồm 18 file demo và 81 file E01. Bản sao không có thư mục .git riêng. Đã xác nhận module nạp từ bản sao, đủ 20.000 episode greedy và output N15 giống bản gốc. Đây là kiểm tra local trước commit. Chưa thử Windows hoặc clone từ remote.
- Bộ test Lab 2 đạt 107 passed và 1 skipped do thiếu artifact lịch sử của M03. Demo M03 đang dùng ở N07 đã tải được. Bước tiếp theo là 09E.7.

## 13. 09E.7 · Kiểm định toàn bộ notebook

Codex kiểm tra trên macOS tại 2026-12-28T20:00:32+07:00. Nhánh `lab2.v6`, HEAD `5c81d4f` và các thay đổi local chưa commit. SHA-256 của [notebook](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) là `92c8a3548b2a507bf5ffdb879213fd9922997cd3e9b542cbd14196de94ad552a`.

| Phạm vi | Bằng chứng |
|---|---|
| Thực thi | nbclient 0.11.0, kernel mới rl-lab2-312, Python 3.12.7. Tất cả 15 code cell trong 42 cell cho output trùng bản lưu. |
| Đề Lab 2 | Trang 1–3 đối chiếu N02–N15. C01–C05 ở N07, N09, N05, N13, N14. Hình 2 so sánh hai thuật toán với Slippery ON, Hình 4 so sánh hai epsilon decay. |
| Tính toàn vẹn | Đối chiếu 81 file E01 với Git index, kiểm tra manifest và checksum. Tái hiện đủ 20.000 episode bằng evaluate_greedy, kết quả trùng từng dòng và Q-table giữ nguyên. |
| Số liệu | Kiểm tra 400.000 episode training, 20 × 19.501 cửa sổ trượt độ dài 500 và 400 snapshot. Tính lại trung bình, SD mẫu, chênh lệch ghép cặp và tỷ lệ theo kết cục. Bảng 10.3 cho Q-learning 66,44% và 69,26%, SARSA 72,50% và 68,84% theo thứ tự decay 0.999 và 0.9999. |
| Trình bày | 15 bảng M05, 7 hình, 76 biểu thức KaTeX và 44 liên kết. Bản dựng HTML trong Chrome ở 1180 và 390 px không tràn ngang toàn trang. Thử Slippery OFF và Replay trong iframe. Chưa kiểm tra trực tiếp giao diện VS Code. |
| Kiểm thử | `.venv-lab2/bin/python -B -m pytest -q -rs -p no:cacheprovider src/lab/lab_2 --tb=short` đạt 107 passed, 1 skipped. Test M03 tại test_q_learning_workflow.py dòng 168 thiếu history cũ ngày 27/12. N07 dùng demo mới, chạy thành công. |

**Kết luận kỹ thuật** · Đủ bằng chứng chuyển sang xem xét Giai đoạn 10. Tỷ lệ về đích tăng giữa cửa sổ đầu và cuối. Các snapshot và replay chưa chứng minh hội tụ hay tối ưu. Chưa nghiệm thu FINAL, chưa kiểm tra bản clone remote. Source và notebook chưa được stage. E02–E04 vẫn tạm hoãn.

<a id="final"></a>

## 14. Giai đoạn 10 · Biên bản FINAL M05

**28/12/2026 · TC29 đạt local · Chờ nhóm nghiệm thu.** Codex kiểm tra kỹ thuật local trên `lab2.v6`, HEAD `5c81d4f` kèm thay đổi chưa commit. Phạm Xuân Thường phụ trách M05. Người nhận là nhóm Lab 2. Chưa có xác nhận của nhóm.

### 14.1. Hồ sơ đối chiếu

- [Tiêu chí §19](../../../plan_overview/lab/lab2/plan_overview.md#sec-19) · [Checklist M05](../../../plan_detail/lab/lab2/plan_detail_thuong_m05.md#accept) · Đầu vào H01–H04 tại §1, phạm vi file tại §2 và §7.
- [Manifest E01](../../../../../experiments/runs/20261228_160001_715441_m05_comparison/manifest.json) · 4 worker, Slippery ON, Q-learning và SARSA × hai decay × seed 0–4. Mỗi khóa có 20.000 episode training và 1.000 episode greedy độc lập. Lịch seed và đường dẫn nằm trong manifest.
- [Notebook](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) · 42 cell, giữ đủ 19 ID từ HEAD. SHA-256 `92c8a3548b2a507bf5ffdb879213fd9922997cd3e9b542cbd14196de94ad552a`. N11 Hình 2 so sánh thuật toán, N12 Hình 4 so sánh decay. Kết quả clean kernel, 15 bảng, 7 hình và C01–C05 tại §13.
- [Hướng dẫn runtime](../../../../../src/lab/lab_2/README.md) · Dùng Python 3.12.7 và kernel `rl-lab2-312` theo §12. Mở notebook và chạy từ đầu để đọc artifact. Muốn tạo phiên khác, xem [Experiments](../../../../../src/lab/lab_2/src/experiments/README.md).

### 14.2. Kiểm tra chéo số liệu

Đọc riêng seed 1. Cột training đếm số lần về đích ở episode 9.751–10.250, gồm cả hai đầu. Cột greedy dùng toàn bộ evaluation của seed này. Cột cuối tổng hợp năm tỷ lệ greedy với SD mẫu tính theo điểm phần trăm.

| Thuật toán | Decay | Training / 500 | Greedy / 1.000 | Trung bình ± SD |
|---|---|---:|---:|---:|
| Q-learning | 0.999 | 273 | 461 | 66,44% ± 11,70 |
| SARSA | 0.999 | 274 | 747 | 72,50% ± 1,37 |
| Q-learning | 0.9999 | 56 | 560 | 69,26% ± 7,42 |
| SARSA | 0.9999 | 51 | 555 | 68,84% ± 7,52 |

Ở decay 0.999, Q-learning trừ SARSA đạt −28,60 điểm phần trăm tại seed 1 và −6,06 điểm trên trung bình năm seed. Thứ tự trung bình đảo chiều ở 0.9999. Năm seed chưa đủ để suy rộng thành ưu thế tuyệt đối. Dữ liệu chưa chứng minh hội tụ hoặc đường đi tối ưu.

### 14.3. Kiểm thử và điều kiện đóng

Từ root repo, chạy `.venv-lab2/bin/python -B -m pytest -q -rs -p no:cacheprovider src/lab/lab_2 --tb=short`. Kết quả 107 đạt, 1 bỏ qua tại [test workflow M03](../../../../../src/lab/lab_2/__tests__/test_q_learning_workflow.py#L168) do thiếu artifact lịch sử. Demo N07 hiện tại đã chạy ở §13. TC30 kiểm tra riêng hai hàm vẽ với W = 2, chuỗi [1, 0, 0] cho hai điểm (2, 0.5) và (3, 0).

**TC29 trước 10A · PARTIAL · M05 phụ trách.** Dùng cấu hình trong [test so sánh](../../../../../src/lab/lab_2/__tests__/test_comparison.py), đổi gamma của lượt đầu (Q-learning, 0.999, seed 0) thành 0.8. [compare_by_seed](../../../../../src/lab/lab_2/src/experiments/comparison.py#L162) lấy cấu hình đầu làm chuẩn và dừng ở seed 1 với thông báo `incompatible training conditions`. Test chỉ bắt ValueError. Thông báo chưa nêu gamma và khóa được báo chưa chắc là khóa sửa sai. Trước khi đóng TC29, kiểm tra cả hai thứ tự, yêu cầu nêu tên trường và hai giá trị xung đột. Chỉ quy lỗi cho một khóa khi có cấu hình chuẩn độc lập.

Git đang stage 81 file E01 và hai quy tắc Git. Source, notebook và tài liệu còn thay đổi ngoài index. Chưa kiểm chứng bằng clone mới hoặc trên Windows. E02–E04 tạm hoãn. Nhóm ghi người nhận, revision bàn giao và quyết định sau khi review.

### 14.4. Giai đoạn 10A · TC29 PASS local

Ngày 28/12/2026, M05 áp dụng phương án B trong comparison.py. Kiểm tra các trường chung theo thứ tự lưới, nhóm các khóa theo từng giá trị xung đột. Đối chiếu riêng decay và base seed với RunKey, lịch seed và độ dài history. Giữ nguyên API. Nếu mọi run cùng sai một giá trị, cần đối chiếu manifest để phát hiện.

- REG01–09 dùng test hiện có và bốn ca pytest mới trong test_comparison.py. Bốn ca mới thất bại trước sửa. Sau sửa chạy lại lệnh §14.3 đạt 111 ca, bỏ qua một ca lịch sử M03 như trước.
- REG10 kiểm tra trực tiếp E01, 20 run và 20.000 dòng greedy. SHA-256 của repr(ComparisonSummary) trên cùng runtime trước và sau sửa đều là `cc7ced3e3b65e99d8f514b7ec519de20f5fa055858491a9a883c2c72f81d36eb`. Đảo thứ tự run vẫn cho kết quả bằng nhau.
- Thứ tự bàn giao đã điều chỉnh theo chủ nhiệm M05. Review 10C, chuẩn bị commit và push 10D, sau khi push thành công mới clone revision từ remote vào sandbox để kiểm tra 10B và chốt nghiệm thu.
