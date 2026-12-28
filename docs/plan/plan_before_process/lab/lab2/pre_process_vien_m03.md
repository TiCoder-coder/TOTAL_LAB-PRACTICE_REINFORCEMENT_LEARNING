# Lab 2 · Pre-process M03 · Viên · Q-learning

- **Motivation/Background**: Viên nhận H02 từ Minh trên nhánh tích lũy để triển khai Q-learning và bàn giao H03 cho Lạc. Cần ghi rõ trạng thái source thực tế và cách dùng RNG đã chốt trước khi viết trainer.
- **Purpose**: Xác định đầu vào, quyết định đã chốt, phạm vi file, hợp đồng thực thi và kiểm chứng của M03.
- **Overview Pipeline**: Kiểm tra H02 và môi trường → chốt cách dùng policy → chốt quy tắc thực nghiệm → triển khai F06, test, N06–N07 → kiểm chứng và bàn giao H03.
- **Detailed Plan**: §1 Hiện trạng và đầu vào; §2 Quyết định thực thi; §3 Phạm vi file; §4 Hợp đồng và thứ tự triển khai; §5 Kiểm chứng và điều kiện bàn giao.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md), [Plan Detail M03](../../../plan_detail/lab/lab2/plan_detail_vien_m03.md), [Pre-process M02](pre_process_minh_m02.md), [quy trình agent](../../../../../.agents/rules/AGENT_AI.md), [quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-27T23:42:46+07:00
- **Last Updated**: 2026-12-28T07:28:37+07:00

---

**[STATUS: ACTIVE]** · READY_FOR_H03_RECEIVER_REVIEW. Đã hoàn tất sáu lượt cải thiện, run demo v2 20.000 episode và review N00–N07. H03 sẵn sàng cho Lạc kiểm tra tiếp nhận; còn lỗi test H01 đã ghi riêng. Chưa merge vào `main`.

## 1. Hiện trạng và đầu vào

| Mục | Bằng chứng đã kiểm tra |
|---|---|
| Git | Nhánh `lab2.v4` tạo từ `lab2.v3` tại `dcae39acbd9d99ab940ed216abb20eb73a487ad44e62dc089e1e258cf192a411`; working tree sạch trước khi triển khai M03. |
| Runtime | Python 3.11.16 trong `venv/` bị Git ignore; [requirements](../../../../../src/lab/lab_2/requirements.txt) đã cài đúng phiên bản. `pip check` và import H01–H02 đạt. |
| H01 | [Config và seed schedule](../../../../../src/lab/lab_2/config/experiment_config.py), [contracts](../../../../../src/lab/lab_2/src/contracts.py) và [environment factory](../../../../../src/lab/lab_2/src/environments/factory.py) đã hiện diện. |
| H02 | [Policy](../../../../../src/lab/lab_2/src/policies/epsilon_greedy.py), [history](../../../../../src/lab/lab_2/src/experiments/history.py) và [notebook N00–N05](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) đã hiện diện. Test H01–H02: **25 passed**. N00–N05: năm code cell chạy từ kernel sạch, không có error output. |
| Test toàn Lab 2 | **36 passed, 1 failed**. [Test cấu hình cũ](../../../../../src/lab/lab_2/config/tests/test_experiment_config.py) gọi `ExperimentConfig.seed` không tồn tại; config hiện có `base_seeds`. Lỗi này thuộc đầu vào M01, chưa được sửa trong lượt M03. |
| Output cũ | N01 đã lưu phiên bản Python 3.12.10 / Gymnasium 1.4.0; runtime Lab 2 vừa kiểm chứng dùng Python 3.11.16 / Gymnasium 1.2.3. N02–N05 có HTML output trùng với lượt chạy kiểm chứng. |
| Bước 4 M03 | Đã thêm helper `_update_q` trong [q_learning.py](../../../../../src/lab/lab_2/src/algorithms/q_learning.py) và [test_q_learning.py](../../../../../src/lab/lab_2/__tests__/test_q_learning.py). Bộ H01–H02 cộng test bước 4: **34 passed**; chưa chạy lại toàn suite vốn có một lỗi config đã biết. |
| Bước 5 M03 | Đã thêm `train_q_learning` trong [q_learning.py](../../../../../src/lab/lab_2/src/algorithms/q_learning.py). Bộ H01–H02 cộng test M03: **40 passed**. Smoke FrozenLake thật 5 episode: history đủ 5, Q shape `(16, 4)`, diagnostics tại episode 2, 4, 5; cả 5 lượt đều rơi hố nên không dùng để kết luận hiệu suất. |

Không coi nhãn `DRAFT · NOT_RUN` còn lưu trong [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) là bằng chứng source H01–H02 chưa tồn tại. Đối chiếu code và test thực tế theo từng mốc.

## 2. Quyết định thực thi

### 2.1. H02 RNG đã chốt cho lượt Viên

- Giữ nguyên [API `choose_action(q, state, epsilon, rng)` của Minh](../../../../../src/lab/lab_2/src/policies/epsilon_greedy.py). Dùng `np.random.RandomState(seeds.train_policy_seed)` một lần cho mỗi RunKey; không dùng RNG toàn cục hoặc `random.Random`.
- Smoke với `train_policy_seed=3964924996` từ H01: 1.000 lần khám phá chỉ trả action 0–3, 1.000 lần khai thác chọn được hai action hòa điểm 1 và 2, hai RNG mới cùng seed cho cùng chuỗi action và Q không đổi.
- [Master Plan §04.4.2](../../../plan_overview/lab/lab2/plan_overview.md#sec-04) đề xuất `Generator` với `PCG64`. Quyết định dùng `RandomState` theo yêu cầu người dùng thay đổi chuỗi RNG so với đề xuất này. Ghi khác biệt ở H03 để Lạc và Thường dùng cùng loại RNG khi gọi policy. Không diễn giải kết quả từ hai loại RNG như cùng một lượt tái lập.
- Giữ `train_env_seed` tách khỏi `train_policy_seed`; không dùng evaluation seed để chọn action trong training.

### 2.2. Bước 3 đã chốt trước implementation

| Quyết định | Cách thực hiện đã chốt | Tác động |
|---|---|---|
| DEC02 · timeout | Theo [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md#sec-16): `terminated=True` ưu tiên, kể cả khi `truncated=True`, nên target bằng reward. Nếu chỉ `truncated=True`, dùng bootstrap từ state cuối khi `config.bootstrap_on_timeout=True`, rồi dừng episode; nếu cờ config là `False`, target bằng reward rồi dừng. | TC18–TC20 phải kiểm tra cả hai chế độ timeout và trường hợp hai cờ cùng bật. |
| DEC07 · ngân sách N07 | Lượt minh họa M03 chạy **20.000 episode**, một decay và một base seed. Chọn `decay=0.999`, `base_seed=0` từ [config hiện có](../../../../../src/lab/lab_2/config/experiment_config.py); giữ `window=500`, `diagnostic_interval=1000`, `is_slippery=True`, reward mặc định. | Đây là một lượt minh họa độc lập, không cộng vào ma trận 20 lượt chính thức do M05 phụ trách. Ghi rõ seed, cấu hình, runtime và RunKey trong output. |
| N07 và script | Theo [rule chạy training](../../../../../.agents/rules/LOGGING_CHECKPOINT_RULES.md#sec-1), script của M03 gọi `train_q_learning` và tự lưu kết quả. Người dùng đã chốt tự chạy lệnh trong terminal; N07 chỉ hiển thị lệnh và đọc thư mục run được chỉ định, không tự gọi script khi Run All. | Cách này khác câu “N07 gọi trainer” trực tiếp trong [Plan Detail M03](../../../plan_detail/lab/lab2/plan_detail_vien_m03.md) và quyết định cũ “N07 gọi script”; ghi rõ khác biệt khi bàn giao. |

Lượt smoke với ít episode chỉ kiểm tra lifecycle và tính tái lập, không thay thế lượt N07 20.000 episode. Không đổi mặc định của config H01; bên gọi tạo cấu hình một decay và một base seed cho demo. Không dùng kết quả demo để tự chỉnh tham số sau khi nhìn output.

## 3. Phạm vi file dự kiến của M03

| Loại | Vị trí | Dự kiến thực hiện |
|---|---|---|
| Source F06 và script demo | [q_learning.py](../../../../../src/lab/lab_2/src/algorithms/q_learning.py), [run_q_learning_demo.py](../../../../../src/lab/lab_2/src/algorithms/run_q_learning_demo.py) | Trainer và CLI demo đã có; CLI v2 chạy cấu hình chốt, ghi checkpoint sau mỗi episode, tự lưu output và hỗ trợ resume. |
| Test M03 | [test_q_learning.py](../../../../../src/lab/lab_2/__tests__/test_q_learning.py) | Đã kiểm TC10–TC13, terminal, hai chế độ timeout, lượt lặp cùng seed, Q giữ qua episode và mốc D08. Đã thêm [test workflow](../../../../../src/lab/lab_2/__tests__/test_q_learning_workflow.py) cho persistence, trace, validator và resume. |
| Notebook F12 | [lab2_frozenlake.ipynb](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) | N06 fixture V03 và N07 run demo dùng [renderer riêng của Viên](../../../../../src/lab/lab_2/src/algorithms/q_learning_renderer.py), kế thừa theme/bảng dùng chung. N00–N07 đã chạy từ kernel mới; 7 code cell không lỗi. |
| Output demo | [quy tắc runs](../../../../../.agents/rules/LOGGING_CHECKPOINT_RULES.md#sec-2), [Git ignore](../../../../../.gitignore) | Script tạo run mới với manifest, history, Q, diagnostics và checkpoint. Riêng [run mẫu v2 hoàn tất](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/) được thêm có chọn lọc vào Git để N07 đọc ngay sau khi pull; các run khác tiếp tục bị ignore. |
| Hướng dẫn | [algorithms/README.md](../../../../../src/lab/lab_2/src/algorithms/README.md), [notebook/README.md](../../../../../src/lab/lab_2/notebook/README.md), [__tests__/README.md](../../../../../src/lab/lab_2/__tests__/README.md) | README thuật toán và notebook đã cập nhật renderer, cách chạy và giới hạn. |

Các file M03 đã triển khai, gồm cả [checkpoint store](../../../../../src/lab/lab_2/src/algorithms/q_learning_checkpoint.py) và [validator](../../../../../src/lab/lab_2/src/algorithms/q_learning_artifacts.py). Không sửa [policy của Minh](../../../../../src/lab/lab_2/src/policies/epsilon_greedy.py), [history của Minh](../../../../../src/lab/lab_2/src/experiments/history.py), [config H01](../../../../../src/lab/lab_2/config/experiment_config.py), [contracts H01](../../../../../src/lab/lab_2/src/contracts.py), [factory H01](../../../../../src/lab/lab_2/src/environments/factory.py), plan của thành viên khác hoặc [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) trong lượt M03. Không merge vào `main`.

## 4. Hợp đồng và thứ tự triển khai dự kiến

1. **Config và RunKey:** Nhận một decay và một base seed cho lượt M03; dựng `RunKey("q_learning", decay_id, seeds.base_seed)` theo [quy tắc ghép chung](../../../plan_overview/lab/lab2/plan_overview.md#sec-04). Từ chối seed, decay hoặc kích thước không khớp thay vì chọn ngầm một phần tử trong lưới.
2. **Phép cập nhật:** Nhận D04 `Transition`, đọc `old_q` và hàng kế tiếp trước khi ghi. Nếu `terminated` hoặc chỉ `truncated` với `config.bootstrap_on_timeout=False`, target bằng reward. Trường hợp còn lại dùng reward cộng `gamma * max(Q[next_state, :])`. Trả D05 `UpdateTrace`; chỉ ghi một ô `Q[state, action]`.
3. **Vòng huấn luyện:** Gọi [policy H02](../../../../../src/lab/lab_2/src/policies/epsilon_greedy.py) với RNG đã chốt; reset env ở đầu episode, giữ Q và RNG qua các episode, dừng khi `terminated` hoặc `truncated`, ghi D06/D07 sau mỗi episode rồi mới giảm ε. Bên gọi sở hữu việc đóng env.
4. **Diagnostics D08/D09:** Ghi visits theo (state, action), snapshot Q và visits bằng bản sao độc lập tại mốc chẩn đoán và episode cuối; `TrainingResult.q_table` khớp snapshot cuối. Không kết luận hội tụ chỉ từ delta Q nhỏ nếu chưa quan sát goal và độ phủ.
5. **Script và N06–N07:** Người dùng chạy CLI 20.000 episode và script tự lưu output riêng. N06 trình bày V03 và công thức off-policy. N07 đọc run do người dùng chỉ định, hiển thị seed, decay, ngân sách, Q và diagnostics; phân biệt fixture tính tay với kết quả thực nghiệm. Không tạo runner so sánh hay đánh giá greedy thuộc M05.

## 5. Kiểm chứng và điều kiện bàn giao

| Gate | Cách kiểm tra | Điều kiện đạt |
|---|---|---|
| H02 giữ ổn định | Chạy lại test H01–H02 và smoke `RandomState` sau khi thêm F06 | Không thay đổi hành vi policy, history; action hợp lệ và tái lập. |
| Số học một bước | TC10–TC13 và V03 | `target=0.72`, `td_error=0.52`, `new_q=0.46`; sai trục max, self-loop và gamma bằng 0 được phát hiện. |
| Episode lifecycle | TC18–TC20, kiểm tra hai cờ cùng bật và timeout | Không step sau khi dừng; terminal không bootstrap; timeout theo DEC02 đã chốt. |
| Seed và kết quả | TC25 và lượt ngắn cùng config/seed/runtime | History, Q, diagnostics trùng; Q không reset giữa episode; RunKey và snapshot cuối đúng. |
| Script và notebook | Chạy CLI demo, sau đó N00–N07 từ kernel sạch bằng môi trường Lab 2 | Script tạo run mới, kết quả đọc lại được; notebook không có training loop, không error output hoặc hidden state; N00–N05 được đối chiếu trước khi lưu. |
| H03 → Lạc | Ghi revision, file thay đổi, lệnh chạy, kết quả test/notebook, RNG, config và vấn đề còn mở | Lạc tái hiện được V03 và đọc D09 của lượt ngắn. |

Không dùng evaluation seed hay kết quả evaluation để điều chỉnh trainer; giữ ranh giới giữa training và đánh giá theo [Test Firewall](../../../../rule_for_human%26AI/rule_code/rule_code.md#rule-076). Lỗi test `ExperimentConfig.seed` đã ghi ở §1 được báo riêng, không sửa trong file của Viên và không khai báo toàn suite đạt.

**Bằng chứng bước 6–7 ban đầu (run v1 lưu đối chiếu):** Người dùng chạy `venv/bin/python -m src.lab.lab_2.src.algorithms.run_q_learning_demo`; artifact nằm trong [thư mục run local](../../../../../experiments/runs/20261227_173019_822815_q_learning_d0999_seed0/). Run đủ 20.000 episode, runtime Python 3.11.16, Gymnasium 1.2.3, NumPy 2.4.6, Q shape `(16, 4)`. Kết quả: 9.573 goal, 9.553 hole, 874 timeout; tỉ lệ goal ở cửa sổ 500 episode cuối 0.548. Có 20 diagnostics, mốc cuối episode 20.000, 44 cặp state–action được thăm. N00–N07 đã chạy trong kernel mới bằng Python 3.11; bảy code cell hoàn tất, không có error output. N07 đọc đúng artifact đã có, không khởi chạy training. N06/N07 hiện dùng renderer HTML có cùng style N01/N02; output notebook đã được cập nhật sau clean run. Đây là run demo một seed, không thay thế đánh giá M05.

### H03 · Nội dung bàn giao cho Lạc

- **API F06:** `train_q_learning(env, config, seeds) -> TrainingResult`; bên gọi sở hữu và đóng environment. H02 được gọi với `np.random.RandomState(train_policy_seed)` theo quyết định M03; không đổi API của Minh.
- **N06/V03:** fixture kiểm chứng `target=0.72`, `td_error=0.52`, `new_q=0.46`; không phải kết quả huấn luyện.
- **N07/demo v2 hiện tại:** [run local](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/), `q_learning`, `decay=0.999`, `base_seed=0`, `train_env_seed=2968811710`, `train_policy_seed=3964924996`, 20.000 episode, FrozenLake 4×4 slippery, `window=500`, `diagnostic_interval=1000`. Kết quả 9.573 goal, 9.553 hole, 874 timeout; Q `(16,4)`; 44 state–action pairs; goal rate cuối cửa sổ 500 là 0.548.
- **Đường dẫn chia sẻ:** [run v2 hoàn tất](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/) gồm [manifest](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/metrics/manifest.json) và đủ tám output mà `load_demo` yêu cầu, được đưa lên nhánh `lab2.v4`. Lạc pull nhánh là có thể đọc lại N07; không cần huấn luyện lại Q-learning chỉ để xem demo. Artifact được giữ nguyên, gồm metadata đường dẫn interpreter trên máy Viên.
- **Giới hạn:** run hiện tại là một seed demo, không phải kết quả M05; CLI v2 có checkpoint/resume, còn run v1 cũ không thể resume. H02 RNG là `RandomState` theo quyết định người dùng.
- **Checkpoint đã kiểm chứng:** run v2 có `last.npz`, `best.npz`, log, journal, trace và registry. Có 20.001 dòng commit episode 0–20.000. Q trong last khớp Q cuối; best ở episode 13.639 có rolling training goal rate 0.598, không phải greedy evaluation. Gọi resume trên run đã complete giữ nguyên history, diagnostics và checkpoint.
- **Trạng thái chuyển giao:** code và bằng chứng chạy đạt điều kiện review H03. Lạc cần kiểm tra V03, D09 và cùng runtime trước khi xác nhận nhận bàn giao; không tự coi bên nhận đã duyệt.

**Revision và file bàn giao.** Base revision của nhánh `lab2.v4` là `dcae39acbd9d99ab940ed216abb20eb73a487ad44e62dc089e1e258cf192a411`. Revision bàn giao là commit chứa hồ sơ này trên `lab2.v4` (kiểm tra bằng `git log -1 --format=%H`). Danh sách dưới đây là source và tài liệu; [run mẫu v2](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/) được chia sẻ riêng trong cùng nhánh.

| Nhóm | File | Nội dung nhận bàn giao |
|---|---|---|
| Trainer | [q_learning.py](../../../../../src/lab/lab_2/src/algorithms/q_learning.py) | `_update_q`, `train_q_learning` và D09 `TrainingResult` dùng chung. |
| Chạy và đọc demo | [run_q_learning_demo.py](../../../../../src/lab/lab_2/src/algorithms/run_q_learning_demo.py) | CLI 20.000 episode, `--resume`, `load_demo`. |
| Lưu trạng thái | [q_learning_checkpoint.py](../../../../../src/lab/lab_2/src/algorithms/q_learning_checkpoint.py) | Journal, log, checkpoint mỗi episode và khôi phục. |
| Kiểm tra artifact | [q_learning_artifacts.py](../../../../../src/lab/lab_2/src/algorithms/q_learning_artifacts.py) | Kiểm tra tính nhất quán của history, diagnostics, Q và trace. |
| Trình bày | [q_learning_renderer.py](../../../../../src/lab/lab_2/src/algorithms/q_learning_renderer.py), [notebook](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) | N06 fixture V03 và N07 đọc artifact; source N00–N05 giữ nguyên. |
| Test | [test_q_learning.py](../../../../../src/lab/lab_2/__tests__/test_q_learning.py), [test_q_learning_workflow.py](../../../../../src/lab/lab_2/__tests__/test_q_learning_workflow.py) | Số học, lifecycle, seed, trace, artifact và resume. |
| Hướng dẫn | [algorithms README](../../../../../src/lab/lab_2/src/algorithms/README.md), [notebook README](../../../../../src/lab/lab_2/notebook/README.md), [test README](../../../../../src/lab/lab_2/__tests__/README.md), [hồ sơ M03](pre_process_vien_m03.md) | Cách chạy, kết quả, giới hạn và checklist này. |

**Checklist để Lạc tiếp nhận H03:**

1. Dùng Python 3.11 và các [dependency được ghim](../../../../../src/lab/lab_2/requirements.txt). Từ thư mục gốc, chạy `venv/bin/python -m pytest -q -p no:cacheprovider src/lab/lab_2/__tests__/test_q_learning.py src/lab/lab_2/__tests__/test_q_learning_workflow.py --import-mode=importlib`; đối chiếu [test V03](../../../../../src/lab/lab_2/__tests__/test_q_learning.py) với `0.72 / 0.52 / 0.46`. Bộ toàn Lab 2 hiện còn một test H01 cũ lỗi `ExperimentConfig.seed`, không gộp lỗi đó vào kết luận test M03.
2. Kiểm tra [D09 `TrainingResult`](../../../../../src/lab/lab_2/src/contracts.py) có `run_key`, `config`, `seeds`, `q_table`, `history`, `q_diagnostics`; dùng API ba đối số của [trainer](../../../../../src/lab/lab_2/src/algorithms/q_learning.py) cho một lượt ngắn. Đối chiếu Q shape `(16, 4)`, số episode và mốc diagnostics với [test lifecycle](../../../../../src/lab/lab_2/__tests__/test_q_learning.py). Environment do bên gọi đóng.
3. Mở [notebook](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) bằng kernel Python 3.11 có đúng dependency; `rl-lab2` là tên kernel đã đăng ký trên máy Viên, máy khác có thể cần đăng ký riêng. N06 phải có fixture V03; N07 chỉ đọc [run mẫu đã chia sẻ](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/) và kiểm tra checksum, không huấn luyện. Nếu muốn tự tái lập 20.000 episode, chạy [CLI](../../../../../src/lab/lab_2/src/algorithms/run_q_learning_demo.py) từ root rồi đổi `RUN_DIR` sang thư mục mới được in ra; không ghi đè run mẫu. Output đã lưu trong notebook là bằng chứng của lượt chạy ở máy Viên, không thay thế kiểm chứng độc lập trên máy Lạc.
4. Khi viết SARSA theo [Plan Detail M04](../../../plan_detail/lab/lab2/plan_detail_lac_m04.md), tái dùng config, seed schedule, policy và D09; khởi tạo Q riêng, không lấy Q demo của Viên làm điểm bắt đầu hoặc import thuật toán Q-learning. Policy RNG đã chốt là `RandomState`; V04 dùng action kế tiếp thực tế, còn V03 dùng max hàng kế tiếp. Đánh giá greedy nhiều seed thuộc M05.
5. Xác nhận đã đọc giới hạn checkpoint và kết quả: `best.npz` chọn theo **training** rolling goal rate; `last.npz` dùng để resume. Demo một seed và 54,8% goal ở 500 episode cuối không chứng minh hiệu suất greedy, hội tụ hay tối ưu. Chỉ đánh dấu H03 đã nhận sau khi Lạc xác nhận các mục trên; hiện trạng vẫn là **ready for receiver review**.

## 6. Review cải thiện và gate H03 hiện tại

| Lượt | Bằng chứng | Trạng thái |
|---|---|---|
| 1 · checkpoint mỗi episode | Real FrozenLake bị ngắt ở episode 0/7/10/25, giữa bước và lỗi atomic commit; resume cho history, Q, visits, diagnostics, best checkpoint khớp chạy liền. Checkpoint dùng NPZ không pickle và JSON, journal được kiểm hash/offset; log có rotation. | Đạt code/test |
| 2 · đường dẫn và loader | N07 chạy từ root và thư mục notebook; thiếu run hiện hướng dẫn. Test từ chối history đảo thứ tự/thiếu, epsilon/outcome sai, visits/K10 sai, partial và checksum lỗi. | Đạt |
| 3 · K10/K11 | Sửa nhãn cặp được cập nhật trong khoảng, goal theo khoảng; argmax dùng đúng phép so bằng của H02, độ phủ bỏ terminal/unreachable. Giải thích dao động Q và training goal rate khác greedy evaluation. | Đạt với artifact v2 |
| 4 · C01 | Test 400 episode có trace action kế tiếp dưới max, phép tính đúng; ngắt episode 177 rồi resume cho trace và Q khớp chạy liền. So 100 episode đầu với run cũ: history khớp. | Đạt với trace demo v2 |
| 5 · demo v2 | Theo yêu cầu mới nhất “kiểm tra và chạy giúp tôi”, agent đã chạy CLI đủ 20.000 episode (seed 0, decay 0.999), khoảng 158 giây. Toàn bộ history, Q và diagnostics trùng chính xác run v1; đủ checkpoint/log/trace/registry. | Đạt |
| 6 · review/handoff | Toàn Lab 2: 72 passed, 1 failed kế thừa H01. Clean-run N00–N07 hai cwd, 7 HTML output, không lỗi. Source N00–N05 trùng HEAD. | Đạt phạm vi Viên; sẵn sàng Lạc review |

**Tính đúng của bài:** V03, target một bước và quy tắc timeout đã đạt test. Artifact cũ vẫn có 9.573 goal, 9.553 hole, 874 timeout, tổng visits/steps 681.915, K10 tính lại khớp 20 mốc. Tỉ lệ goal đầu/cuối cửa sổ training là 1,8%/54,8% (+53 điểm phần trăm); không kết luận greedy performance, hội tụ lý thuyết hoặc tối ưu. Trace demo v2 thật nằm ở episode 365, bước 14: transition 10 → 14 qua action 0; r=0, Q cũ=0, max Q(s′)=0.1, action thực tế kế tiếp 0 có Q=0. Target=0.099, TD error=0.099, Q mới=0.0099. Vì target dùng max thay Q của action kế tiếp, ví dụ minh họa off-policy đúng nghĩa.

**Khác biệt so với plan gốc:** N07 chỉ đọc artifact; người dùng đã ủy quyền agent chạy CLI ở lượt cuối. Không huấn luyện trong notebook. RNG policy dùng RandomState theo quyết định đã duyệt. Checkpoint tabular dùng NPZ/JSON thay Torch, không có optimizer/scheduler; best chọn theo training rolling goal rate và last mới là nguồn resume. Các khác biệt này không đổi target, config hay D09. Không triển khai F08–F11 hoặc đánh giá greedy của M05. Nội dung master/detail và source H01/H02 giữ nguyên.

**Lệnh tái hiện từ root:**

```bash
venv/bin/python -m src.lab.lab_2.src.algorithms.run_q_learning_demo
```

Nếu bị gián đoạn ở một run mới, dùng `--resume "<run_dir>"`. Không sửa source/config/runtime trong khi run dở dang; resume sẽ từ chối identity khác. Run cũ v1 không có trạng thái RNG để resume, cần tạo run v2 mới. N07 trỏ đến [run v2 hoàn tất đã chia sẻ](../../../../../experiments/runs/20261228_000310_961760_q_learning_demo/). N00–N07 đã clean-run từ root và thư mục notebook: bảy code cell, bảy HTML output, không error hoặc output lặp. Source N00–N05 không đổi so với base revision. Các run mới vẫn bị Git ignore; không ghi đè run mẫu và không merge vào `main`.

### Đối chiếu cuối với Plan Detail Viên

| Task | Bằng chứng hiện tại | Kết luận |
|---|---|---|
| T03.1–T03.4 | V03, self-loop, gamma 0, max đúng hàng, một ô Q đổi; N06 tách fixture khỏi training | Đạt |
| T03.5 | API ba đối số trả D09; giữ Q/RNG qua episode, history đúng epsilon và seed | Đạt |
| T03.6 | Terminal ưu tiên, timeout theo DEC02, không step sau dừng; unit tests xác minh target | Đạt |
| T03.7 | 20 snapshot độc lập, K10 tính lại đúng, visits/steps 681.915, bản đồ greedy và nhận xét ba khoảng cuối | Đạt |
| T03.8 / C01 | N06 có V03, N07 có trace thật episode 365 và phép thay số; không kết luận tối ưu/hội tụ từ một run | Đạt |
| Acceptance H03 | Test phần Viên đạt; tổng Lab 2 72 passed/1 failed kế thừa H01. Notebook clean-run, README và đường dẫn hợp lệ | Sẵn sàng bên nhận review, lỗi H01 được công bố |

**Vấn đề còn mở ngoài M03:** [test H01](../../../../../src/lab/lab_2/config/tests/test_experiment_config.py) vẫn gọi thuộc tính `seed` không tồn tại; cần chủ phần H01 xử lý. Chưa có đánh giá greedy nhiều seed hoặc kiểm chứng tối ưu; đây là các phép đánh giá thuộc M05, không phải kết quả đã chứng minh từ demo này. Nhãn DRAFT/NOT_RUN trong master/detail gốc chưa được chỉnh theo yêu cầu giữ nguyên các plan đó. Không còn blocker kỹ thuật M03 đã tái hiện trong phạm vi test và artifact hiện tại.
