# Lab 2 · Pre-process M04 · Lạc · SARSA

- **Motivation/Background**: Lạc tiếp nhận bàn giao H03 từ Viên trên nhánh tích lũy `lab2.v4` để triển khai thuật toán on-policy TD control (SARSA) độc lập với Q-learning và bàn giao H04 cho Thường.
- **Purpose**: Chốt đầu vào H03, quy tắc thực thi on-policy SARSA, phạm vi file M04, kiểm chứng `TC14–TC20`, `TC25` và kết quả thực thi `N08–N09`.
- **Overview Pipeline**: Kiểm tra H03 → cài đặt `sarsa.py` (F07) → kiểm thử `test_sarsa.py` (`TC14–TC20`, `TC25`) → bổ sung `N08–N09` trên notebook → chạy sạch `N00–N09` → bàn giao H04 cho Thường.
- **Detailed Plan**: §1 Hiện trạng & tiếp nhận H03; §2 Quyết định thực thi; §3 Phạm vi file M04; §4 Kiểm chứng & kết quả; §5 Bàn giao H04 cho Thường.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md), [Plan Detail M04](../../../plan_detail/lab/lab2/plan_detail_lac_m04.md), [Pre-process M03](pre_process_vien_m03.md).
- **Created**: 2026-12-28T10:15:00+07:00
- **Last Updated**: 2026-12-28T13:44:00+07:00

---

**[STATUS: ACTIVE]** · READY_FOR_H04_RECEIVER_REVIEW. Nhánh làm việc `lab2.v5` tạo từ `origin/lab2.v4` (`5379d95`). Toàn bộ regression test Lab 2 (`__tests__`, `policies/tests`, `experiments/tests`): **77 passed, 1 skipped** (`test_sarsa.py`: **17 passed**).

## 1. Hiện trạng & tiếp nhận H03

| Mục | Kết quả kiểm tra |
|---|---|
| Git | Nhánh `lab2.v5` tách từ `origin/lab2.v4` tại commit `5379d95`; working tree sạch trước khi triển khai M04. |
| H01–H02 | `experiment_config.py`, `contracts.py`, `factory.py`, `epsilon_greedy.py`, `history.py`, `html_visualize/` có đủ và giữ nguyên. |
| H03 | `q_learning.py`, `test_q_learning.py`, `test_q_learning_workflow.py` và demo N07 (`experiments/runs/20261228_000310_961760_q_learning_demo/`) có mặt đầy đủ. |
| Ranh giới | M04 chỉ dùng chung F01–F05 (`experiment_config`, `contracts`, `epsilon_greedy`, `factory`, `html_visualize`); **không import `q_learning`** vào `sarsa.py`. |

## 2. Quyết định thực thi đã chốt

- **RNG policy**: Thống nhất dùng `np.random.RandomState(seeds.train_policy_seed)` theo quyết định đã chốt ở H03 để hai thuật toán Q-learning và SARSA cùng hệ RNG khi M05 so sánh.
- **DEC02 (Terminal & Timeout)**:
  - Khi `terminated=True` (kể cả khi `truncated=True` cùng bật): không bootstrap, `next_action=None`, `target = reward`.
  - Khi chỉ `truncated=True`: nếu `config.bootstrap_on_timeout=True`, chọn `next_action` thêm đúng 1 lần trước khi ghi Q (`T+1` lần gọi policy cho `T` bước `env.step`), cập nhật Q rồi dừng episode; nếu `False`, không chọn `next_action`, `target = reward`.
- **Tái sử dụng action kế tiếp (`T04.4`)**: Sau `env.reset()` chọn `a` đầu tiên; trong vòng bước chọn `a'` trên bảng Q **chưa bị sửa** (kể cả self-loop `s' == s`), cập nhật `Q[s, a]`, rồi gán `(s, a) <- (s', a')` mà không gọi lại policy ở bước tiếp theo.
- **Ngân sách & cách chạy N09 (20.000 episode + artifact)**: Demo M04 chạy **20.000 episode** (`decay=0.999`, `base_seed=0`, `window=500`, `diagnostic_interval=1000`, `is_slippery=True`) thông qua CLI `python -m src.lab.lab_2.src.algorithms.run_sarsa_demo` (hỗ trợ `--resume`), lưu artifact + checkpoint tại `experiments/runs/20261228_035435_688472_sarsa_demo/` với checksum chuẩn hóa LF/CRLF. Cell `N09` chỉ đọc artifact đã kiểm chứng qua `load_sarsa_demo` và hiển thị qua `sarsa_renderer.py` (không tự huấn luyện lại khi Run All, không đọc manifest của Q-learning và không sửa cell `N00–N07`). *(Ghi nhận khác biệt nhỏ so với câu “N09 gọi `train_sarsa`” trong plan detail gốc, thống nhất theo mô hình artifact của M03/H03.)*

## 3. Phạm vi file của M04

| Loại | Đường dẫn | Nội dung |
|---|---|---|
| Source F07 | [sarsa.py](../../../../../src/lab/lab_2/src/algorithms/sarsa.py) | `_update_sarsa`, `train_sarsa(env, config, seeds, trace_observer=None, *, episode_callback=None, resume_state=None) -> TrainingResult` |
| CLI & Artifact | [run_sarsa_demo.py](../../../../../src/lab/lab_2/src/algorithms/run_sarsa_demo.py) | CLI demo 20.000 episode, checkpoint/resume (`last.npz`, `best.npz`) và `load_sarsa_demo` kiểm chứng SHA-256 (LF/CRLF safe) |
| Renderer N08–N09 | [sarsa_renderer.py](../../../../../src/lab/lab_2/src/algorithms/sarsa_renderer.py) | Render HTML cho V04 (`N08`), KPIs, learning curve 2 ô, lưới 4×4 mũi tên policy, trace 2 bước, D08 và Q-table (`N09`) |
| Artifact 20k | [20261228_035435_688472_sarsa_demo](../../../../../experiments/runs/20261228_035435_688472_sarsa_demo/) | Run demo 20.000 episode hoàn tất (9 file: `metrics/`, `checkpoints/`, `logs/`) chia sẻ sẵn cho `N09` |
| Demo tương tác | [sarsa_live_demo.html](../../../../../src/lab/lab_2/reports/sarsa_live_demo.html) | Trang HTML tương tác xem agent SARSA bước trực tiếp trên lưới 4×4 |
| Test M04 | [test_sarsa.py](../../../../../src/lab/lab_2/__tests__/test_sarsa.py) | `TC14–TC20`, `TC25`, self-loop, validation, artifact save/load/checksum & renderer (**17 passed**) |
| Notebook F12 | [lab2_frozenlake.ipynb](../../../../../src/lab/lab_2/notebook/lab2_frozenlake.ipynb) | Bổ sung `N08` (SARSA Theory + V04) và `N09` (đọc artifact SARSA 20k + learning curve + C02) |
| README | `algorithms/README.md`, `__tests__/README.md`, `notebook/README.md` | Cập nhật tài liệu M04 khớp code & artifact thực tế |
| Pre-process | `pre_process_lac_m04.md` | Hồ sơ chuẩn bị & bàn giao H04 cho Thường |


## 4. Kiểm chứng & kết quả thực tế

| Gate | Lệnh / Phạm vi | Kết quả |
|---|---|---|
| H03 (Viên) | `python -m pytest -q -p no:cacheprovider src/lab/lab_2/__tests__/test_q_learning.py src/lab/lab_2/__tests__/test_q_learning_workflow.py --import-mode=importlib` | **35 passed, 1 skipped** |
| M04 SARSA (`TC14–TC20`, `TC25`, artifact & renderer) | `python -m pytest -v -p no:cacheprovider src/lab/lab_2/__tests__/test_sarsa.py --import-mode=importlib` | **17 passed** (`0.75s`) |
| Demo 20.000 episode (`run_sarsa_demo.py`) | `experiments/runs/20261228_035435_688472_sarsa_demo/` (`manifest`, `history.jsonl`, `diagnostics.jsonl`, `q_table.npz`, `trace.json`, `checkpoints/last.npz`, `best.npz`, `logs/training.log`) | Đạt (~26s, checksum LF/CRLF safe) |
| Fixture V04 (`N08`) | `a'=1` → `target=0.18, td_error=-0.02, new_q=0.19`; `a'=2` → `target=0.72, td_error=0.52, new_q=0.46` | Đạt |
| Notebook `N08–N09` | Chạy sạch `N01` + `N08` + `N09`, lưu HTML output; `N00–N07` giữ nguyên source & output của H01–H03 | Đạt (không error output) |

## 5. Bàn giao H04 cho Thường

- **Nhánh**: `lab2.v5` (tách từ `origin/lab2.v4` tại `5379d95`).
- **Public API F07**: `train_sarsa(env, config, seeds, trace_observer=None) -> TrainingResult` trong `src/lab/lab_2/src/algorithms/sarsa.py` (không import `q_learning`, bên gọi sở hữu & đóng `env`, dùng `np.random.RandomState(seeds.train_policy_seed)` đồng bộ với H03).
- **Trace xác minh `T04.4`**: Artifact `experiments/runs/20261228_035435_688472_sarsa_demo/metrics/trace.json` (từ lượt chạy **20.000 episodes**, `decay=0.999`, `base_seed=0`) được `load_sarsa_demo` kiểm chứng trực tiếp `trace_pair[0]["next_action"] == trace_pair[1]["transition"]["action"]` trước khi hiển thị ở `N09`.
- **Giới hạn & vấn đề ngoài M04 ghi nhận khi tiếp nhận H03**:
  1. Trên Windows với `core.autocrlf=true`, `git checkout` chuyển LF → CRLF cho `experiments/runs/20261228_000310_961760_q_learning_demo/metrics/history.jsonl` khiến `load_demo` ở `N07` báo `Artifact checksum sai: metrics/history.jsonl` (cần giữ LF qua `.gitattributes` hoặc chạy trên môi trường LF nếu muốn tái chạy `N07`). M04 giữ nguyên `N00–N07` không sửa file của Viên.
  2. Lỗi test H01 cũ (`config/tests/test_experiment_config.py` gọi `ExperimentConfig.seed`) và lỗi trùng basename `test_contracts.py` tiếp tục được ghi nhận ngoài phạm vi M04.
  3. So sánh thống kê đa seed & đánh giá greedy (`F08–F11`, `N10–N14`) thuộc phạm vi M05 của Thường.
