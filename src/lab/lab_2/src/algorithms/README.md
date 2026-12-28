# Algorithms — Q-learning và SARSA

- **Motivation/Background**: Đây là nơi cài đặt các control algorithms của Lab 2.
- **Purpose**: Tách learning loop khỏi notebook, cung cấp CLI demo Q-learning và giữ thống nhất với transition contract.
- **Overview Pipeline**: State/action → policy action → environment step → TD target → update Q.
- **Detailed Plan**: Q-table, learning rate, discount, epsilon schedule, Q-learning, SARSA, history và CLI demo do người dùng chủ động chạy.
- **References**: [`../README.md`](../README.md), [`../contracts.py`](../contracts.py), [`../../notebook/README.md`](../../notebook/README.md).
- **Created**: 2026-12-27T00:00:00+07:00
- **Last Updated**: 2026-12-28T07:01:58+07:00

M03 gồm [trainer](q_learning.py), [CLI demo](run_q_learning_demo.py), [checkpoint store](q_learning_checkpoint.py), [artifact validator](q_learning_artifacts.py) và [renderer N06–N07](q_learning_renderer.py). API ba đối số `train_q_learning(env, config, seeds) -> TrainingResult` vẫn dùng được; các hook/checkpoint là tùy chọn, không sửa contracts H01 hoặc policy/history H02.

Tại thư mục gốc, người dùng chạy:

```bash
venv/bin/python -m src.lab.lab_2.src.algorithms.run_q_learning_demo
```

CLI dùng 20.000 episode, decay 0.999, base seed 0. Đường dẫn run được in ngay khi bắt đầu. Nếu bị ngắt:

```bash
venv/bin/python -m src.lab.lab_2.src.algorithms.run_q_learning_demo --resume "<run_dir>"
```

Run mới dùng schema `m03-demo-v2`. Script ghi manifest partial trước khi học; sau mỗi episode ghi journal history, diagnostics khi tới mốc và checkpoint `last.npz` bằng thay thế file nguyên tử. Khi resume, script kiểm tra source, runtime, config, seed, môi trường và hash journal; bỏ phần journal ghi dở sau checkpoint. Việc ghi log hỗ trợ xoay vòng ở 20 MB với ba bản gzip. Registry trong thư mục runs trỏ đến run hoàn tất mới nhất theo RunKey.

Checkpoint NPZ dùng `allow_pickle=False`; metadata JSON chứa trạng thái RandomState của policy, Generator của môi trường, epsilon kế tiếp, episode cuối và bằng chứng trace. Q, visits và snapshot K10 là các mảng riêng. History/diagnostics nằm trong journal có offset và SHA-256 ở checkpoint, không sao chép lại toàn bộ history mỗi episode. Đây là cách áp dụng checkpoint tabular đã thống nhất; không dùng định dạng Torch/optimizer của ví dụ neural network trong rule chung. `best.npz` chọn theo rolling **training** goal rate, không phải greedy evaluation; resume luôn dùng `last.npz`.

Khi hoàn tất, thư mục run có metrics (manifest, history, diagnostics, Q, trace), checkpoints và log. `load_demo` kiểm tra đủ ngân sách, episode liên tục, outcome, epsilon, K10, visits/steps, Q cuối, trace và checksum của schema v2. Run cũ v1 đọc được nhưng không thể resume hoặc bổ sung trace lịch sử đã không lưu.

N06 giữ fixture V03. N07 hiển thị K10/K11 theo khoảng, goal trong khoảng, bản đồ tập argmax đúng cách hòa điểm của H02 và diễn giải giới hạn RL. N07 không tự huấn luyện. Xem [test workflow](../../__tests__/test_q_learning_workflow.py) và [hồ sơ M03](../../../../../docs/plan/plan_before_process/lab/lab2/pre_process_vien_m03.md).

M04 bổ sung [trainer SARSA](sarsa.py) độc lập (không import `q_learning`), [CLI demo + checkpoint/resume + loader](run_sarsa_demo.py) và [renderer N08–N09](sarsa_renderer.py). Public API `train_sarsa(env, config, seeds) -> TrainingResult` dùng cùng RNG `RandomState` theo quyết định H03; vòng bước chọn `a'` trên bảng Q chưa sửa đúng một lần rồi tái sử dụng `(s, a) <- (s', a')`, tuân thủ DEC02 cho terminal/timeout. Chạy demo 20.000 episode từ thư mục gốc: `python -m src.lab.lab_2.src.algorithms.run_sarsa_demo` (hỗ trợ `--resume "<run_dir>"`, checksum chuẩn hóa LF/CRLF). Xem [test SARSA](../../__tests__/test_sarsa.py) và [hồ sơ M04](../../../../../docs/plan/plan_before_process/lab/lab2/pre_process_lac_m04.md).
