# LAB 1 — Q03 VIÊN: RANDOM AGENT VÀ BASELINE

## THÔNG TIN TÀI LIỆU

| Trường | Giá trị |
|---|---|
| Document | `plan_detail_vien_q03.md` |
| Document ID | `RL-LAB1-Q03-VIEN-DETAIL` |
| Trạng thái | `[STATUS: APPROVED — IMPLEMENTED, REVIEW PENDING]` |
| Người phụ trách | Viên |
| Dự án | `REINFORCEMENT_LEARNING` |
| Ngày tạo | `2026-12-10T00:00:00+07:00` |
| Cập nhật lần cuối | `2026-12-10T01:05:00+07:00` |
| Mốc mã nguồn | Nhánh local `lab1.v2`, merge commit `7a3ec5b` |
| Kế hoạch liên quan | [Kế hoạch tổng thể Lab 1](../../../plan_overview/lab/lab1/plan_overview.md) |
| Phê duyệt | `OWNER_APPROVED` |

## 1. MỤC TIÊU

Triển khai Q03: Random Agent có xác suất đều, Episode Runner có thể tái sử dụng, thí nghiệm random baseline cho `CartPole-v1` và `MountainCar-v0`, cùng hai biểu đồ learning curve.

Implementation phải tạo được episode record có khả năng tái lập để Minh và Nhật sử dụng ở các phần empirical MDP và evaluation sau này. Không triển khai các thuật toán Q04 và không đưa logic rollout vào notebook.

## 2. ĐIỀU KIỆN TIÊN QUYẾT

- Nền tảng môi trường H01 của Thường đã có trên `lab1.v2`.
- `EnvironmentConfig`, `RuntimeReport` và `EnvironmentInfo` được dùng làm các contract môi trường của H01.
- Các shared contract ở Mục 3 phải được phê duyệt trước khi sửa source code.
- Runtime phải sử dụng contract dependency đã khóa trong [requirements.txt](../../../../../src/lab/lab_1/requirements.txt).

H01 giữ trạng thái `CHẤP NHẬN MỘT PHẦN` cho đến khi smoke verification được cho phép và chạy trong môi trường Python 3.12 tương thích.

## 3. ĐÓNG BĂNG SHARED CONTRACT — BẢN NHÁP CHỜ PHÊ DUYỆT

Các contract này là ranh giới giữa deliverable H02 của Viên và phần sử dụng của Minh/Nhật. Chúng được ghi nhận trước implementation; chỉ riêng tài liệu này không thay đổi `contracts.py`.

### C03 — Policy

```text
Policy(observation: Observation, rng: numpy.random.Generator) -> int
```

- `Observation` là một NumPy array một chiều, gồm các giá trị hữu hạn do environment cung cấp.
- Policy trả về một action index hợp lệ, bắt đầu từ 0.
- Policy không được thay đổi observation, train, cập nhật parameter hoặc sở hữu lifecycle của environment.
- Random policy lấy mẫu đều trong `[0, action_count)` bằng generator được truyền vào.

### C03a — EpisodeSeeds và SeedSchedule

```text
EpisodeSeeds(
    reset_seed: int,
    action_seed: int,
)

SeedSchedule(
    environment_id: str,
    policy_id: str,
    stream_name: str,
    episode_seeds: tuple[EpisodeSeeds, ...],
)
```

`reset_seed` dùng cho `env.reset(seed=...)`. `action_seed` khởi tạo RNG riêng cho policy trong episode. `policy_id` xác định policy sử dụng schedule; không dùng Python hash để tạo seed. Schedule giữ thứ tự episode và được Episode Runner tiêu thụ theo thứ tự đó.

### C03b — RawTransition và TransitionSink

```text
RawTransition(
    env_id: str,
    policy_id: str,
    episode_index: int,
    step_index: int,
    observation: Observation,
    action: int,
    reward: float,
    next_observation: Observation,
    terminated: bool,
    truncated: bool,
    reset_seed: int,
    action_seed: int,
)

TransitionSink(RawTransition) -> None
```

`TransitionSink` nhận transition ngay sau `env.step()` và trước khi environment được reset. Sink chỉ thu nhận dữ liệu; không thực hiện Bellman update, không sửa observation/reward và không làm thay đổi lifecycle của Episode Runner.

### C04 — EpisodeResult

```text
EpisodeResult(
    env_id: str,
    policy_id: str,
    episode_index: int,
    reset_seed: int,
    action_seed: int,
    episode_return: float,
    episode_length: int,
    terminated: bool,
    truncated: bool,
    fallback_steps: int | None,
)
```

Invariant:

- `episode_return` là tổng reward không chiết khấu trong episode.
- `episode_length` bằng số lần environment được step.
- Episode dừng khi `terminated` hoặc `truncated`; không step tiếp sau khi một trong hai cờ đã là `true`.
- Action lỗi, reward không hữu hạn hoặc exception từ environment là lỗi thực thi, không được âm thầm loại bỏ episode.
- `fallback_steps` là `None` đối với random policy.

`policy_id` là định danh ổn định của policy trong result, transition và seed schedule. `fallback_steps` là số bước policy phải dùng fallback; random policy không có fallback nên dùng `None`.

### C04a — BaselineConfig

```text
BaselineConfig(
    episodes_per_environment: int = 100,
    rolling_window: int = 10,
    seed_stream_name: str = "baseline",
    policy_id: str = "random",
)
```

`BaselineConfig` không lặp lại `env_ids`, `master_seed`, `render_mode` hoặc horizon của `EnvironmentConfig`. `EnvironmentConfig` vẫn là nguồn duy nhất cho các tham số environment.

### C05 — EpisodeSummary and BaselineResult

```text
EpisodeSummary(
    episode_count: int,
    mean_return: float,
    std_return: float,
    median_return: float,
    min_return: float,
    max_return: float,
    mean_length: float,
    std_length: float,
    min_length: int,
    max_length: int,
)

BaselineResult(
    episodes: tuple[EpisodeResult, ...],
    summaries: Mapping[str, EpisodeSummary],
    rolling_means: Mapping[str, numpy.ndarray],
    config_fingerprint: str,
    run_metadata: RunMetadata,
)
```

Rolling mean dùng cửa sổ trượt phía sau bằng 10 và dùng số mẫu hiện có ở phần đầu khi cửa sổ chưa đủ. Không được điền số 0 vào phần đầu chuỗi.

### Dependency metrics dùng chung

Q03 sử dụng `metrics.py` dùng chung do Nhật phụ trách tại:

```text
src/lab/lab_1/src/evaluation/metrics.py
```

Lý do sử dụng module dùng chung:

- Q03 cần summary reward, độ phân tán và rolling mean để hoàn thành Q03a–Q03b.
- Q04E/Q05 cũng cần các phép tính thống kê tương tự để so sánh Random Agent với VI/PI.
- Chỉ có một canonical implementation giúp định nghĩa mean, standard deviation, median và rolling window nhất quán giữa source và notebook.
- Tránh lặp logic trong `random_baseline.py` hoặc notebook N03.

API mà Q03 dự kiến gọi:

```text
summarize_episodes(episodes: Sequence[EpisodeResult]) -> EpisodeSummary
rolling_mean(values: numpy.ndarray, window: int) -> numpy.ndarray
```

Implementation ban đầu sử dụng sample standard deviation (`ddof=1`) cho return và episode length. Nhật review quy ước này trước khi dùng module cho các phần downstream.

Nhật có thể tự đọc shared contracts và kế hoạch Q03 để review API metrics. Theo owner approval, Viên tạo implementation ban đầu trong phạm vi Q03; Nhật là canonical reviewer/maintainer và có quyền tái sử dụng, điều chỉnh hoặc mở rộng module cho Q04E/Q05 sau handoff.

Viên không tạo bản metrics thứ hai. Nếu module hoặc API chưa sẵn sàng, Viên vẫn có thể triển khai và kiểm tra random policy, Episode Runner và episode records; bước hoàn thiện summary, rolling mean, baseline plots và notebook N03 phải chờ dependency này. Không trả kết quả giả, không bỏ trống metrics rồi đánh dấu H02 hoàn tất.

### C12 — RunMetadata minimum required for Q03

```text
RunMetadata(
    run_id: str,
    timestamp: str,
    python_version: str,
    library_versions: Mapping[str, str | None],
    configuration: Mapping[str, object],
    configuration_fingerprint: str,
    seed_streams: Mapping[str, tuple[int, ...]],
    environment_ids: tuple[str, ...],
    execution_status: str,
    stop_reason: str | None,
    source_revision: str | None,
)
```

Timestamp chỉ là metadata và không được dùng làm seed. Format serialization cụ thể thuộc implementation plan và phải tương thích với phần evaluation của Nhật.

## 4. CÁC FILE ĐƯỢC PHÉP THAY ĐỔI

Sau khi được phê duyệt, implementation chỉ được tạo hoặc sửa các file sau:

```text
src/lab/lab_1/config/baseline_config.py
src/lab/lab_1/src/agents/random_agent.py
src/lab/lab_1/src/experiments/episode_runner.py
src/lab/lab_1/src/experiments/random_baseline.py
src/lab/lab_1/src/visualization/baseline_plots.py
src/lab/lab_1/src/contracts.py
src/lab/lab_1/src/evaluation/metrics.py
src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb
```

`contracts.py` chỉ được thay đổi để thể hiện các interface C03–C05/C12 và các kiểu dữ liệu seed/transition đã được phê duyệt. Các H01 contract hiện tại phải giữ tương thích ngược. `metrics.py` là phần đóng góp implementation ban đầu của Viên để Nhật review và tái sử dụng; canonical ownership và quyền điều chỉnh dùng chung vẫn thuộc Nhật theo shared plan.

## 5. CÁC BƯỚC IMPLEMENTATION THEO THỨ TỰ

1. Thêm cấu hình baseline với environment ID, số episode, rolling window, master seed, các seed stream có tên và metadata output.
2. Triển khai `make_random_policy(action_count)` bằng NumPy RNG tường minh và cơ chế chọn action đều.
3. Triển khai `run_episode` với reset seed, action seed, lifecycle flag, cộng reward, transition sink tùy chọn và quy tắc environment do caller quản lý.
4. Triển khai `run_episodes` bằng factory hiện có, seed theo thứ tự và bảo đảm đóng environment.
5. Tạo implementation ban đầu của `metrics.py` theo API đã freeze để Nhật review và tái sử dụng.
6. Triển khai `run_random_baseline` với tối thiểu 100 episode cho mỗi environment.
7. Gọi API summary statistics và rolling mean từ `metrics.py`; không triển khai logic tính toán trùng lặp trong Q03.
8. Triển khai hai biểu đồ baseline riêng: episode return gốc và rolling mean.
9. Thêm cell N03 vào notebook để gọi source API và hiển thị summary/figure. Notebook không được chứa episode loop hoặc logic rolling mean.
10. Tạo metadata bàn giao H02 cho Minh và Nhật.

## 6. TIÊU CHÍ NGHIỆM THU

- Random policy hỗ trợ CartPole có hai action và MountainCar có ba action.
- Không có action nào nằm ngoài action space của environment.
- Có ít nhất 100 episode record hoàn chỉnh cho mỗi environment.
- Mỗi record có reset seed, action seed, return, length và termination flag.
- `terminated` và `truncated` được giữ riêng biệt.
- Metric summary được tính từ record thực tế thông qua `metrics.py` dùng chung.
- Q03 không tạo implementation metrics riêng và không tính rolling mean trong notebook.
- Trục episode của curve bắt đầu từ 1 và không tạo giá trị rolling giả ở phần đầu.
- Notebook chỉ gọi source function và không chứa implementation rollout.
- H02 cung cấp các contract Policy, EpisodeResult và BaselineResult đã được phê duyệt.
- Không đưa code sampling Q04, discretization, Value Iteration hoặc Policy Iteration vào Q03.

## 7. KẾ HOẠCH KIỂM CHỨNG

Sau khi plan được phê duyệt và implementation hoàn tất, validation sẽ được thực hiện tuần tự:

1. Smoke verification syntax/import cho các source file được phép.
2. Kiểm tra action range của random policy với action count 2 và 3.
3. Smoke check một episode ngắn cho mỗi environment.
4. Chạy baseline với tối thiểu 100 episode cho mỗi environment.
5. Kiểm tra số lượng record, seed, termination/truncation, summary và rolling mean do `metrics.py` cung cấp.
6. Kiểm tra notebook chạy tuần tự N01–N03.
7. Minh và Nhật review phần consumer của H02.

Automated test chỉ được tạo hoặc chạy trong verification scope đã được phê duyệt; plan này không tự mở Test firewall.

## 8. ĐIỀU KIỆN DỪNG

- H01 environment contract bị thay đổi khi chưa được phê duyệt.
- Shared contract khác với đặc tả đã được phê duyệt.
- Không thiết lập được runtime đã khóa phiên bản.
- Episode bị lỗi và implementation cố âm thầm loại bỏ episode đó.
- Cần một file nằm ngoài danh sách được phép thay đổi.
- `metrics.py` hoặc API metrics chưa sẵn sàng nhưng implementation cố tự tạo logic thay thế trong Q03.
- Test hoặc smoke check thất bại nhưng chưa có root cause được ghi nhận.
- Công việc mở rộng sang Q04 hoặc thay đổi scientific evaluation protocol.

## 9. BÀN GIAO H02

H02 chỉ hoàn tất khi Minh và Nhật nhận được:

- phiên bản contract đã được phê duyệt;
- chữ ký source API;
- snapshot và fingerprint của baseline configuration;
- episode record và summary;
- metadata của seed stream;
- figure và các giới hạn đã biết;
- validation evidence.

## 10. CÁC QUYẾT ĐỊNH CẦN OWNER XÁC NHẬN

- Phê duyệt định nghĩa C03–C05/C12 ở Mục 3.
- Xác nhận `RunMetadata` được triển khai ngay trong `contracts.py` hay thuộc bước tích hợp shared contract.
- Xác nhận format persistence và thư mục output chính xác cho baseline artifact.
- Xác nhận automated test có được phép dùng trong verification Q03 hay không.
- Nhật xác nhận API và trạng thái sẵn sàng của `metrics.py` trước khi chạy baseline summary.
- Nhật review implementation ban đầu của `metrics.py` và xác nhận quyền tái sử dụng/mở rộng cho Q04E/Q05.

## 11. BẰNG CHỨNG TRIỂN KHAI HIỆN TẠI

- H01 smoke đạt trên Python 3.12.15 với Gymnasium 1.4.0, NumPy 2.5.5 và Matplotlib 3.11.2.
- Contracts import thành công và kiểm tra được `EpisodeSeeds`, `SeedSchedule`, `RawTransition`, `TransitionSink` và `BaselineConfig`.
- Random Agent, Episode Runner, TransitionSink, seed reproducibility và lifecycle đã được kiểm tra bằng smoke script.
- Random baseline đã chạy 100 episodes cho mỗi environment; tổng cộng 200 episode records.
- Summary, rolling mean và hai baseline figures đã tạo thành công.
- Notebook JSON và code syntax N01–N03 đã kiểm tra; chưa execute notebook end-to-end vì môi trường tạm chưa có `ipykernel`/`nbclient`.
- `metrics.py` là implementation ban đầu của Viên và đang chờ Nhật review trước khi dùng làm canonical shared utility cho Q04E/Q05.

## 12. TRẠNG THÁI

```text
H01_STATUS: ACCEPTED_SMOKE_VERIFIED
G01_STATUS: FROZEN_OWNER_APPROVED
Q03_STATUS: IMPLEMENTED_PENDING_NOTEBOOK_VERIFICATION_AND_NHAT_REVIEW
H02_STATUS: NOT_STARTED
```
