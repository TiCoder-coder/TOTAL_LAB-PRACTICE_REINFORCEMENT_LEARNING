# Lab 1 — Nền tảng Reinforcement Learning

- **Động lực/Bối cảnh**: Lab 1 đi từ tương tác Agent–Environment và Random baseline đến việc xấp xỉ MDP hữu hạn và lập kế hoạch dựa trên mô hình. Tài liệu này ghi lại quá trình triển khai và bằng chứng đã lưu trong notebook mà không thay đổi mã thực nghiệm hoặc kết quả đầu ra.
- **Mục đích**: Cung cấp báo cáo khoa học chính thức, tài liệu tham chiếu kiến trúc, hướng dẫn làm quen dự án, hướng dẫn tái lập, kết quả có bằng chứng hỗ trợ và bản đồ tài liệu cho Lab 1.
- **Quy trình tổng quan**: Khảo sát môi trường → thiết lập Random baseline → rời rạc hóa CartPole → ước lượng Empirical MDP → giải bằng Value/Policy Iteration → so sánh các Policy thông qua rollout với cùng reset seed → phân tích hạn chế.
- **Kế hoạch chi tiết**: Định danh dự án; bài toán/mục tiêu; kiến trúc/lý thuyết; cài đặt/thực thi/cấu hình/API; phương pháp/kết quả/hỏi đáp; kiểm thử/khả năng tái lập/hạn chế; mở rộng/bản đồ tài liệu/tài liệu tham khảo.
- **Tài liệu tham khảo**: [`Kế hoạch tổng thể Lab 1`](../../../docs/plan/plan_overview/lab/lab1/plan_overview.md), [`notebook chính thức`](./notebook/lab1_reinforcement_learning_baseline.ipynb), tài liệu Gymnasium, NumPy, Matplotlib, Jupyter và Sutton–Barto tại §27.
- **Ngày tạo**: 2026-12-10T15:34:29+07:00
- **Cập nhật lần cuối**: 2026-12-10T15:49:15+07:00

---

## 00 Phần tiêu đề và định danh dự án

Định danh dự án là `REINFORCEMENT_LEARNING`; thư mục này là `src/lab/lab_1` thuộc repository có tên `LAB&PARACTICE_REINFORCEMENT_LEARNING`. Cách viết và ký tự `&` trong các định danh này là có chủ đích.

<div align="center">
  <img src="./assets/lab1_banner.svg" alt="Banner Lab 1: Nền tảng Reinforcement Learning, vòng lặp Agent–Environment, trạng thái, hành động, phần thưởng và Dynamic Programming" width="100%">
  <p><strong>TÍNH TOÁN KHOA HỌC · MODEL-BASED REINFORCEMENT LEARNING · TABULAR DYNAMIC PROGRAMMING</strong></p>
</div>

<div align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Khuyến nghị Python 3.12 hoặc mới hơn">
  <img src="https://img.shields.io/badge/Gymnasium-1.4.0-4B8BBE?style=for-the-badge" alt="Gymnasium cố định phiên bản 1.4.0">
  <img src="https://img.shields.io/badge/NumPy-2.5.5-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy cố định phiên bản 2.5.5">
  <img src="https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=for-the-badge" alt="Matplotlib cố định phiên bản 3.11.2">
  <img src="https://img.shields.io/badge/Methods-Value%20%26%20Policy%20Iteration-F5B942?style=for-the-badge" alt="Phương pháp: Value Iteration và Policy Iteration">
</div>

> Phiên bản Python không được cố định trong file requirements của Lab. Khuyến nghị Python ≥3.12 vì bản ghi lỗi cho biết NumPy 2.5.5 không khả dụng với Python 3.10; kết quả runtime N01 đã lưu và metadata của notebook kernel ghi nhận Python 3.14.8. Phần diễn giải gần đó trong notebook cũng ghi Python 3.12.15, vì vậy bằng chứng runtime được trình bày riêng biệt tại [§6](#06-công-nghệ-sử-dụng) và [§17](#17-kết-quả-thực-nghiệm).

## Điều hướng nhanh

| Các mục | Chủ đề |
|---|---|
| [00](#00-phần-tiêu-đề-và-định-danh-dự-án) | Định danh dự án/repository và chuỗi bài Lab |
| [01–05](#01-tổng-quan-dự-án) | Tổng quan, bài toán, truy vết yêu cầu, nhóm và tính năng |
| [06–10](#06-công-nghệ-sử-dụng) | Công nghệ, lý thuyết RL, kiến trúc, thực thi và cây thư mục repository |
| [11–15](#11-cài-đặt-và-thiết-lập-môi-trường) | Cài đặt, chạy, cấu hình, API và ví dụ |
| [16–20](#16-phương-pháp-thực-nghiệm) | Phương pháp, kết quả, câu trả lời học thuật, kiểm thử và khả năng tái lập |
| [21–24](#21-xử-lý-sự-cố) | Xử lý sự cố, hạn chế, hướng phát triển và mở rộng |
| [25–28](#25-bản-đồ-tài-liệu) | Bản đồ tài liệu, kết luận, tài liệu tham khảo và chân trang |

## 01 Tổng quan dự án

Lab 1 là bài nghiên cứu nhập môn Single-Agent Reinforcement Learning sử dụng `CartPole-v1` và `MountainCar-v0` của Gymnasium. Bài thực hành bắt đầu với mô hình tương tác Agent–Environment và Random Agent chọn hành động đồng đều, sau đó áp dụng Model-based Dynamic Programming trên không gian trạng thái hữu hạn cho CartPole.

Bài thực hành kết nối sáu ý tưởng: (1) quan sát trạng thái và chọn hành động, (2) đo lường phần thưởng và observation tiếp theo, (3) mô tả quá trình dưới dạng MDP, (4) xấp xỉ các observation liên tục của CartPole bằng các bin, (5) ước lượng mô hình chuyển trạng thái/phần thưởng dạng thưa từ các mẫu và (6) lập kế hoạch bằng Value Iteration (VI) và Policy Iteration (PI), sau đó đánh giá các Policy cố định trong môi trường.

Phần triển khai cung cấp các dataclass cấu hình có thể tái sử dụng, hàm khảo sát/khởi tạo môi trường, thực thi episode có seed, chẩn đoán mô hình thưa, metadata hội tụ của solver, chỉ số rollout và biểu đồ Matplotlib. [Notebook chính thức](./notebook/lab1_reinforcement_learning_baseline.ipynb) là nơi trình bày và điều phối thực nghiệm. Các output của notebook bao gồm những kết quả đo lường được báo cáo bên dưới; chúng không được tạo lại trong quá trình xây dựng tài liệu này.

**Đối tượng đọc:** sinh viên ôn tập bài Lab, giảng viên đánh giá các câu hỏi và lập trình viên tìm hiểu ranh giới module hoặc tái lập notebook đã lưu.

## 02 Phát biểu bài toán

### Ra quyết định tuần tự

Tại thời điểm `t`, Agent nhận observation `S_t`, chọn action `A_t`, và môi trường trả về reward `R_(t+1)`, observation tiếp theo `S_(t+1)` cùng các cờ kết thúc episode. Mục tiêu là lựa chọn hành động tạo ra return dài hạn tốt. Episode Runner bảo toàn `terminated` (kết thúc nhiệm vụ) và `truncated` (giới hạn thời gian bên ngoài) dưới dạng hai tín hiệu riêng biệt.

### Môi trường và baseline

CartPole giữ thăng bằng cho một cột bằng cách đẩy xe sang trái hoặc phải. MountainCar áp dụng gia tốc trái/phải hoặc không gia tốc để tích lũy động lượng tiến về đỉnh đồi. Random Agent cung cấp một Policy tham chiếu đơn giản, chọn đồng đều từ không gian hành động rời rạc và bỏ qua observation. Phân phối hành động cố định của nó không học qua các episode; trung bình trượt của mẫu là một đại lượng thống kê, không phải sự hội tụ của Policy.

### Vì sao cần xấp xỉ CartPole để lập kế hoạch dạng bảng?

Observation của CartPole có bốn chiều liên tục. Bảng giá trị/Policy cần một tập chỉ số hữu hạn, vì vậy Lab chia mỗi chiều thành 10 khoảng, tạo ra `10^4 = 10,000` trạng thái thông thường. Một bước của simulator trả về observation chứ không phải bảng chuyển trạng thái tương ứng với các bin được chọn. Do đó, Lab thu thập transition và ước lượng Empirical MDP dạng thưa trước khi thực hiện các Bellman backup kỳ vọng. Policy thu được được lập kế hoạch cho mô hình xấp xỉ đó; sự hội tụ không chứng minh tính tối ưu trên môi trường liên tục ban đầu.

MountainCar được khảo sát và sử dụng để thu kết quả Random baseline. Mã nguồn không xây dựng discretizer hoặc thực hiện đánh giá VI/PI cho MountainCar.

## 03 Mục tiêu Lab và truy vết yêu cầu

Ma trận liên kết phần triển khai hiện tại và bằng chứng notebook với các mã câu hỏi của Lab. `SOURCE_INSPECTED` và `NOTEBOOK_OUTPUT_INSPECTED` mô tả loại bằng chứng; chúng không có nghĩa là các bài kiểm thử đã được chạy trong nhiệm vụ này.

| Yêu cầu | Mục tiêu / câu hỏi | Bằng chứng triển khai và notebook | Trạng thái bằng chứng |
|---|---|---|---|
| Q01 | Kiểm tra thư viện/runtime cần thiết | [`inspection.py`](./src/environments/inspection.py), N01 | Đã kiểm tra output notebook; đã ghi nhận sai khác runtime |
| Q02-0 | Khởi tạo và khảo sát cả hai môi trường | `make_environment`, `collect_environment_infos`, N02 | Đã kiểm tra bảng môi trường đã lưu |
| Q02-a | Số chiều và thành phần observation của cả hai môi trường | `EnvironmentInfo`, N02 | Đã kiểm tra output đã lưu |
| Q02-b | Không gian trạng thái liên tục/rời rạc | Không gian observation, câu trả lời N02/Q02 | Đã kiểm tra output đã lưu và phần giải thích |
| Q02-c | Loại/số lượng hành động trong action space | `EnvironmentInfo`, N02 | Đã kiểm tra output đã lưu |
| Q02-d | Ngữ nghĩa reward | `inspection.py`, N02 | Đã kiểm tra output đã lưu; phiên bản Gymnasium được cố định |
| Q02-e | Termination, Truncation và các giới hạn | `EnvironmentInfo`, N02 | Đã kiểm tra output đã lưu |
| Q03-0a | Random Agent chọn hành động đồng đều | [`random_agent.py`](./src/agents/random_agent.py), N03 | Đã kiểm tra mã nguồn |
| Q03-0b | ≥100 episode cho mỗi môi trường | [`random_baseline.py`](./src/experiments/random_baseline.py), N03 | Output đã lưu ghi nhận 100 episode mỗi môi trường |
| Q03-0c | Đường biểu diễn hiệu suất | [`baseline_plots.py`](./src/visualization/baseline_plots.py), N03 | Đã kiểm tra hai biểu đồ đã lưu |
| Q03-a | Return trung bình | Tổng hợp N03 | Đã kiểm tra output đã lưu |
| Q03-b | Xu hướng qua các episode | Biểu đồ và câu trả lời N03 | Đã kiểm tra diễn giải; Random Policy không có cập nhật học |
| Q03-c | Random Agent có hội tụ không? | `RandomPolicy`, câu trả lời N03 | Đã kiểm tra mã nguồn và giải thích |
| Q03-d | Vì sao sử dụng Policy có xét trạng thái? | Câu trả lời N03; so sánh N11 | Đã kiểm tra lý thuyết và kết quả so sánh đã lưu |
| Q04A-0 | Mô hình hóa CartPole dưới dạng MDP | [`specification.py`](./src/mdp/specification.py), N04 | Đã kiểm tra mã nguồn và output đã lưu |
| Q04A-a/b | Vì sao trạng thái liên tục không hữu hạn; vì sao Tabular DP trực tiếp cần xấp xỉ/mô hình | Câu trả lời N04 | Đã kiểm tra lý thuyết và phần triển khai |
| Q04B-0 | Các bin, chỉ số trạng thái và terminal sentinel | [`discretization.py`](./src/mdp/discretization.py), N05 | Đã kiểm tra mã nguồn và output đã lưu |
| Q04B-a/b | Sự tăng số lượng trạng thái và đánh đổi độ chính xác/chi phí | Câu trả lời/biểu đồ N05 | Đã kiểm tra output đã lưu và phân tích |
| Q04C-0a | Thu thập transition và độ bao phủ | [`sampling.py`](./src/mdp/sampling.py), N06 | Đã kiểm tra output đã lưu |
| Q04C-0b/c | Ước lượng xác suất chuyển trạng thái và reward kỳ vọng | [`empirical_model.py`](./src/mdp/empirical_model.py), N07 | Đã kiểm tra mã nguồn và output mô hình |
| Q04C-a/b | Ngân sách mẫu và chẩn đoán mô hình | N06–N07 | Đã kiểm tra output độ bao phủ và validation |
| Q04D-0a | Value Iteration | [`value_iteration.py`](./src/dynamic_programming/value_iteration.py), N08 | Đã kiểm tra mã nguồn và output đã lưu |
| Q04D-0b | Policy Iteration | [`policy_iteration.py`](./src/dynamic_programming/policy_iteration.py), N09 | Đã kiểm tra mã nguồn và output đã lưu |
| Q04D-a/b | Tốc độ solver và chi phí tài nguyên | [`metrics.py`](./src/evaluation/metrics.py), N10 | Đã kiểm tra bảng đã lưu; đã công bố sai khác thời gian trong diễn giải |
| Q04E-0 | So sánh Policy đã lập kế hoạch với Random | [`evaluate_rollouts.py`](./src/evaluation/evaluate_rollouts.py), N11 | Đã kiểm tra quy trình và output |
| Q04E-a | So sánh reward trung bình | Bảng N11 | Đã kiểm tra output đã lưu |
| Q04E-b | Hội tụ trong lập kế hoạch so với hiệu suất rollout | N10–N11 | Đã kiểm tra output đã lưu và giải thích trong notebook |
| Q04E-c | Độ ổn định/độ phân tán của return | Biểu đồ và bảng N11 | Đã kiểm tra output đã lưu; chỉ có một lần chạy đánh giá |
| Q05-a/b | Sự cần thiết của mô hình; vì sao ước lượng transition | N12.1–N12.2 | Đã kiểm tra lý thuyết và mã nguồn/output |
| Q05-c | Tính khả thi với 100,000 trạng thái | N12.3 | Phân biệt ước lượng lý thuyết với runtime đã đo |
| Q05-d | Hạn chế của trạng thái liên tục | N12.4 | Đã kiểm tra lý thuyết và discretizer |
| Q05-e | Ưu điểm/hạn chế của Model-based DP | N12.5 | Đã kiểm tra mã nguồn, độ bao phủ mô hình và rollout |

Tên các phần của notebook là N00–N13; bản đồ cell chính xác nằm trong [hướng dẫn notebook](./notebook/README.md). Các assertion kiểm thử được liệt kê trong [hướng dẫn kiểm thử Lab](./__tests__/README.md); không có bài kiểm thử nào được chạy trong nhiệm vụ xây dựng tài liệu này.

## 04 Tổ chức nhóm và trách nhiệm

| Thành viên | Trách nhiệm | Bàn giao trong luồng triển khai |
|---|---|---|
| Thường | Thiết lập và khảo sát môi trường | Cấu hình/factory/inspection môi trường và Q01–Q02 cung cấp metadata và nền tảng runtime |
| Viên | Random Agent và thực nghiệm baseline | Policy, Episode Runner và output baseline phục vụ so sánh baseline và sampling về sau |
| Lạc | Mô hình hóa CartPole MDP và State Discretization | Đặc tả MDP và ánh xạ trạng thái rời rạc đã cố định cung cấp chỉ số cho việc ước lượng mô hình |
| Minh | Empirical MDP, Value Iteration và Policy Iteration | Các mẫu/mô hình/solver cung cấp kết quả lập kế hoạch cho đánh giá |
| Nhật | Policy Evaluation, phân tích so sánh và tích hợp notebook cuối cùng | Áp dụng Policy vào rollout, tổng hợp chỉ số và tích hợp phần hỏi đáp cuối cùng |

Tên được giữ nguyên như đã cung cấp; không suy diễn họ tên đầy đủ hoặc định danh cá nhân. Tóm tắt bàn giao phản ánh [kế hoạch Lab](../../../docs/plan/plan_overview/lab/lab1/plan_overview.md) và bản đồ mã nguồn hiện tại.

## 05 Các tính năng chính

- **Quản lý môi trường:** ID/giới hạn bước/tùy chọn được cấu hình, khảo sát metadata ở chế độ headless, quy tắc reward, không gian action/observation và mô tả riêng về Termination/Truncation.
- **Random baseline:** Policy chọn hành động đồng đều bằng NumPy RNG, reset seed/action seed theo từng episode, bản ghi episode, thống kê tổng hợp và trung bình trượt.
- **Đặc tả MDP/rời rạc hóa:** bốn thành phần trạng thái của CartPole; các bin hữu hạn có thể cấu hình; flatten/unflatten theo C-order; chẩn đoán clipping đối với giá trị hữu hạn ngoài phạm vi; terminal sentinel riêng biệt.
- **Hỗ trợ học/lập kế hoạch dựa trên mô hình:** Transition Sampling, các mốc kiểm tra độ bao phủ, `P_hat`/`R_hat` dạng thưa, kiểm định cấu trúc và chẩn đoán dự đoán với seed độc lập.
- **Dynamic Programming:** các hàm tiện ích Bellman dạng thưa dùng chung, VI có giới hạn, Policy Evaluation/Improvement lặp có giới hạn trong PI, metadata về hội tụ/residual/chi phí.
- **Policy Evaluation:** so sánh rollout CartPole của Random/VI/PI với cùng thứ tự reset seed, các luồng action RNG độc lập, thống kê mẫu, bộ đếm fallback và biểu đồ.
- **Trực quan hóa khoa học:** đường biểu diễn baseline, lưới rời rạc hóa/số lượng trạng thái, so sánh residual/chi phí solver, trung bình/phân phối/đường biểu diễn return của Policy.

Các tính năng đã triển khai được mô tả chi tiết trong [tài liệu lớp mã nguồn](./src/README.md). Mã nguồn Lab 1 này không bao gồm Q-Learning, SARSA, Function Approximation hoặc Deep RL.

## 06 Công nghệ sử dụng

| Công nghệ | Phiên bản yêu cầu/cố định | Phiên bản quan sát được | Trách nhiệm / bằng chứng |
|---|---|---|---|
| Python | Không cố định trong `requirements.txt`; sử dụng ≥3.12 để tương thích NumPy 2.5.5 | Output N01 đã lưu và kernelspec: 3.14.8. Diễn giải Q03 gần đó ghi 3.12.15; chưa giải quyết | Ngôn ngữ runtime; runtime chính xác đã lưu được báo cáo riêng |
| Gymnasium | `1.4.0` | N01: `1.4.0` | Môi trường, API reset/step, wrapper |
| NumPy | `2.5.5` | N01: `2.5.5` | Mảng, `Generator`, sampling, tính toán mô hình thưa và thống kê |
| Matplotlib | `3.11.2` | N01: `3.11.2` | Biểu đồ tĩnh do các hàm vẽ trả về |
| Jupyter / IPython | Không cố định trong requirements của Lab | Metadata notebook xác định Python kernel; phiên bản Jupyter riêng không được ghi nhận | Giao diện notebook và output hiển thị đã lưu |
| pytest | Không cố định trong requirements của Lab | Các file kiểm thử import thư viện; không thực thi kiểm thử tại đây | Framework kiểm thử |

Ba phiên bản package Python chính xác được cố định trong [`requirements.txt`](./requirements.txt). Output N01 đã lưu ghi nhận các phiên bản này khớp nhau. Kế hoạch môn học đề cập Python 3.12 cho một lần chạy trước đó, trong khi bản cập nhật kế hoạch sau này và runtime notebook hiện tại ghi Python 3.14.8; không gộp chúng thành một lần thực thi. Sự không tương thích của Python 3.10 với NumPy 2.5.5 được ghi trong [bản ghi lỗi](../../../docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md).

## 07 Cơ sở lý thuyết

### 7.1 Các khái niệm RL và Return

Một **Agent** lựa chọn hành động; một **Environment** tạo ra observation và reward. Một **Policy** `π(a|s)` ánh xạ trạng thái/observation thành phân phối hành động hoặc một lựa chọn hành động. Một **episode** diễn ra từ khi reset đến khi nhiệm vụ kết thúc hoặc đạt giới hạn thời gian bên ngoài. Return có chiết khấu là

$$G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots=\sum_{k=0}^{T-t-1}\gamma^kR_{t+k+1},\quad 0\le\gamma<1.$$

Trong phần triển khai này, quá trình lập kế hoạch sử dụng return kỳ vọng có chiết khấu với `γ=0.99`; các rollout cuối cùng báo cáo return không chiết khấu của episode. Đây là hai mục tiêu khác nhau, được ghi rõ trong mô tả MDP của mã nguồn.

### 7.2 Tương tác Agent–Environment

```mermaid
sequenceDiagram
  participant A as Agent / Policy
  participant E as Môi trường Gymnasium
  A->>E: Hành động A_t
  E-->>A: observation S_(t+1), reward R_(t+1), terminated, truncated
  Note over A,E: Reset cung cấp S_0; tương tác kết thúc khi terminated HOẶC truncated
```

Output của step phân biệt việc nhiệm vụ kết thúc với giới hạn thời gian bên ngoài. Khi lấy mẫu mô hình, một natural termination ánh xạ trạng thái tiếp theo thành terminal sentinel; một truncation giữ observation tiếp theo đã rời rạc hóa dưới dạng trạng thái thông thường.

### 7.3 Markov Decision Process

$$MDP=(S,A,P,R,\gamma)$$

`S` là không gian trạng thái, `A` là không gian hành động, `P(s'|s,a)` là quy luật chuyển trạng thái, `R(s,a)` là reward tức thời kỳ vọng trong ký hiệu giản lược được sử dụng ở đây, và `γ` là hệ số chiết khấu. Simulator Gymnasium cung cấp observation liên tục của CartPole và tương tác chuyển trạng thái; nó không cung cấp bảng hữu hạn tương ứng với định nghĩa bin của Lab. Empirical Model xấp xỉ quá trình hữu hạn đó.

Các thành phần trạng thái của CartPole gồm vị trí xe, vận tốc xe, góc cột và vận tốc góc cột. Các action đẩy xe sang trái/phải. Mô hình rời rạc trong mã nguồn chỉ sử dụng các hàng state-action đã quan sát và ghi nhận rõ những hàng chưa biết.

### 7.4 State Discretization

Mỗi chiều trong bốn chiều liên tục được chia thành 10 bin. Với bộ chỉ số bin `(b0,b1,b2,b3)` và kích thước `(n0,n1,n2,n3)`, phép flatten theo C-order là

$$i=(((b_0n_1+b_1)n_2+b_2)n_3+b_3),\qquad N=\prod_{j=0}^{3}n_j=10{,}000.$$

Chỉ số terminal sentinel là `N`, tách biệt với các chỉ số thông thường `0…N−1`; do đó vùng lưu trữ giá trị có 10,001 phần tử. Ví dụ được báo cáo ánh xạ `(4,2,7,1)` thành `4271`. Observation hữu hạn nằm ngoài phạm vi đã chọn được clipping và đếm; các giá trị không hữu hạn và shape sai bị từ chối. Binning là hình thức gộp trạng thái: lưới mịn hơn làm giảm sai số lượng tử hóa nhưng tăng số trạng thái và độ thưa dữ liệu. Với `k` bin ở mỗi chiều trong bốn chiều, `N=k⁴` (625, 10,000, 160,000 tương ứng với `k=5,10,20`).

### 7.5 Mô hình môi trường thực nghiệm

Đối với cặp `(s,a)` đã quan sát có `N(s,a)>0`, các ước lượng thực nghiệm là

$$\hat P(s'|s,a)=\frac{N(s,a,s')}{N(s,a)},\qquad \hat R(s,a)=\frac{\sum_{i=1}^{N(s,a)}r_i}{N(s,a)}.$$

Mô hình thưa lưu các trạng thái kế tiếp/xác suất đã quan sát theo từng hàng. Các cặp chưa quan sát có known-action mask bằng false và reward bằng `NaN`, thay vì một transition có reward bằng 0 được tạo giả. Những trạng thái chưa biết sử dụng giá trị biên lập kế hoạch cố định bằng 0 trong phần triển khai hiện tại; giá trị biên này là một lựa chọn và hạn chế của mô hình hóa, không phải ước lượng giá trị thực của chúng.

### 7.6 Phương trình Bellman

Đối với một Policy, phương trình Bellman Expectation là

$$V^\pi(s)=\sum_a\pi(a|s)\left[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V^\pi(s')\right].$$

Phương trình Bellman Optimality là

$$V^*(s)=\max_a\left[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V^*(s')\right].$$

Các empirical backup được triển khai giới hạn phép lấy cực đại trong những action được mô hình hỗ trợ tại trạng thái đó. Terminal sentinel và các trạng thái không được hỗ trợ nhận giá trị biên bằng 0. Một terminal transition bao gồm reward tức thời của nó trong hàng được lấy mẫu; continuation value tại sentinel bằng 0. Truncation không được chuyển thành terminal sentinel.

### 7.7 Value Iteration

VI lặp lại optimality backup `V_(k+1)=T*V_k`, ghi nhận residual cập nhật lớn nhất và dừng theo tolerance, ngân sách sweep hoặc giới hạn thời gian thực thi đã cấu hình. Thuật toán trích xuất Greedy Policy và tính riêng final optimality residual. Chi phí của một sparse sweep xấp xỉ `O(NA+E)` với `N` trạng thái thông thường, `A` action và `E` cạnh nối tới trạng thái kế tiếp được lưu; `K` sweep có chi phí xấp xỉ `O(K(NA+E))` theo cách triển khai vector hóa hiện tại.

### 7.8 Policy Iteration

PI khởi tạo mỗi trạng thái được hỗ trợ bằng action được hỗ trợ đầu tiên. Thuật toán đánh giá lặp Policy cố định đó, cải thiện action theo Greedy, giữ nguyên action hiện tại khi nằm trong tie tolerance và dừng khi Policy ổn định với residual thỏa tiêu chí đã cấu hình hoặc khi vòng lặp có giới hạn dừng vì lý do khác. Khối lượng tính toán phụ thuộc vào các vòng cải thiện bên ngoài và tổng số sweep đánh giá bên trong; chỉ số vòng lặp ngoài không thể so sánh trực tiếp với số sweep VI.

### 7.9 Policy Evaluation và thống kê tổng hợp

Policy Evaluation cuối cùng chạy các Policy cố định trong môi trường; đây không phải sự hội tụ của quá trình học. Lab báo cáo trung bình, độ lệch chuẩn mẫu (`ddof=1`), trung vị, giá trị nhỏ nhất, lớn nhất, độ dài episode trung bình, số lần Termination/Truncation và tần suất fallback. Chỉ riêng độ lệch chuẩn thấp không có nghĩa là Policy tốt hơn. Thời gian lập kế hoạch VI/PI được đo riêng với lấy mẫu dữ liệu, ước lượng mô hình và rollout.

## 08 Kiến trúc hệ thống

### 8.1 Bản đồ thành phần thực tế

Lớp cấu hình cung cấp các input bất biến. Các module mã nguồn triển khai khởi tạo/khảo sát môi trường, cơ chế Policy/episode, biểu diễn MDP, solver, đánh giá và vẽ biểu đồ. Notebook điều phối các API đó và trình bày diễn giải khoa học. Khu vực kiểm thử tập trung chứa các bài kiểm thử hiện tại; các thư mục kiểm thử lồng trong config/source là placeholder.

```mermaid
flowchart TB
  CFG["Dataclass cấu hình"] --> ENV["Environment Factory + khảo sát"]
  CONTRACT["Hợp đồng dữ liệu dùng chung"] --> RUN["RandomPolicy + Episode Runner"]
  ENV --> RUN
  RUN --> BASE["Random baseline + chỉ số"]
  RUN --> SAMPLE["Transition Sampling"]
  DISC["CartPole discretizer"] --> SAMPLE
  SAMPLE --> MODEL["EmpiricalMDP dạng thưa"]
  MODEL --> BELL["Các hàm Bellman dùng chung"]
  BELL --> VI["Value Iteration"]
  BELL --> PI["Policy Iteration"]
  VI --> ADAPT["Adapter cho Policy rời rạc"]
  PI --> ADAPT
  ENV --> EVAL["Đánh giá rollout có seed"]
  ADAPT --> EVAL
  BASE --> PLOT["Các hàm trực quan hóa"]
  DISC --> PLOT
  VI --> PLOT
  PI --> PLOT
  EVAL --> PLOT
  NB["Điều phối notebook"] --> CFG
  NB --> ENV
  NB --> RUN
  NB --> DISC
  NB --> MODEL
  NB --> VI
  NB --> PI
  NB --> EVAL
  NB --> PLOT
```

### 8.2 Trách nhiệm, input và output

| Thành phần | Input | Output | Thành phần sử dụng chính |
|---|---|---|---|
| Cấu hình | ID, seed, tham số bin/solver/đánh giá | Dataclass cấu hình và fingerprint | Factory, thực nghiệm, MDP, DP, đánh giá |
| Môi trường | ID/cấu hình môi trường | Gymnasium `Env`; `EnvironmentInfo`; `RuntimeReport` | Episode Runner, notebook |
| Thực nghiệm | Env, Policy, seed | `EpisodeResult`/`RawTransition`; `BaselineResult` | Baseline, sampler, đánh giá |
| MDP | Metadata môi trường, observation/transition | `MDPSpecification`, discretizer, `SamplingResult`, `EmpiricalMDP` | Solver, adapter, notebook |
| Dynamic Programming | Empirical Model + `DPConfig` | `DPResult`, `PlanningComparison` | Đánh giá, biểu đồ, notebook |
| Đánh giá | Mô hình, Policy của solver, reset seed chung | `ComparisonResult` và chỉ số | Biểu đồ, báo cáo |
| Trực quan hóa | Đối tượng kết quả/báo cáo | Biểu đồ Matplotlib | Output notebook |

### 8.3 Chiều phụ thuộc và hợp đồng dữ liệu

`contracts.py` cung cấp các cấu trúc kết quả/dữ liệu dùng chung; các module cụ thể sử dụng những hợp đồng này. API môi trường và cấu hình được import bởi các module thực nghiệm. MDP Sampling tái sử dụng Random Agent và Episode Runner. VI và PI dùng chung các hàm Bellman. Quá trình đánh giá kiểm tra fingerprint của mô hình/đặc tả trước khi áp dụng Policy. Notebook import các API này từ đường dẫn package của repository; không có thuật toán runtime nào được định nghĩa tại đó.

Sự phân tách này giúp các giá trị cấu hình, phép tính, điều phối và kiểm thử có thể được đọc độc lập. Đây là mô tả ranh giới mã nguồn hiện tại, không phải tuyên bố rằng repository triển khai một framework Clean Architecture chính thức riêng biệt.

### 8.4 Hợp đồng dữ liệu

Các kiểu dữ liệu chính bao gồm `EnvironmentInfo`, `RuntimeReport`, `EpisodeSeeds`, `SeedSchedule`, `EpisodeResult`, `BaselineResult`, `TransitionRecord`, `CoverageDiagnostics`, `SamplingResult`, `EmpiricalMDP`, `ModelValidationReport`, `ModelPredictionReport`, `DPResult`, `PlanningComparison`, `EvaluationResult` và `ComparisonResult`. Xem [tài liệu tham chiếu `contracts.py`](./src/contracts.py) và [README mã nguồn](./src/README.md) để biết các trường và mối quan hệ.

## 09 Luồng thực thi từ đầu đến cuối

```mermaid
flowchart TD
  A["Chọn kernel / báo cáo runtime N01"] --> B["Khởi tạo và khảo sát CartPole + MountainCar"]
  B --> C["Các episode Random baseline cho cả hai môi trường"]
  B --> D["Mô tả CartPole MDP"]
  D --> E["Xây dựng discretizer 4D và báo cáo số trạng thái"]
  E --> F["Thu thập transition từ Random Agent"]
  F --> G["Ước lượng P-hat / R-hat dạng thưa"]
  G --> H["Kiểm định cấu trúc và chẩn đoán dự đoán với seed độc lập"]
  H --> I["Value Iteration"]
  H --> J["Policy Iteration"]
  I --> K["So sánh residual / khối lượng tính toán / thời gian solver"]
  J --> K
  I --> L["Rollout Policy với cùng reset seed"]
  J --> L
  G --> L
  L --> M["Chỉ số và biểu đồ"]
  M --> N["Diễn giải Q01-Q05 và hạn chế"]
```

N01 kiểm soát việc chạy các cell tiếp theo dựa trên sự phù hợp của dependency. N02 và N03 hoạt động trên cả hai môi trường. Rời rạc hóa MDP, Empirical Model và VI/PI chỉ dành cho CartPole. Kiểm định dự đoán sử dụng luồng seed `validation` thứ hai trong notebook. So sánh Q04E cuối cùng sử dụng cùng thứ tự reset seed cho ba Policy và các luồng action seed riêng biệt.

## 10 Cấu trúc thư mục

Cây tài liệu/triển khai hiện tại (lược bỏ cache và nội dung môi trường ảo):

```text
src/lab/lab_1/
├── README.md
├── requirements.txt
├── assets/
│   └── lab1_banner.svg
├── config/
│   ├── README.md
│   ├── baseline_config.py
│   ├── discretization_config.py
│   ├── dynamic_programming_config.py
│   ├── environment_config.py
│   ├── evaluation_config.py
│   └── __tests__/
│       ├── .gitkeep
│       └── README.md
├── notebook/
│   ├── README.md
│   ├── lab1_reinforcement_learning_baseline.ipynb
│   └── __tests__/.gitkeep
├── __tests__/
│   ├── README.md
│   ├── test_discretization.py
│   └── test_dynamic_programming.py
└── src/
    ├── README.md
    ├── contracts.py
    ├── agents/random_agent.py
    ├── environments/{factory,inspection}.py
    ├── experiments/{episode_runner,random_baseline}.py
    ├── mdp/{specification,discretization,sampling,empirical_model}.py
    ├── dynamic_programming/{bellman,value_iteration,policy_iteration}.py
    ├── evaluation/{metrics,policy_adapter,evaluate_rollouts}.py
    ├── visualization/{baseline_plots,discretization_plots,dp_plots,comparison_plots}.py
    └── __tests__/
        ├── .gitkeep
        └── README.md
```

Ký hiệu dấu ngoặc nhọn nhóm các module thực tế trong những thư mục được nêu tên. `notebook/__tests__/` chứa placeholder nhưng không có README; đây không phải vị trí được phê duyệt để ghi tài liệu. Trách nhiệm riêng của từng thư mục được mô tả tại [Mã nguồn](./src/README.md), [Cấu hình](./config/README.md), [Notebook](./notebook/README.md) và [Kiểm thử](./__tests__/README.md).

## 11 Cài đặt và thiết lập môi trường

### Yêu cầu hệ thống/runtime

- Khuyến nghị **Python ≥3.12** cho NumPy 2.5.5; bằng chứng notebook đã lưu là Python 3.14.8. Không suy diễn rằng giá trị Python 3.12.15 trong phần diễn giải thuộc cùng lần chạy đã lưu.
- Cài đặt đúng các package từ [`requirements.txt`](./requirements.txt): `gymnasium==1.4.0`, `numpy==2.5.5`, `matplotlib==3.11.2`.
- Cần cài đặt Jupyter và `ipykernel` để sử dụng giao diện notebook, nhưng phiên bản của chúng không được cố định trong requirements runtime của Lab.
- Các lệnh bên dưới sử dụng cú pháp shell của macOS/Linux. Windows chưa được xác minh cho bài Lab này.

### Tạo môi trường biệt lập (macOS/Linux)

Từ thư mục gốc của repository, trước tiên kiểm tra xem thư mục đích đã tồn tại hay chưa. Không tạo lại môi trường đè lên công việc hiện có; chọn tên thư mục mới khác nếu cần.

```sh
python3.14 --version
python3.14 -m venv .venv-lab1
source .venv-lab1/bin/activate
python --version
python -m pip install -r src/lab/lab_1/requirements.txt
```

Nếu Python 3.14 không khả dụng, chọn một phiên bản Python ≥3.12 khác đã cài đặt và sử dụng nhất quán executable đó. Notebook đã lưu hướng dẫn thiết lập kernel bằng `ipykernel`, tách biệt với các phiên bản runtime được cố định:

```sh
python -m pip install ipykernel
python -m ipykernel install --user --name rl-lab1 --display-name "RL Lab 1"
```

Để xác minh phiên bản package mà không chạy thực nghiệm Lab:

```sh
python -m pip show gymnasium numpy matplotlib
```

Việc kiểm tra phiên bản package không xác minh output thực nghiệm; N01 còn báo cáo interpreter và so sánh các package đã cài đặt với phiên bản chính xác trong requirements.

## 12 Cách chạy Lab

1. Mở bản checkout của repository và kích hoạt môi trường tương thích.
2. Cài đặt các dependency runtime từ `src/lab/lab_1/requirements.txt` và bảo đảm Jupyter kernel sử dụng interpreter đó.
3. Khởi động Jupyter từ thư mục gốc repository; mở [`notebook/lab1_reinforcement_learning_baseline.ipynb`](./notebook/lab1_reinforcement_learning_baseline.ipynb).
4. Nếu thư mục làm việc của kernel là thư mục notebook, chuyển về thư mục gốc repository (`%cd ../../../..` từ thư mục đó); nếu không, giữ nguyên tại thư mục gốc.
5. Chọn kernel của Lab, khởi động lại, sau đó chọn **Run All** từ trên xuống dưới.
6. Giải quyết mọi sai khác phiên bản tại N01 trước khi tiếp tục. Xem lại output N02–N13 và đối chiếu các cell với ghi chú bằng chứng trong [README Notebook](./notebook/README.md).

Nhiệm vụ này không chạy notebook, không chạy thực nghiệm và không gọi mã của notebook. Không có điểm truy cập CLI độc lập trong mã nguồn Lab. Lệnh khởi động Jupyter phụ thuộc vào cách cài đặt Jupyter do người dùng/workspace quản lý.

## 13 Hướng dẫn cấu hình

Không có trình phân tích file cấu hình riêng biệt; mã nguồn sử dụng các dataclass Python bất biến. Bảng đầy đủ các trường và cơ chế validation nằm trong [README cấu hình](./config/README.md).

| Cấu hình | Các giá trị mặc định hiện tại cần biết | Thành phần sử dụng |
|---|---|---|
| `EnvironmentConfig` | ID CartPole-v1/MountainCar-v0; master seed 42; giới hạn 500/200; MountainCar `goal_velocity=0.0`; headless | factory, inspection, thực nghiệm |
| `BaselineConfig` | 100 episode/môi trường; cửa sổ trượt 10; luồng `baseline`; Policy `random` | Random baseline |
| `DiscretizationConfig` | bốn chiều × 10 bin; các phạm vi hữu hạn được chọn; C-order; clipping/báo cáo | CartPole discretizer |
| `DPConfig` | γ=.99; tolerance và ngân sách VI/PI; giới hạn 200,000 mẫu; tên luồng sampling/validation riêng biệt | sampler, solver |
| `EvaluationConfig` | CartPole; 100 episode/Policy; luồng reset chung; namespace action seed riêng theo Policy; fallback đồng đều | So sánh Policy |

Thay đổi phạm vi bin/số lượng trạng thái/ngữ nghĩa chỉ số làm mất hiệu lực fingerprint của đặc tả và tất cả artifact mô hình/solver/Policy được suy ra. Thay đổi mẫu hoặc sampling seed làm thay đổi Empirical Model. Thay đổi `gamma`/tolerance của solver làm thay đổi output lập kế hoạch; thay đổi seed/số lượng đánh giá làm thay đổi quy trình so sánh. Giữ nguyên các giá trị mặc định để đối chiếu với output đã lưu.

## 14 Hướng dẫn module và API công khai

| API | Mục đích | Kết quả chính / ràng buộc |
|---|---|---|
| `make_environment(env_id, config)` | Xây dựng môi trường Gymnasium theo cấu hình | Từ chối ID chưa cấu hình, thiếu giới hạn bước và tùy chọn quản lý bị trùng |
| `get_runtime_report()` | Đọc các phiên bản package cố định và phiên bản quan sát được | Trả về `RuntimeReport`; không thực thi thực nghiệm |
| `inspect_environment(env_id, config)` / `collect_environment_infos(config)` | Đọc metadata môi trường | Hỗ trợ metadata cho CartPole-v1 và MountainCar-v0 |
| `make_random_policy(action_count, policy_id="random")` | Policy chọn hành động đồng đều | Callable nhận observation và NumPy RNG tường minh |
| `run_episode(env, policy, seeds, episode_index, transition_sink=None)` | Chạy một episode | Trả về `EpisodeResult`; kiểm tra action/reward và giữ cả hai cờ kết thúc |
| `run_episodes(env_id, policy, environment_config, seeds, transition_sink=None)` | Chạy theo lịch seed | Trả về tuple các bản ghi episode; đóng môi trường |
| `run_random_baseline(environment_config, config)` | Baseline trên các môi trường đã cấu hình | Trả về `BaselineResult` kèm metadata và thống kê tổng hợp |
| `describe_cartpole_mdp(info, gamma)` | Mô tả CartPole MDP | Yêu cầu observation bốn chiều và `0≤gamma<1` |
| `build_discretizer(config)`, `describe_discretization(discretizer)` | Xây dựng ánh xạ hữu hạn cho CartPole | 10,000 chỉ số thông thường + terminal sentinel với cấu hình mặc định |
| `collect_transitions(environment_config, discretizer, config, env_id=None, episodes_per_environment=100)` | Lấy mẫu các bản ghi transition | Trả về `SamplingResult`; giới hạn mẫu và metadata seed được biểu diễn rõ ràng |
| `estimate_empirical_mdp(samples, discretizer)`, `validate_empirical_mdp(model)`, `assess_model_predictions(model, heldout_samples)` | Xây dựng/kiểm tra MDP dạng thưa | Các hàng chưa biết vẫn không được hỗ trợ; chẩn đoán không chứng minh động lực học thực |
| `action_value`, `optimality_backup`, `policy_backup`, `optimality_residual` | Tính toán Bellman dạng thưa | Yêu cầu ngữ nghĩa mô hình/giá trị/Policy phù hợp |
| `value_iteration(model, config)`, `policy_iteration(model, config)` | Lập kế hoạch trong Empirical MDP | Trả về `DPResult`, được giới hạn bởi cấu hình solver |
| `make_dp_policy(...)`, `compare_policies(...)` | Chuyển đổi và đánh giá Policy đã lập kế hoạch | So sánh hiện tại chỉ cho phép CartPole-v1; fallback ngẫu nhiên đồng đều |
| `summarize_episodes`, `rolling_mean`, `compare_planning_results` | Thống kê tổng hợp/chỉ số so sánh | Độ lệch chuẩn mẫu sử dụng `ddof=1`; chỉ so sánh solver có fingerprint/gamma phù hợp |
| `plot_random_baseline`, `plot_discretization`, `plot_planning_convergence`, `plot_policy_comparison` | Trả về biểu đồ Matplotlib tĩnh | Hàm vẽ sử dụng các đối tượng kết quả; không chạy thực nghiệm |

Các import, tham số, exception và module sử dụng thực tế được mô tả chi tiết trong [README mã nguồn](./src/README.md). Các ví dụ bên dưới sử dụng đường dẫn import tồn tại trong notebook/mã nguồn.

## 15 Ví dụ input và output

Bảng sau phân biệt các kết quả đo lường đã lưu với hợp đồng kiểu dữ liệu/API.

| Ví dụ | Phân loại | Giá trị |
|---|---|---|
| `CartPole-v1` observation shape `(4,)`, action space `Discrete(2)` | `NOTEBOOK_OUTPUT_INSPECTED` | Output N02 đã lưu |
| `MountainCar-v0` observation shape `(2,)`, action space `Discrete(3)` | `NOTEBOOK_OUTPUT_INSPECTED` | Output N02 đã lưu |
| 10,000 trạng thái thông thường; `(4,2,7,1) → 4271` | `NOTEBOOK_OUTPUT_INSPECTED` | Output N05 đã lưu |
| `EpisodeResult(env_id, policy_id, episode_index, reset_seed, action_seed, episode_return, episode_length, terminated, truncated, fallback_steps)` | `DOCUMENTED_CONTRACT` | Danh sách trường từ `contracts.py`; không phải episode mới được đo |
| Fixture unit test Bellman: một trạng thái, các action có reward 2→terminal và reward 1→self-loop, `gamma=.9`, giá trị tối ưu 10/action 1 | `TEST_FIXTURE_INSPECTED` | Fixture kiểm thử xác định, không phải thực nghiệm môi trường |
| Q04E return trung bình Random 20.79, VI 210.57, PI 181.13 | `NOTEBOOK_OUTPUT_INSPECTED` | Output so sánh N11 đã lưu; chi tiết tại §17 |

Ví dụ gọi hàm, phù hợp với API mã nguồn thực tế:

```python
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.environments.inspection import collect_environment_infos

infos = collect_environment_infos(EnvironmentConfig())
for info in infos:
    print(info.env_id, info.observation_shape, info.action_count)
```

Đây là ví dụ sử dụng, không phải tuyên bố rằng lệnh đã được chạy trong quá trình xây dựng tài liệu. Không có bảng chuyển trạng thái bịa đặt hoặc reward thực nghiệm tổng hợp nào được trình bày như output quan sát được.

## 16 Phương pháp thực nghiệm

1. **Thiết lập/khảo sát môi trường:** sử dụng các ID, giới hạn và tùy chọn đã cấu hình; N01 kiểm tra phiên bản package chính xác; khảo sát môi trường ở chế độ headless.
2. **Random baseline:** 100 episode mỗi môi trường trong output N03 đã lưu, master seed 42, luồng seed `baseline` riêng theo môi trường, reset seed/action seed riêng biệt; cửa sổ trượt 10.
3. **Biểu diễn CartPole hữu hạn:** bốn phạm vi đã cấu hình, 10 bin mỗi chiều, C-order, 10,000 trạng thái thông thường cộng terminal sentinel.
4. **Lấy mẫu mô hình:** Random Policy đồng đều thu thập tối đa 200,000 transition CartPole; độ bao phủ được tổng hợp tại các mốc đã cấu hình. Termination và Truncation sử dụng ngữ nghĩa trạng thái kế tiếp khác nhau.
5. **Ước lượng/chẩn đoán mô hình:** ước lượng xác suất chuyển trạng thái dạng thưa và reward trung bình; kiểm tra các bất biến về shape/chuẩn hóa/số đếm; thu thập transition validation bằng luồng seed `validation` riêng để chẩn đoán khả năng hỗ trợ dự đoán/reward.
6. **Lập kế hoạch:** VI và PI dùng cùng fingerprint Empirical Model, hệ số chiết khấu `gamma=.99`, unknown-action mask và các giá trị biên terminal/trạng thái chưa biết. Thời gian được báo cáo riêng với sampling/xây dựng mô hình/đánh giá.
7. **So sánh rollout:** Random, VI và PI được đánh giá qua 100 episode CartPole mỗi Policy với cùng thứ tự reset seed; action RNG seed khác nhau theo Policy. Mô hình/discretizer/Policy được giữ cố định trong quá trình đánh giá.
8. **Chỉ số:** trung bình và độ lệch chuẩn mẫu, trung vị/phạm vi, độ dài trung bình, số lần Termination/Truncation, tần suất fallback; biểu đồ thể hiện phân phối/đường biểu diễn. Một lần chạy đánh giá đã lưu cho mỗi Policy không đủ để khẳng định ý nghĩa thống kê.

Mã nguồn và output notebook xác lập quy trình này. Không có thực nghiệm mới nào được thực thi để xây dựng tài liệu.

## 17 Kết quả thực nghiệm

### 17.1 Khảo sát môi trường (N02)

| Môi trường | Observation / loại | Action | Reward | Termination | Truncation |
|---|---|---|---|---|---|
| CartPole-v1 | 4 thành phần liên tục: vị trí, vận tốc, góc cột, vận tốc góc | 2 action rời rạc: đẩy trái/phải | +1 mỗi bước, kể cả bước terminal | `|cart position| > 2.4 m` hoặc `|pole angle| > 12°` | TimeLimit tại 500 bước |
| MountainCar-v0 | 2 thành phần liên tục: vị trí và vận tốc xe | 3 action rời rạc: trái, không gia tốc, phải | −1 mỗi bước, kể cả bước terminal | vị trí ≥0.5 và vận tốc ≥0.0 | TimeLimit tại 200 bước |

Đây là các output N02 đã lưu từ lần chạy Gymnasium với phiên bản cố định và metadata môi trường của phần triển khai.

### 17.2 Random Agent baseline (N03)

| Môi trường | Episode | Return trung bình | Độ lệch chuẩn mẫu | Trung vị | Min–max | Độ dài episode trung bình | Kết thúc quan sát được trong diễn giải đã lưu |
|---|---:|---:|---:|---:|---:|---:|---|
| CartPole-v1 | 100 | 21.20 | 9.3041 | 19 | 8–70 | 21.20 | Diễn giải ghi nhận cả 100 episode đều terminated |
| MountainCar-v0 | 100 | −200.00 | 0.0000 | −200 | −200–−200 | 200.00 | Diễn giải ghi nhận cả 100 episode đều truncated |

Đối tượng thống kê tổng hợp được lưu trong output N03. Số lượng theo từng loại kết thúc xuất hiện trong phần diễn giải Markdown N03 thay vì `EpisodeSummary` được hiển thị, vì vậy bảng ghi rõ nguồn gốc của chúng. Policy không phụ thuộc trạng thái; return MountainCar không đổi ở −200 có nghĩa là các episode đạt giới hạn bước trong lần chạy đã lưu đó, không phải Policy đã học.

### 17.3 State Discretization (N05)

Các bin mặc định là `(10,10,10,10)`, tạo ra `N=10,000` trạng thái thông thường và terminal sentinel `10,000`. Notebook xác minh ví dụ flatten/unflatten `4271 ↔ (4,2,7,1)`. Số lượng trạng thái được trình bày là 625 (`5⁴`), 10,000 (`10⁴`) và 160,000 (`20⁴`). Tại thời điểm đọc độ bao phủ với 200,000 mẫu, số lần clipping theo từng chiều là `(0,6,0,0)`; đây là chẩn đoán sampling, không phải giới hạn áp dụng cho mọi observation có thể xảy ra.

### 17.4 Kết quả Empirical MDP (N06–N07)

| Chỉ số | Giá trị đã lưu |
|---|---:|
| Transition đã thu thập | 200,000 (đạt giới hạn mẫu) |
| Trạng thái thông thường duy nhất | 648 / 10,000 |
| Cặp state-action đã biết / cạnh tới trạng thái kế tiếp | 1,103 / 4,214 |
| Trạng thái thông thường không được hỗ trợ | 93.52% |
| Số lượt ghé thăm mỗi cặp đã biết, trung vị / lớn nhất | 5 / 4,697 |
| Natural Termination / Truncation | 8,973 / 0 |
| Kiểm định cấu trúc mô hình | `is_valid=True`; 1,103 hàng đã biết, 18,897 hàng chưa biết |
| Sai số tổng xác suất hàng transition lớn nhất | `2.220446049250313e-16`; sai số bảo toàn số đếm 0 |
| Transition validation / cặp được bao phủ | 200,000 / 199,734 (tỷ lệ 0.99867) |
| Số lần successor nằm trong tập hỗ trợ / tỷ lệ | 198,879 / 0.995719 |
| Xác suất được gán trung bình / sai số tuyệt đối reward | 0.359025 / 0.0 |

Quá trình thu thập mẫu dự đoán sử dụng luồng seed `validation` khác trong mã N07 đã lưu. Các chỉ số này là chẩn đoán trên mẫu hữu hạn theo phân phối đó; chúng không chứng minh động lực học chuyển trạng thái chính xác hoặc độ bao phủ rộng của lưới 10,000 trạng thái.

### 17.5 Value Iteration (N08/N10)

Output đã lưu: `converged=True`, lý do dừng `TOLERANCE_REACHED`, 1,376 sweep, final optimality residual `9.8634256e-7`, thời gian lập kế hoạch thực tế `0.3253 s`. Các bộ đếm so sánh ghi nhận 1,517,728 phép tính backup và 5,798,464 lượt đánh giá cạnh tới trạng thái kế tiếp.

### 17.6 Policy Iteration (N09/N10)

Output đã lưu: `converged=True`, lý do dừng `POLICY_STABLE`, 8 vòng lặp ngoài, tổng cộng 14,672 sweep đánh giá bên trong, final residual `9.8843316e-9`, thời gian lập kế hoạch thực tế `1.5595 s`. Các bộ đếm so sánh ghi nhận 9,507,456 phép tính backup và 61,827,808 lượt đánh giá cạnh tới trạng thái kế tiếp.

### 17.7 So sánh Policy cuối cùng (N11)

Tất cả Policy đều có 100 episode; Random được chạy lại trên các seed đánh giá cuối cùng thay vì tái sử dụng mẫu baseline Q03.

| Chỉ số | Random Agent | Value Iteration | Policy Iteration |
|---|---:|---:|---:|
| Return trung bình | 20.79 | **210.57** | 181.13 |
| Độ lệch chuẩn mẫu (`ddof=1`) | 9.3887 | 72.4412 | 67.6337 |
| Return trung vị | 20 | 200 | 163 |
| Return nhỏ nhất / lớn nhất | 8 / 52 | 101 / 500 | 101 / 500 |
| Độ dài episode trung bình | 20.79 | 210.57 | 181.13 |
| Số lần Termination | 100 | 98 | 98 |
| Số lần Truncation | 0 | 2 | 2 |
| Tần suất fallback | N/A | 0.0000 | 0.0000 |
| Thời gian lập kế hoạch | N/A | 0.3253 s | 1.5595 s |
| Hội tụ lập kế hoạch | N/A | True | True |

Output N10 đã lưu cũng ghi nhận chênh lệch giá trị lớn nhất `9.7645822e-5`, 15 khác biệt action và `agreed_within_tolerance=False` tại tolerance `1e-6`. Không mô tả VI và PI là đồng nhất trong tolerance đó. Cả hai cờ `converged` của solver sử dụng điều kiện dừng/residual riêng của chúng.

### 17.8 Diễn giải khoa học và giới hạn nguồn gốc bằng chứng

Trong một lần so sánh đã lưu này, cả hai DP Policy phụ thuộc trạng thái đều có return trung bình cao hơn Random. VI vượt PI 29.44 về return trung bình; chênh lệch này mang tính mô tả, không phải kết quả kiểm định ý nghĩa thống kê. Độ phân tán return của DP lớn hơn và cả hai Policy đều chạm giới hạn Truncation 500 bước hai lần. Random có độ phân tán thấp hơn nhưng return thấp hơn nhiều. Mô hình được hỗ trợ bao phủ 648 trong 10,000 trạng thái thông thường, tuy nhiên không có fallback nào xảy ra trong các rollout đánh giá DP cụ thể này.

Cần thận trọng với thời gian lập kế hoạch: output mã N08/N09 đã lưu và bảng so sánh do N10 tạo ra ghi nhận **0.3253 s / 1.5595 s**, trong khi phần diễn giải Markdown Q04D sau đó ghi **0.357 s / 1.668 s**. README sử dụng cặp giá trị output mã đã lưu và ghi nhận các giá trị diễn giải mâu thuẫn tại đây; notebook không được chạy lại. Phần diễn giải Q04D cũng tuyên bố rằng một lần chạy lại VI với tolerance chặt hơn tạo ra chênh lệch giá trị nhỏ hơn, nhưng không có output mã đã lưu tương ứng, vì vậy tuyên bố đó vẫn là **UNVERIFIED** trong báo cáo này.

Các biểu đồ đã lưu bao gồm đường biểu diễn baseline, trực quan hóa rời rạc hóa, chẩn đoán solver và trung bình/phân phối/đường biểu diễn return của Policy được nhúng trong output notebook. Chúng không được trích xuất thành các asset bổ sung; xem [notebook chính thức](./notebook/lab1_reinforcement_learning_baseline.ipynb).

## 18 Các câu hỏi và câu trả lời học thuật

- **Q03a–d:** Return trung bình của baseline đã lưu là 21.2 đối với CartPole và −200 đối với MountainCar. Random Policy có xác suất hành động cố định; xu hướng của trung bình mẫu không phải sự hội tụ của quá trình học. Policy có xét trạng thái có thể đưa ra quyết định dựa trên observation, nhưng lợi ích của chúng phải được kiểm tra trong các rollout có điều kiện tương ứng.
- **Q04A-a/b:** Bốn biến observation của CartPole là liên tục, vì vậy Tabular DP không thể trực tiếp liệt kê không gian trạng thái ban đầu. Lab này tạo ra mô hình xấp xỉ hữu hạn và Empirical Model để thực hiện backup kỳ vọng.
- **Q04B-a/b:** Nhiều bin hơn làm số lượng trạng thái tăng theo tích (`k⁴`); biểu diễn mịn hơn có thể giảm sai số do gộp trạng thái nhưng làm tăng nhu cầu tính toán/dữ liệu và nguy cơ độ bao phủ thưa.
- **Q04C-a/b:** Không có số lượng mẫu chung cho mọi bài toán. Ở đây, 200,000 transition chỉ hỗ trợ 648 trạng thái thông thường và 1,103 cặp state-action. Tính hợp lệ về cấu trúc và tỷ lệ hỗ trợ validation cao không chứng minh động lực học chính xác hoặc độ bao phủ trạng thái hoàn chỉnh.
- **Q04D-a/b:** Theo output mã đã lưu, VI nhanh hơn về thời gian thực thi và sử dụng ít backup/lượt đánh giá cạnh được ghi nhận hơn PI trong lần chạy này. Một sweep VI và một vòng lặp ngoài PI là hai đơn vị khác nhau. PI đạt final residual nhỏ hơn; hai kết quả không đáp ứng tolerance đồng nhất giá trị đã chỉ định trong phép so sánh đã lưu.
- **Q04E-a/b/c:** Cả hai DP Policy vượt Random về return trung bình trong lần so sánh duy nhất này. Random biến động ít nhất nhưng hiệu suất thấp nhất; PI có độ lệch chuẩn mẫu thấp hơn VI một chút. Hội tụ lập kế hoạch khác với hiệu suất rollout của Policy cố định. Không có bằng chứng hỗ trợ tuyên bố về ý nghĩa thống kê hoặc độ ổn định qua nhiều lần chạy.
- **Q05-a:** Các backup kỳ vọng VI/PI này cần mô hình môi trường hoặc cơ chế tính kỳ vọng tương đương; Lab này sử dụng `EmpiricalMDP`.
- **Q05-b:** Simulator không cung cấp bảng chuyển trạng thái hữu hạn cho cách rời rạc hóa được chọn, vì vậy Lab ước lượng `P_hat`/`R_hat` từ các transition. Nếu đã biết một mô hình chính xác phù hợp, việc ước lượng từ mẫu sẽ không cần thiết.
- **Q05-c:** 100,000 trạng thái không phải hoàn toàn bất khả thi. Một probability tensor dense float64 với 2 action cần `N×A×N×8 = 160,000,000,000` byte (160 GB, khoảng 149 GiB), chưa tính overhead; tính khả thi của biểu diễn thưa phụ thuộc vào số cạnh, độ bao phủ action, số sweep và phần cứng. Đây là ước lượng lý thuyết, không phải bộ nhớ đã đo.
- **Q05-d:** Các phương pháp dạng bảng cần trạng thái và hàng mô hình có thể liệt kê; một không gian liên tục không thể được biểu diễn trực tiếp bằng bảng hữu hạn. State Discretization là phép xấp xỉ và chịu ảnh hưởng của việc gộp trạng thái và sự tăng số chiều.
- **Q05-e:** Model-based DP hỗ trợ lập kế hoạch có hệ thống và có thể tái sử dụng mà không cần tương tác môi trường mới tại mỗi Bellman backup. Chất lượng Policy phụ thuộc vào độ bao phủ/độ chính xác của mô hình và biểu diễn trạng thái; hội tụ trên mô hình xấp xỉ không chứng minh tính tối ưu trên CartPole liên tục.

## 19 Kiểm thử và đảm bảo chất lượng

Lab có hai module kiểm thử hiện tại dưới [`__tests__/`](./__tests__/README.md): `test_discretization.py` (3 hàm) và `test_dynamic_programming.py` (5 hàm). Chúng kiểm tra validation/fingerprint cấu hình, metadata MDP, rời rạc hóa/indexing/clipping, phép tính trên fixture Bellman, kết quả fixture VI/PI, so sánh/biểu đồ lập kế hoạch và các bất biến của Empirical Model được lấy mẫu. [`config/__tests__/`](./config/__tests__/README.md) và [`src/__tests__/`](./src/__tests__/README.md) chỉ chứa placeholder.

Để chạy bộ kiểm thử hiện tại từ thư mục gốc repository trong môi trường đã cài pytest:

```sh
python -m pytest src/lab/lab_1/__tests__/ -v
```

Phiên bản `pytest` không được cố định trong requirements runtime của Lab. Nhiệm vụ xây dựng tài liệu này không thực thi kiểm thử: **`NOT_RUN_IN_CURRENT_TASK`**. Không tuyên bố kết quả pass/fail hoặc tỷ lệ coverage.

## 20 Khả năng tái lập

- Sử dụng các phiên bản package cố định chính xác và phiên bản Python tương thích với NumPy 2.5.5; output runtime đã lưu là Python 3.14.8.
- Giữ thư mục làm việc tại thư mục gốc repository và chọn interpreter Jupyter tương ứng.
- Giữ nguyên master seed 42 và các luồng được đặt tên riêng cho `baseline`, `sampling`, `validation` và `evaluation`.
- Khởi động lại kernel và chạy các cell tuần tự; kiểm tra N01 trước các cell môi trường hoặc thực nghiệm.
- Giữ nguyên các giá trị mặc định của môi trường, rời rạc hóa, solver và đánh giá khi so sánh với output đã lưu.
- Diễn giải fingerprint cấu hình/mô hình như các phép kiểm tra định danh. `source_revision` là `None` trong metadata đã lưu và các bản ghi này không bảo đảm kết quả giống nhau từng bit trên mọi nền tảng.

## 21 Xử lý sự cố

| Vấn đề | Triệu chứng quan sát được | Nguyên nhân có thể | Cách xử lý | Trạng thái bằng chứng |
|---|---|---|---|---|
| Python 3.10 với NumPy 2.5.5 | pip không tìm thấy bản phân phối NumPy tương thích | Interpreter thấp hơn yêu cầu tương thích của package | Sử dụng Python ≥3.12; xem [bản ghi lỗi](../../../docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md) | Sự cố trong quá khứ được ghi nhận RESOLVED |
| Lệnh/đường dẫn kích hoạt sai | Interpreter khác với venv dự kiến | Cú pháp kích hoạt không phù hợp shell/nền tảng | Kích hoạt script dành riêng cho nền tảng của môi trường và xác nhận `python --version` | Hướng dẫn xử lý sự cố có thể xảy ra |
| Import notebook thất bại | `ModuleNotFoundError: src...` | cwd của kernel không phải thư mục gốc repository | Chuyển cwd về thư mục gốc checkout, khởi động lại và chạy tất cả | Hướng dẫn thiết lập notebook |
| N01 báo sai khác | Output package “Thiếu”/“Lệch” hoặc phát sinh `RuntimeError` | Sai kernel hoặc các phiên bản cố định chưa được cài trong interpreter đã chọn | Chọn đúng kernel/cài đúng phiên bản cố định, chạy lại N01 | Hành vi từ mã nguồn/notebook |
| N01 chứa tên repo cũ | Đường dẫn fallback ghi tên `TOTAL_LAB-PRACTICE_REINFORCEMENT_LEARNING` | Đường dẫn Markdown notebook không khớp định danh repo thực tế | Sử dụng thư mục gốc checkout thực tế; bản thân notebook được bảo vệ | Đã quan sát sai khác mã nguồn |
| Thời gian solver trong diễn giải và output khác nhau | Văn bản Q04D và số liệu N08–N10 mâu thuẫn | Nội dung notebook dường như chứa các kết quả đo khác nhau | Sử dụng output đã lưu theo từng cell và giữ nguyên sai khác; không chạy lại để xây dựng tài liệu | Đã quan sát sai khác |

## 22 Hạn chế

- **Lấy mẫu hữu hạn:** 93.52% lưới trạng thái thông thường đã cấu hình không có hàng action được hỗ trợ trong mô hình đã lưu.
- **Xấp xỉ mô hình:** các ước lượng chuyển trạng thái/reward phụ thuộc vào mẫu Random Agent hữu hạn và phân phối validation.
- **Gộp trạng thái/clipping:** observation liên tục được gộp thành các bin; các phạm vi vận tốc đã cấu hình là hữu hạn mặc dù giới hạn observation của Gymnasium không bị chặn đối với các thành phần vận tốc.
- **Giá trị biên trạng thái chưa biết:** giá trị lập kế hoạch bằng 0 cho các trạng thái không được hỗ trợ là một giản lược tường minh.
- **Khác biệt mục tiêu lập kế hoạch/đánh giá:** solver tối ưu return có chiết khấu trên mô hình xấp xỉ; rollout báo cáo return môi trường không chiết khấu.
- **Một lần chạy so sánh:** không có khoảng tin cậy, kiểm định ý nghĩa thống kê theo cặp hoặc lần chạy đánh giá độc lập lặp lại nào được báo cáo.
- **So sánh solver:** kết quả đã lưu có 15 khác biệt Policy và chênh lệch giá trị vượt `1e-6`; phần diễn giải mô tả một lần chạy bổ sung với tolerance chặt hơn mà không có bằng chứng output mã đã lưu.
- **Nguồn gốc runtime:** metadata kernel/N01 hiển thị Python 3.14.8 trong khi diễn giải Q03 gần đó ghi Python 3.12.15; các chỉ số môi trường và solver đã lưu không được âm thầm gộp giữa các lần chạy.
- **Nền tảng/phiên bản mã nguồn:** metadata đã lưu không ghi `source_revision`; khả năng tái lập giống nhau từng bit trên nhiều nền tảng chưa được xác lập.

Đây là các giới hạn về xấp xỉ/bằng chứng, không phải khẳng định rằng phần triển khai có lỗi.

## 23 Hướng cải tiến trong tương lai (chỉ đề xuất)

Những hướng nghiên cứu tiếp theo có thể thực hiện—**chưa được triển khai trong Lab 1**—bao gồm đánh giá với nhiều seed kèm khoảng bất định, các chiến lược mở rộng/thích ứng độ bao phủ, hiệu chuẩn mô hình và phân tích bất định, so sánh độ nhạy đối với tolerance một cách có hệ thống, tối ưu hóa lập kế hoạch dạng thưa, rời rạc hóa thích ứng hoặc Value Function Approximation và một phép so sánh có phạm vi riêng với các phương pháp Model-free như Q-Learning/SARSA hoặc Deep RL. Công việc tương lai cần xác định quy trình đánh giá và phạm vi phê duyệt trước khi thay đổi phần triển khai.

## 24 Hướng dẫn mở rộng dự án

- Đặt các thiết lập môi trường/baseline/rời rạc hóa/DP/đánh giá vào các dataclass tương ứng dưới [`config/`](./config/README.md).
- Đặt các hợp đồng dữ liệu/kết quả có thể tái sử dụng vào [`src/contracts.py`](./src/contracts.py), để các thành phần sử dụng import kiểu dữ liệu dùng chung thay vì tự tạo schema cục bộ trong notebook.
- Bổ sung phần triển khai thuật toán vào package phù hợp dưới [`src/`](./src/README.md); bảo toàn ranh giới trách nhiệm môi trường/thực nghiệm/MDP/đánh giá.
- Bổ sung chỉ số vào [`src/evaluation/`](./src/evaluation/) và biểu đồ vào [`src/visualization/`](./src/visualization/).
- Chỉ đặt các bài kiểm thử tương lai tại vị trí được quy tắc quản lý kiểm thử repository và kế hoạch đã phê duyệt cho phép.
- Sử dụng cell notebook để điều phối, giải thích, vẽ biểu đồ và diễn giải; không đặt các vòng lặp thuật toán chính thức trong mã notebook.
- Cập nhật README chuyên biệt cho trách nhiệm được thay đổi, sau đó cập nhật báo cáo này khi hành vi liên quan nhiều thành phần hoặc bằng chứng thay đổi.

## 25 Bản đồ tài liệu

| Tài liệu | Mục đích | Đối tượng đọc | Liên kết |
|---|---|---|---|
| Báo cáo chính Lab 1 | Dự án, khoa học, kiến trúc, kết quả và hướng dẫn làm quen | Sinh viên, giảng viên, lập trình viên | Tài liệu này |
| Lớp mã nguồn | Trách nhiệm module/API/dependency | Lập trình viên | [src/README.md](./src/README.md) |
| Cấu hình | Các class cấu hình, giá trị mặc định, validation/mất hiệu lực | Người xây dựng thực nghiệm | [config/README.md](./config/README.md) |
| Notebook | Kernel, bản đồ N00–N13, bằng chứng và hướng dẫn chạy | Người dùng/người đánh giá notebook | [notebook/README.md](./notebook/README.md) |
| Kiểm thử cấp Lab | Danh mục kiểm thử và lệnh | Người đóng góp/người đánh giá | [__tests__/README.md](./__tests__/README.md) |
| Thư mục kiểm thử cấu hình | Trạng thái placeholder hiện tại | Người đóng góp | [config/__tests__/README.md](./config/__tests__/README.md) |
| Thư mục kiểm thử mã nguồn | Trạng thái placeholder hiện tại và chỉ dẫn tới kiểm thử tập trung | Người đóng góp | [src/__tests__/README.md](./src/__tests__/README.md) |
| Notebook chính thức | Giải thích, lời gọi mã, output và biểu đồ đã lưu | Sinh viên/người đánh giá | [lab1_reinforcement_learning_baseline.ipynb](./notebook/lab1_reinforcement_learning_baseline.ipynb) |
| Kế hoạch tổng thể Lab | Yêu cầu/phân công quyền sở hữu và lịch sử triển khai | Người đánh giá dự án | [plan_overview.md](../../../docs/plan/plan_overview/lab/lab1/plan_overview.md) |

## 26 Kết luận

Lab 1 triển khai một bài thực hành lập kế hoạch dựa trên mô hình từ đầu đến cuối: Random baseline có seed, biểu diễn trạng thái CartPole hữu hạn, Empirical Model dạng thưa, VI/PI dựa trên Bellman và đánh giá rollout với cùng reset seed. Trong lần đánh giá đã lưu, cả hai DP Policy vượt return trung bình của Random; VI có trung bình cao nhất trong lần chạy đó. Độ bao phủ thưa, xấp xỉ trạng thái liên tục, một lần chạy đánh giá duy nhất và phép so sánh solver không đạt tolerance đồng nhất giá trị làm giới hạn các kết luận khoa học.

Mã nguồn và notebook thiết lập quy trình học tập đồng thời giữ phần triển khai, cấu hình, điều phối thực nghiệm, đánh giá và trực quan hóa trong các module riêng biệt. Các output được trình bày là bằng chứng notebook đã lưu; nhiệm vụ xây dựng tài liệu này không chạy mã nguồn, kiểm thử hoặc thực nghiệm.

## 27 Tài liệu tham khảo và lời cảm ơn

### Môn học và lý thuyết

- `Lab1.pdf`, `Chapter1.pdf`, `Chapter2.pdf` và `Chapter3 (1).pdf` được nêu tên là tài liệu môn học trong kế hoạch dự án/tài liệu tham chiếu notebook, nhưng các PDF đó không được tìm thấy trong bản checkout này (`NOT_AVAILABLE` cục bộ).
- Richard S. Sutton và Andrew G. Barto, *Reinforcement Learning: An Introduction*, ấn bản thứ 2, MIT Press, 2018, đặc biệt là MDP hữu hạn và Dynamic Programming. [Trang ấn bản MIT Press](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2).

### Tài liệu phần mềm

- Tài liệu tham chiếu môi trường [Gymnasium CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/) và [MountainCar](https://gymnasium.farama.org/environments/classic_control/mountain_car/).
- [API môi trường Gymnasium](https://gymnasium.farama.org/api/env/) cho giao diện reset/step và các cờ episode.
- [NumPy `Generator`](https://numpy.org/doc/stable/reference/random/generator.html) cho các luồng số ngẫu nhiên tường minh.
- [Matplotlib Figure API](https://matplotlib.org/stable/api/figure_api.html) cho các đối tượng trả về của hàm vẽ.
- [Hướng dẫn sử dụng Jupyter Notebook](https://jupyter-notebook.readthedocs.io/en/stable/notebook.html) cho giao diện thực thi notebook.

### Lời cảm ơn

Cảm ơn Thường, Viên, Lạc, Minh và Nhật vì các phần việc được phân công, ghi nhận trong kế hoạch Lab và notebook. Tên được giữ nguyên như đã cung cấp. Không suy diễn giấy phép, chủ sở hữu bản quyền hoặc thông tin người đóng góp bên ngoài tại đây.

## 28 Chân trang tài liệu

**REINFORCEMENT_LEARNING · LAB 1 · NỀN TẢNG REINFORCEMENT LEARNING**

[Quay lại đầu trang](#lab-1--nền-tảng-reinforcement-learning) · [Bản đồ tài liệu Lab](#25-bản-đồ-tài-liệu) · [Notebook chính thức](./notebook/lab1_reinforcement_learning_baseline.ipynb)
