# Reinforcement Learning — Labs & Practices

- **Motivation/Background**: Repository này tập hợp bài tập và phần triển khai Reinforcement Learning. Theo trạng thái đã kiểm tra, Lab 1 là khu vực duy nhất có source, config, notebook và tests; các thư mục cùng cấp còn lại là placeholder.
- **Purpose**: Tạo điểm vào có căn cứ cho toàn repository, giải thích quy trình Lab 1 đang triển khai và dẫn người đọc tới mã nguồn cùng bằng chứng thí nghiệm đã lưu.
- **Overview Pipeline**: Học vòng lặp Agent–Environment → xem trạng thái triển khai thực tế → học hoặc tái lập Lab 1 → phân biệt kết quả quan sát với lý thuyết và đề xuất tương lai.
- **Detailed Plan**: Danh tính/tổng quan; kiến thức RL; kiến trúc và danh mục thực tế; cài đặt/chạy/cấu hình; bằng chứng thí nghiệm và QA; quản trị/tái lập; tiến độ, giới hạn, lộ trình và tham khảo.
- **References**: [Lab 1 report](src/lab/lab_1/README.md); [Lab 1 notebook](src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb); [Rule Code](docs/rule_for_human%26AI/rule_code/rule_code.md); official software documentation listed in §32.
- **Created**: 2026-12-10T16:22:15+07:00
- **Last Updated**: 2026-12-13T10:25:00+07:00

---

<a id="top"></a>

<div align="center">
  <img src="assets/rl_repository_banner.svg" alt="Reinforcement Learning Labs and Practices: an agent interacts with an environment through state, action and reward transitions" width="100%" />
  <p><strong>THEORY · IMPLEMENTATION · EXPERIMENTATION · EVALUATION</strong></p>
  <p>Học cách ra quyết định tuần tự qua bài tập có thể tái lập và triển khai dựa trên bằng chứng.</p>
  <p>
    <img src="https://img.shields.io/badge/Python-Lab%201%20source-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python is used by the Lab 1 implementation" />
    <img src="https://img.shields.io/badge/Gymnasium-1.4.0-4B8BBE?style=for-the-badge" alt="Gymnasium 1.4.0 pinned for Lab 1" />
    <img src="https://img.shields.io/badge/NumPy-2.5.5-013243?style=for-the-badge&amp;logo=numpy&amp;logoColor=white" alt="NumPy 2.5.5 pinned for Lab 1" />
    <img src="https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=for-the-badge&amp;logo=matplotlib&amp;logoColor=white" alt="Matplotlib 3.11.2 pinned for Lab 1" />
    <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&amp;logo=jupyter&amp;logoColor=white" alt="Jupyter Notebook is the Lab 1 experiment interface" />
  </p>
  <p>
    <img src="https://img.shields.io/badge/REINFORCEMENT%20LEARNING-Academic%20Study-2563EB?style=flat-square" alt="Reinforcement Learning academic study" />
    <img src="https://img.shields.io/badge/MDP-Dynamic%20Programming-22D3EE?style=flat-square&amp;logoColor=020617" alt="Markov Decision Processes and Dynamic Programming topics" />
    <img src="https://img.shields.io/badge/Experiments-Saved%20Evidence-F5B942?style=flat-square" alt="Scientific experiments documented with saved evidence" />
    <img src="https://img.shields.io/badge/Docs-Markdown%20%7C%20Mermaid-64748B?style=flat-square&amp;logo=markdown&amp;logoColor=white" alt="Markdown and Mermaid documentation" />
  </p>
</div>

> Các phiên bản dependency hiển thị ở đây chỉ áp dụng cho **Lab 1**. Repository không có pin phiên bản Python hay dependency manifest chung ở root. Đây là badge giới thiệu công nghệ, không phải trạng thái build, test, coverage, license hoặc mức độ hoàn thành.

<p align="center">
  <a href="#project-overview">Tổng quan</a> ·
  <a href="#system-architecture">Kiến trúc</a> ·
  <a href="#lab-catalog">Labs</a> ·
  <a href="#algorithm-catalog">Thuật toán</a> ·
  <a href="#installation">Cài đặt</a> ·
  <a href="#experimental-results">Kết quả</a> ·
  <a href="#documentation-system">Tài liệu</a> ·
  <a href="#research-roadmap">Định hướng</a>
</p>

---

## Mục lục

| Nhóm phần | Nhóm phần |
|---|---|
| [00 Danh tính](#repository-identity) · [01 Tổng quan](#project-overview) · [02 Bài toán](#problem-statement) · [03 Mục tiêu](#project-objectives) · [04 Bản đồ kiến thức](#reinforcement-learning-knowledge-map) · [05 Tính năng](#main-features) · [06 Công nghệ](#technology-stack) | [07 Kiến trúc](#system-architecture) · [08 Cấu trúc](#repository-structure) · [09 Labs](#lab-catalog) · [10 Practices](#practice-catalog) · [11 Thuật toán](#algorithm-catalog) · [12 Lý thuyết](#theoretical-foundations) |
| [13 Cài đặt](#installation) · [14 Cách chạy](#how-to-run) · [15 Cấu hình](#configuration-management) · [16 Ví dụ](#example-input-and-output) · [17 Phương pháp](#scientific-experimentation) · [18 Kết quả](#experimental-results) · [19 Kiểm thử](#testing-and-quality-assurance) | [20 Tài liệu](#documentation-system) · [21 Quy trình](#development-workflow) · [22 Tiêu chuẩn](#coding-standards-and-architecture-governance) · [23 Cộng tác](#human-and-ai-collaboration) · [24 Tái lập](#reproducibility) · [25 Sự cố](#troubleshooting) |
| [26 Tiến độ](#implementation-progress) · [27 Giới hạn](#limitations) · [28 Cải tiến/lộ trình](#future-improvements) · [29 Mở rộng](#contribution-and-extension-guide) · [30 Đóng góp](#contributors-and-acknowledgements) | [31 Điều hướng](#documentation-navigation) · [32 Tham khảo](#references-and-academic-resources) · [33 License](#license-and-usage-notes) · [34 Kết luận](#conclusion-and-project-vision) · [35 Footer](#repository-footer) |

<a id="repository-identity"></a>
## 00 · 🌐 Danh tính dự án

Mã dự án là `REINFORCEMENT_LEARNING`; tên thư mục repository được viết `LAB&PARACTICE_REINFORCEMENT_LEARNING`. Cả hai đều được giữ nguyên. Đây là workspace học thuật và kỹ thuật để học Reinforcement Learning (RL), lưu lại thí nghiệm và tổ chức công việc triển khai.

**Giới hạn bằng chứng hiện tại:** Lab 1 có phần triển khai và notebook chứa kết quả đã lưu. Thư mục Lab 2–4 hiện chỉ có tài liệu placeholder. Không tìm thấy Practice implementation. README này mô tả checkout đã kiểm tra trong nhiệm vụ này; không tuyên bố toàn bộ khóa học đã hoàn tất hoặc đây là nền tảng RL production.

<a id="project-overview"></a>
## 01 · 🌐 Tổng quan dự án

RL nghiên cứu cách agent chọn hành động theo thời gian khi kết quả phụ thuộc vào trạng thái hiện tại và các quyết định trước đó. Repository hiện minh họa chủ đề này qua Lab 1: baseline Random Agent trong Gymnasium, xấp xỉ trạng thái hữu hạn cho CartPole, transition/reward model ước lượng từ dữ liệu, bộ giải Dynamic Programming và rollout trên environment.

Repository còn có các khu vực cấp cao `coursework`, `presentation` và `libs/shared`. Các file hiện tại chỉ là README rỗng hoặc marker `.gitkeep`; đây là khung tổ chức, không phải bằng chứng về module đã hoàn thành. Phần triển khai, cấu hình, notebook và kiểm thử chi tiết của Lab 1 nằm trong [bộ tài liệu Lab 1](src/lab/lab_1/README.md).

<a id="problem-statement"></a>
## 02 · 🎯 Bài toán

Agent trong RL quan sát state/observation, chọn action rồi nhận reward và observation kế tiếp từ environment. Thách thức chính là chọn hành động giúp tăng return dài hạn khi kết quả transition có tính bất định.

Lab 1 tập trung vào một trở ngại kỹ thuật cụ thể: CartPole có observation liên tục, còn Dynamic Programming dạng bảng cần state hữu hạn cùng transition/reward model. Lab rời rạc hóa observation space và ước lượng empirical model sparse từ các lượt tương tác được lấy mẫu. Vì vậy planner giải bài toán **xấp xỉ đã rời rạc hóa và lấy mẫu**; solver hội tụ không chứng minh policy tối ưu cho simulator liên tục ban đầu.

<a id="project-objectives"></a>
## 03 · 📌 Mục tiêu dự án

### Mục tiêu học thuật

 - Giải thích tương tác Agent–Environment, Markov Decision Process (MDP), return và value function.
 - Liên hệ phương trình Bellman expectation/optimality với Value Iteration và Policy Iteration.
 - Phân biệt model-based planning với học trực tiếp từ tương tác.

### Mục tiêu kỹ thuật

 - Tách cấu hình, xử lý environment, điều phối thí nghiệm, tiện ích MDP, planning, evaluation và plotting của Lab 1 thành các module riêng.
 - Ghi seed, configuration fingerprint, convergence diagnostics và rollout summary trong kết quả thí nghiệm.
 - Phân biệt rõ hành vi thể hiện trong source với kết quả notebook lịch sử.

### Trạng thái bằng chứng

Các mục tiêu trên mô tả phạm vi Lab 1 hiện có. Không suy diễn mục tiêu hoặc trạng thái hoàn thành của Lab 2–4 hay chương trình Practice từ thư mục rỗng.

<a id="reinforcement-learning-knowledge-map"></a>
## 04 · 🧠 Bản đồ kiến thức Reinforcement Learning

Sơ đồ phân biệt các khái niệm được dùng trong triển khai Lab 1 với những nhánh rộng hơn hiện chưa được triển khai tại đây.

```mermaid
flowchart LR
  RL["Reinforcement Learning"] --> F["Foundations"]
  RL --> M["MDP and return"]
  RL --> P["Planning"]
  RL --> L["Learning from interaction"]
  F --> AE["Agent · Environment · Reward"]
  M --> VF["Value functions and Bellman equations"]
  P --> DP["Dynamic Programming"]
  DP --> VI["Value Iteration · implemented in Lab 1"]
  DP --> PI["Policy Iteration · implemented in Lab 1"]
  P --> MB["Model-based planning"]
  MB --> DISC["Discretization and empirical model · Lab 1"]
  L --> MC["Monte Carlo · not implemented"]
  L --> TD["Temporal Difference · not implemented"]
  TD --> QL["Q-Learning / SARSA · proposed study"]
  RL --> DRL["Deep RL · not implemented"]
  RL --> MARL["Multi-Agent RL · not implemented"]
```

Các nhánh Monte Carlo, Temporal Difference và Deep/Multi-Agent RL chỉ nhằm định hướng khái niệm; không được hiểu là tính năng đã triển khai hay công việc đã lên lịch.

<a id="main-features"></a>
## 05 · ⚡ Tính năng chính

| Năng lực | Bằng chứng hiện có | Phạm vi |
|---|---|---|
| Khám phá environment và chạy episode | Source modules và output notebook Lab 1 đã lưu | CartPole-v1 và MountainCar-v0 |
| Random baseline | Source implementation và output N03 đã lưu | Cả hai environment; một lượt 100 episode mỗi môi trường |
| Biểu diễn state hữu hạn cho CartPole | Source và output N05 đã lưu | Bốn chiều observation, mười bins mỗi chiều |
| MDP empirical sparse | Source và output N06–N07 đã lưu | Mẫu từ Random Agent, các hàng state-action quan sát được và diagnostics |
| Planning dựa trên model | Source Value Iteration/Policy Iteration, output N08–N10 đã lưu | CartPole empirical model đã rời rạc hóa |
| So sánh policy | Source rollout evaluation và output N11 đã lưu | Random/VI/PI dùng chung thứ tự reset seed trong một lượt được ghi nhận |
| Hình khoa học | Plotting modules và output notebook nhúng | Hình tĩnh bằng Matplotlib |

Danh mục source và ranh giới module chi tiết nằm trong [hướng dẫn source Lab 1](src/lab/lab_1/src/README.md). Không tìm thấy Q-Learning, SARSA, function approximation, Deep RL, Practice framework hoặc bộ chạy chung cho nhiều Lab.

<a id="technology-stack"></a>
## 06 · 🛠️ Công nghệ sử dụng

| Công nghệ | Cách dùng trong repository | Phiên bản khai báo / phạm vi |
|---|---|---|
| Python | Source và notebook Lab 1 | Repository không pin phiên bản Python; chọn phiên bản tương thích dependency của Lab 1. |
| Gymnasium | Environment Lab 1 và tương tác reset/step | `1.4.0` trong requirements của Lab 1 |
| NumPy | RNG, arrays, dữ liệu model và metrics Lab 1 | `2.5.5` trong requirements của Lab 1 |
| Matplotlib | Hình Lab 1 | `3.11.2` trong requirements của Lab 1 |
| Jupyter | Giao diện notebook Lab 1 | Notebook sử dụng nhưng requirements Lab 1 không pin |
| pytest | Test modules Lab 1 | Framework được các file test dùng nhưng không pin trong requirements Lab 1 |
| Markdown / Mermaid | Tài liệu và sơ đồ repository | Định dạng tài liệu, không phải dependency ứng dụng |
| Git | Quản lý phiên bản và review thay đổi | Repository hiện nằm trong Git checkout |

Dependency manifest duy nhất tìm thấy là [`src/lab/lab_1/requirements.txt`](src/lab/lab_1/requirements.txt). Các pin và runtime output đã lưu chỉ áp dụng cho Lab 1. Metadata notebook và output N01 báo Python 3.14.8, trong khi phần diễn giải kế bên ghi Python 3.12/3.12.15; sai khác này chưa được giải quyết và được trình bày trong [báo cáo bằng chứng Lab 1](src/lab/lab_1/README.md#06-technology-stack).

<a id="system-architecture"></a>
## 07 · 🏗️ Kiến trúc hệ thống

### D03 · Cấu trúc repository thực tế

Đây là sơ đồ theo cấu trúc filesystem, không phải tuyên bố về kiến trúc plugin dùng chung. Hiện chỉ Lab 1 có implementation modules.

```mermaid
flowchart TB
  ROOT["Repository root"] --> SRC["src/"]
  ROOT --> LIBS["libs/"]
  ROOT --> TESTS["tests/"]
  ROOT --> DOCS["docs/"]
  SRC --> LABS["lab/"]
  SRC --> COURSE["coursework/ · placeholders"]
  SRC --> PRESENT["presentation/ · placeholders"]
  SRC --> SRCTEST["tests/ · placeholder"]
  LABS --> L1["lab_1/ · implemented"]
  LABS --> L2["lab_2/ · placeholder"]
  LABS --> L3["lab_3/ · placeholder"]
  LABS --> L4["lab_4/ · placeholder"]
  L1 --> CFG["config/"]
  L1 --> CODE["src/"]
  L1 --> NB["notebook/"]
  L1 --> LT["__tests__/"]
  DOCS --> PLANS["plan/"]
  DOCS --> RULES["rule_for_human&AI/"]
  DOCS --> BUGS["bugs/"]
```

### D04 · Luồng triển khai Lab 1

```mermaid
flowchart LR
  ENV["Environment configuration and inspection"] --> BASE["Random policy and episode baseline"]
  ENV --> SPEC["CartPole MDP specification"]
  SPEC --> DISC["State discretization"]
  DISC --> SAMPLE["Transition sampling"]
  SAMPLE --> MODEL["Empirical sparse MDP"]
  MODEL --> VI["Value Iteration"]
  MODEL --> PI["Policy Iteration"]
  VI --> EVAL["Fixed-policy rollout comparison"]
  PI --> EVAL
  BASE --> EVAL
  EVAL --> METRICS["Metrics and figures"]
```

Trong source, các module được nhóm thành `environments`, `experiments`, `mdp`, `dynamic_programming`, `evaluation` và `visualization`, cùng data contracts dùng chung và các config dataclass riêng. Sơ đồ tóm tắt luồng Lab 1, không hàm ý các Lab khác có triển khai tương đương. Xem [hướng dẫn kiến trúc source](src/lab/lab_1/src/README.md).

### Ghi chú phụ thuộc và phạm vi

- Notebook Lab 1 điều phối source APIs và giải thích kết quả; thuật toán canonical nằm trong các Python module.
- CartPole có luồng discretize → sample → plan → evaluate. MountainCar được khám phá và đưa vào Random baseline, nhưng source hiện tại không chạy VI/PI policy evaluation cho môi trường này.
- Tại baseline đã kiểm tra, các thư mục cấp repository `coursework`, `presentation`, `libs/shared` và `tests` chưa có implementation.
- Tài liệu kiến trúc trong [`docs/architecture/`](docs/architecture/README.md) mô tả một dự án UAV Data Pipeline khác, không phải nguồn kiến trúc có thẩm quyền cho repository này.

<a id="repository-structure"></a>
## 08 · 📂 Cấu trúc repository

| Vị trí | Vai trò quan sát được trong checkout | Trạng thái / điểm vào |
|---|---|---|
| [`src/lab/`](src/lab/README.md) | Nhóm các Lab | Lab 1 đã triển khai; Lab 2–4 là placeholder |
| [`src/lab/lab_1/config/`](src/lab/lab_1/config/README.md) | Cấu hình environment, baseline, rời rạc hóa, DP và đánh giá | Config Lab 1 đã triển khai |
| [`src/lab/lab_1/src/`](src/lab/lab_1/src/README.md) | Contracts, environments, thí nghiệm, MDP, planning, đánh giá và biểu đồ | Source Lab 1 đã triển khai (kèm [`environment_step_plots.py`](src/visualization/environment_step_plots.py), [`html_report.py`](src/visualization/html_report.py)) |
| [`src/lab/lab_1/notebook/`](src/lab/lab_1/notebook/README.md) | Diễn giải thí nghiệm và outputs đã lưu | Một notebook Lab 1 chính thức |
| [`src/lab/lab_1/reports/lab1_report.html`](reports/lab1_report.html) | Báo cáo HTML tự chứa (nhúng sẵn 23 biểu đồ PNG & 3 GIF động) | Đã xuất bản đầy đủ |
| [`src/lab/lab_1/__tests__/`](src/lab/lab_1/__tests__/README.md) | Các module test tập trung của Lab 1 | Bốn file test Python (`13` test cases) |
| [`src/coursework/`](src/coursework/README.md) | Khu vực coursework dự phòng | README placeholder rỗng |
| [`src/presentation/`](src/presentation/README.md) | Khu vực presentation dự phòng | README placeholder rỗng |
| [`libs/shared/`](libs/shared/README.md) | Khu vực thư viện dùng chung dự phòng | Không tìm thấy phần triển khai thư viện |
| [`tests/`](tests/README.md) | Thư mục test cấp repository | Chỉ có README placeholder |
| [`docs/plan/`](docs/plan/) | Các plan hiện tại và placeholder lập kế hoạch | Có plan Lab 1 và plan README gốc |
| [`docs/bugs/`](docs/bugs/) | Hồ sơ lỗi | Ghi nhận tương thích Python/NumPy của Lab 1 |
| [`docs/rule_for_human&AI/`](docs/rule_for_human%26AI/rule_code/rule_code.md) | Quy trình làm việc và quy tắc mã cho người/agent | Có cổng duyệt pre-process; xem §20–23 |

Tên thư mục được giữ nguyên như filesystem, bao gồm cách viết `PARACTICE`. Bảng liên kết đến điểm vào thực tế và nêu rõ placeholder để tránh khiến cấu trúc thư mục bị hiểu nhầm là triển khai hoàn chỉnh.

<a id="lab-catalog"></a>
## 09 · 🧪 Danh mục Lab

| Lab | Trạng thái hiện tại | Nội dung đã xác minh | Điều hướng |
|---|---|---|---|
| Lab 1 — Foundations of Reinforcement Learning | **Đã triển khai; đã xem source và có output notebook đã lưu** | Khám phá CartPole/MountainCar và Random baseline; discretization CartPole, empirical model, Value/Policy Iteration và rollout evaluation | [Báo cáo đầy đủ](src/lab/lab_1/README.md) · [HTML Report](reports/lab1_report.html) · [Hướng dẫn notebook](src/lab/lab_1/notebook/README.md) · [Notebook](src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb) |
| Lab 2 | **Chỉ có scaffold; chưa tìm thấy implementation** | README placeholder rỗng; không tìm thấy source, config, notebook, tests hay dependency manifest | [Mục thư mục](src/lab/lab_2/README.md) |
| Lab 3 | **Chỉ có scaffold; chưa tìm thấy implementation** | README placeholder rỗng; không tìm thấy source, config, notebook, tests hay dependency manifest | [Mục thư mục](src/lab/lab_3/README.md) |
| Lab 4 | **Chỉ có scaffold; chưa tìm thấy implementation** | README placeholder rỗng; không tìm thấy source, config, notebook, tests hay dependency manifest | [Mục thư mục](src/lab/lab_4/README.md) |

Tên và mục tiêu học thuật của Lab 2–4 **không có trong implementation hoặc tài liệu đã kiểm tra**. Số thứ tự thư mục không chứng minh Lab đã hoàn thành hay có chủ đề cụ thể.

<a id="practice-catalog"></a>
## 10 · 💻 Danh mục Practice

Không tìm thấy Practice implementation riêng hoặc thư mục Practice trong repository đã kiểm tra. Khu vực `src/coursework/` chỉ có README placeholder rỗng nên không được trình bày như danh mục Practice hoàn chỉnh. Trạng thái Practice: **KHÔNG TÌM THẤY TRONG CHECKOUT HIỆN TẠI**.

<a id="algorithm-catalog"></a>
## 11 · 🤖 Danh mục thuật toán

| Phương pháp | Phân loại | Hành vi triển khai hiện tại | Bằng chứng |
|---|---|---|---|
| Chính sách Random đều | Đã triển khai | Chọn đều một action rời rạc và bỏ qua observation; dùng làm baseline và lấy mẫu transition. | [Random agent source](src/lab/lab_1/src/README.md#1-trách-nhiệm-và-cấu-trúc) |
| Rời rạc hóa state | Phương pháp biểu diễn đã triển khai | Ánh xạ bốn giá trị CartPole liên tục thành chỉ số hữu hạn theo thứ tự C và dành một sentinel cho trạng thái kết thúc. | [Lab report §7.4](src/lab/lab_1/README.md#07-theoretical-foundation) |
| Mô hình transition/reward thực nghiệm | Ước lượng mô hình đã triển khai | Tạo các hàng sparse từ transition mẫu, ghi nhận cặp state-action chưa được hỗ trợ và báo cáo chẩn đoán cấu trúc/dự đoán. | [Lab source guide](src/lab/lab_1/src/README.md) |
| Value Iteration | Hoạch định dựa trên mô hình đã triển khai | Thực hiện Bellman optimality backup có giới hạn trên các hàng action đã quan sát trong mô hình thực nghiệm. | [Lab report §17](src/lab/lab_1/README.md#17-experimental-results) |
| Policy Iteration | Hoạch định dựa trên mô hình đã triển khai | Luân phiên đánh giá policy lặp có giới hạn và cải thiện greedy trên các action được hỗ trợ. | [Lab report §17](src/lab/lab_1/README.md#17-experimental-results) |
| Đánh giá rollout với policy cố định | Phương pháp đánh giá đã triển khai | So sánh policy Random, VI và PI bằng reset seed chung theo thứ tự và seed action riêng cho policy. | [Notebook guide](src/lab/lab_1/notebook/README.md) |
| Q-Learning, SARSA, xấp xỉ hàm, Deep RL, Multi-Agent RL | Chưa triển khai; một số chỉ được nêu như hướng so sánh tương lai | Không tìm thấy phần triển khai. | [Lab 1 future work](src/lab/lab_1/README.md#23-future-improvements-proposed-only) |

“Đã triển khai” nghĩa là có source trong Lab 1. Điều đó không có nghĩa đã chạy test trong nhiệm vụ này, sẵn sàng production hoặc có mặt ở mọi Lab.

<a id="theoretical-foundations"></a>
## 12 · 📖 Nền tảng lý thuyết

### Tương tác Agent–Environment · D01

```mermaid
sequenceDiagram
  participant A as Agent / policy
  participant E as Environment
  E-->>A: observation S_t
  A->>E: action A_t
  E-->>A: reward R_(t+1), next observation S_(t+1), ending flags
```

Ở bước `t`, agent dùng observation hiện tại để chọn action. Environment trả về reward, observation kế tiếp và cờ kết thúc. Tương tác lặp lại cho đến khi episode terminated hoặc truncated.

### Markov Decision Process và return

MDP thường được viết `(S, A, P, R, γ)`: state, action, transition law, reward và discount factor. Return tại thời điểm `t` là tổng reward tương lai có chiết khấu:

```text
G_t = R_(t+1) + γ R_(t+2) + γ² R_(t+3) + ...
```

Policy chọn action dựa trên state/observation. Value function ước lượng return kỳ vọng dưới một policy; action-value function ước lượng giá trị khi chọn một action cụ thể trước tiên.

### Phương trình Bellman và planning

```text
V^π(s) = Σ_a π(a|s) [ R(s,a) + γ Σ_s' P(s'|s,a) V^π(s') ]
V*(s)  = max_a       [ R(s,a) + γ Σ_s' P(s'|s,a) V*(s') ]
```

Value Iteration lặp optimality backup. Policy Iteration luân phiên đánh giá policy cố định và cải thiện policy. Trong Lab 1, cả hai đều cần model; model được ước lượng từ samples sau bước discretization. Phần lý thuyết không đồng nghĩa Monte Carlo, Temporal Difference hoặc model-free learning đã được triển khai.

<a id="installation"></a>
## 13 · 📦 Cài đặt

Repository không có installer chung hoặc dependency file ở root. Các lệnh dưới đây chỉ chuẩn bị **Lab 1**, dùng [requirements đã pin](src/lab/lab_1/requirements.txt). Bug record lịch sử khuyến nghị Python 3.12 trở lên để tương thích pin NumPy 2.5.5; file requirements không pin Python. Kernel metadata và runtime output của notebook báo Python 3.14.8, trong khi phần diễn giải gần đó ghi khác.

Chạy từ repository root:

```bash
python3 --version
python3 -m venv .venv
```

Kích hoạt môi trường theo shell đang dùng:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Cài runtime dependencies của Lab 1:

```bash
python -m pip install --upgrade pip
python -m pip install -r src/lab/lab_1/requirements.txt
```

Jupyter và pytest không có trong requirements file đó. Nếu chưa có trong environment đã chọn, có thể cài riêng để dùng notebook/tests:

```bash
python -m pip install jupyter ipykernel pytest
```

Lệnh tooling tùy chọn này là hướng dẫn sử dụng, không phải dependency set được repository pin. Không suy diễn rằng các Lab placeholder cần cùng dependencies.

<a id="how-to-run"></a>
## 14 · ▶️ Cách chạy

### Chạy notebook Lab 1

1. Mở checkout trong Jupyter và chọn interpreter đã cài dependencies của Lab 1.
2. Đặt working directory tại repository root để các import thuộc `src.lab.lab_1` được phân giải.
3. Mở [`lab1_reinforcement_learning_baseline.ipynb`](src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb), restart kernel rồi chạy cells theo thứ tự.
4. Kiểm tra runtime report ở N01 trước khi tiếp tục. Đọc outputs kèm ghi chú provenance trong [hướng dẫn notebook](src/lab/lab_1/notebook/README.md).

Chạy notebook sẽ tương tác với environment, lấy mẫu, planning và rollout policy. Đây là các thí nghiệm do người dùng chạy; chúng không được thực thi để chuẩn bị README này.

### Dùng source modules

Lab 1 có các Python API dùng lại được, mô tả trong [hướng dẫn source](src/lab/lab_1/src/README.md). Không tìm thấy CLI chung hoặc console entry point đã cài. Dùng notebook cho workflow end-to-end đã tài liệu hóa, hoặc import module Lab 1 từ Python session khởi chạy tại repository root.

### Chạy tests của Lab 1

Khi đã có pytest và runtime dependencies của Lab 1, chạy lệnh sau từ repository root:

```bash
python -m pytest src/lab/lab_1/__tests__/ -v
```

Test suite được mô tả trong [hướng dẫn tests Lab 1](src/lab/lab_1/__tests__/README.md). Đây chỉ là lệnh hướng dẫn; tests **KHÔNG ĐƯỢC CHẠY** trong nhiệm vụ tài liệu này.

<a id="configuration-management"></a>
## 15 · ⚙️ Quản lý cấu hình

Lab 1 dùng immutable configuration dataclass trong [`src/lab/lab_1/config/`](src/lab/lab_1/config/README.md) cho environment, baseline, discretization, Dynamic Programming và evaluation. Giá trị mặc định gồm CartPole-v1, MountainCar-v0, master seed 42, mười bins mỗi chiều CartPole, `γ=0.99`, sampling hard cap 200.000 transitions và 100 evaluation episodes mỗi policy.

Giá trị cấu hình ảnh hưởng fingerprints và khả năng so sánh bằng chứng. Đổi horizon/options làm đổi semantics environment; đổi bins làm mất tương thích state specification và model đã fit; đổi sampling seeds/budgets làm đổi empirical model; đổi solver settings làm đổi kết quả planning; đổi evaluation seeds/count làm đổi comparison protocol. Xem [hướng dẫn cấu hình](src/lab/lab_1/config/README.md) để biết field và invalidation cụ thể.

<a id="example-input-and-output"></a>
## 16 · 🔄 Ví dụ đầu vào và đầu ra

Ví dụ dùng metadata inspection API thực tế của Lab 1, chạy từ repository root:

```python
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.environments.inspection import collect_environment_infos

infos = collect_environment_infos(EnvironmentConfig())
for info in infos:
    print(info.env_id, info.observation_shape, info.action_count)
```

Interface được mô tả trong source; nhiệm vụ README này không chạy đoạn ví dụ. Space trong notebook output đã lưu gồm CartPole observation `(4,)` với hai discrete actions và MountainCar observation `(2,)` với ba discrete actions.

| Ví dụ | Giá trị | Bằng chứng |
|---|---|---|
| Discretized tuple | `(4, 2, 7, 1) → 4271` | Saved N05 notebook output |
| Ordinary state count | `10,000`; terminal sentinel `10,000` | Saved N05 notebook output |
| Comparison means | Random `20.79`, VI `210.57`, PI `181.13` | Saved N11 notebook output; details and limits in §18 |

<a id="scientific-experimentation"></a>
## 17 · 🔬 Quy trình thực nghiệm khoa học

Workflow Lab 1 được ghi nhận như sau:

1. Kiểm tra package versions đã pin và hai Gymnasium environments được cấu hình.
2. Chạy Random policy baseline đồng đều trên CartPole và MountainCar.
3. Đặc tả MDP CartPole và rời rạc hóa bốn chiều observation liên tục thành mười bins mỗi chiều.
4. Lấy transition samples bằng Random policy, ước lượng empirical transition/reward model sparse, kiểm tra coverage và validation diagnostics.
5. Planning trên cùng empirical model bằng Value Iteration và Policy Iteration.
6. So sánh policy Random/VI/PI cố định qua CartPole rollouts với reset seeds chung theo thứ tự và action-randomness stream tách riêng.
7. Tổng hợp returns, episode lengths, termination/truncation và model-fallback counts, sau đó diễn giải giới hạn.

Seed streams được đặt tên riêng cho baseline, sampling, validation và evaluation. Reset seeds chung tạo điều kiện episode ghép cặp; chúng không biến một evaluation run thành nhiều lượt thí nghiệm độc lập. [Hướng dẫn notebook](src/lab/lab_1/notebook/README.md) ánh xạ các phần N00–N13 sang source APIs và outputs đã lưu.

<a id="experimental-results"></a>
## 18 · 📊 Kết quả thực nghiệm

Đây là **notebook outputs lịch sử đã lưu**, không phải kết quả chạy mới cho README này. Các bảng đầy đủ và sai khác được ghi trong [báo cáo Lab 1](src/lab/lab_1/README.md#17-experimental-results).

| Thí nghiệm/output | Một số số đo đã lưu | Giới hạn diễn giải |
|---|---|---|
| Baseline Random, N03 | 100 episode mỗi environment. CartPole: return trung bình `21.2`, SD mẫu `9.3041`, median `19`, khoảng `8–70`. MountainCar: trung bình `−200`, SD `0`, cả 100 episode dài `200` bước. | Một output baseline đã lưu; policy Random không học qua các episode. |
| Mô hình thực nghiệm, N06–N07 | 200.000 transition; quan sát 648 state thường; 1.103 cặp state-action được hỗ trợ; 4.214 cạnh successor; 93,52% state thường không có hàng action được quan sát. | Xấp xỉ sparse từ mẫu hữu hạn, không khôi phục đầy đủ luật transition của simulator. |
| Value Iteration, N08 | Hội tụ sau 1.376 sweep; residual `9.8634e-7`; thời gian đã lưu `0.3253 s`. | Hội tụ chỉ áp dụng cho backup trên mô hình thực nghiệm đã cấu hình. |
| Policy Iteration, N09 | Hội tụ sau 8 vòng ngoài / 14.672 sweep trong; residual `9.8843e-9`; thời gian đã lưu `1.5595 s`. | Không thể so trực tiếp số vòng ngoài với số sweep của VI. |
| So sánh rollout, N11 | 100 episode mỗi policy; return trung bình Random `20.79`, VI `210.57`, PI `181.13`; SD mẫu tương ứng `9.3887`, `72.4412`, `67.6337`. | Một lượt đánh giá; không có kiểm định ý nghĩa thống kê hay kết luận ổn định đa seed. |

### Sai khác bằng chứng và cách diễn giải

- **Runtime:** notebook metadata và N01/N03 metadata đã lưu báo Python 3.14.8; phần văn bản gần đó ghi Python 3.12/3.12.15. Requirements của Lab không pin Python. Provenance giữa các ghi nhận chưa được giải quyết nên không gộp chúng thành cùng một lần chạy.
- **Solver timings:** code output N08/N09 đã lưu báo `0.3253 s` và `1.5595 s`; phần diễn giải Q04D gần đó ghi `0.357 s` và `1.668 s`. README dùng cặp code output đã lưu và giữ nguyên sai khác trong báo cáo Lab.
- **VI/PI agreement:** output N10 đã lưu báo maximum value difference `9.7646e-5`, 15 policy differences và `agreed_within_tolerance=False` tại `1e-6`. Notebook có nhắc một lượt chạy tolerance chặt hơn nhưng không có code output tương ứng; nhận định đó vẫn chưa xác minh.
- **Evaluation:** sample standard deviations mô tả biến thiên giữa các episode trong một lượt chạy; chúng không ước lượng biến thiên giữa các lượt độc lập. Không suy ra thuật toán nào luôn vượt trội.

<a id="testing-and-quality-assurance"></a>
## 19 · 🧩 Kiểm thử và đảm bảo chất lượng

Test source duy nhất tìm thấy là hai module tập trung của Lab 1: ba test cho discretization/config/plot và năm test cho Dynamic Programming/model. Các thư mục test lồng trong config/source ở nơi khác chỉ là placeholder. Hướng dẫn test ghi rõ sampling/model test tương tác với CartPole và predictive assessment dùng chính sample set đã fit model; output N07 của notebook dùng validation seed stream riêng.

Không tìm thấy test suite chung toàn repository, CI test result hay coverage report. Lệnh chạy test được ghi ở §14. Tests **KHÔNG ĐƯỢC CHẠY** trong nhiệm vụ tài liệu này; README không tuyên bố “all tests passed”.

<a id="documentation-system"></a>
## 20 · 📚 Hệ thống tài liệu

### D05 · Sơ đồ tài liệu

```mermaid
flowchart TB
  ROOT["Root README · repository entry point"] --> LAB["Lab catalog"]
  LAB --> L1["Lab 1 report"]
  L1 --> SRC["Source guide"]
  L1 --> CFG["Configuration guide"]
  L1 --> NB["Notebook guide and saved outputs"]
  L1 --> TEST["Test inventory and commands"]
  DOCS["docs/"] --> PLAN["Plans and approvals"]
  DOCS --> BUG["Bug records"]
  GOV["Governance rules"] --> PLAN
  GOV --> ROOT
```

Sơ đồ phân cấp mang tính mô tả, không khẳng định mọi thư mục đều có nội dung. Tài liệu Lab 1 chi tiết được liên kết tại [điều hướng tài liệu](#documentation-navigation). README placeholder rỗng của Lab/Practice không được xem như hướng dẫn có nội dung. Tài liệu kiến trúc thuộc UAV hiện tại không được dùng làm nguồn kiến trúc RL.

### Vòng đời tài liệu

[Rule Code](docs/rule_for_human%26AI/rule_code/rule_code.md) yêu cầu pre-process plan và owner approval riêng cho các phần implementation thuộc phạm vi. Rule 011 trỏ tới `COURSE_WORK/docs/plan-doc/plan_before_process/`, đường dẫn không có trong checkout này. Riêng nhiệm vụ root README, owner đã duyệt dùng vị trí hiện hữu [`docs/plan/plan_before_process/`](docs/plan/plan_before_process/); xử lý riêng này không sửa governance rule và không tự động áp dụng cho nhiệm vụ khác.

<a id="development-workflow"></a>
## 21 · 🔁 Quy trình phát triển

### D06 · Vòng đời phê duyệt và bàn giao

```mermaid
flowchart LR
  REQ["Requirement"] --> AUDIT["Context and evidence audit"]
  AUDIT --> PLAN["Pre-process plan"]
  PLAN --> REVIEW["Owner review and approval"]
  REVIEW -->|"approved scope only"| EXEC["Sequential implementation"]
  EXEC --> VERIFY["Static / authorized verification"]
  VERIFY --> HANDOFF["Evidence-based handoff"]
  REVIEW -->|"changes requested"| PLAN
```

Quy trình này phản ánh approval gate của repository và plan được owner duyệt cho README này. Nó không có nghĩa mọi nhiệm vụ đều được tự động phép chạy tests, experiments, commit hoặc merge.

<a id="coding-standards-and-architecture-governance"></a>
## 22 · 🛡️ Tiêu chuẩn mã nguồn và quản trị kiến trúc

- Tuân thủ [Rule Code](docs/rule_for_human%26AI/rule_code/rule_code.md) áp dụng cho phạm vi, plan, approval và verification gate.
- [Working Rule](docs/rule_for_human%26AI/working_rule_between_human%26Agent/working_rule.md) cung cấp hướng dẫn cộng tác và kiểm soát thay đổi.
- [Markdown Convention](.agents/rules/MD_CONVENTION.md) quy định metadata, timestamp và cross-reference link cho Markdown.
- Không tìm thấy tài liệu kiến trúc đặc thù RL. Tài liệu dưới `docs/architecture/` ghi rõ thuộc UAV Data Pipeline, không được sao chép thành quy tắc kiến trúc RL.
- README chỉ ghi nhận ranh giới module quan sát được ở Lab 1. Nó không tuyên bố repository có Clean Architecture, dependency-injection system hoặc framework dùng chung.

<a id="human-and-ai-collaboration"></a>
## 23 · 🤝 Cộng tác giữa con người và AI

Với công việc chịu governance, trước tiên khôi phục trạng thái repository và bằng chứng; xác định write-set chính xác trong plan; chờ owner approval khi được yêu cầu; thực hiện tuần tự; giữ nguyên thay đổi không liên quan và báo cáo đúng phần đã kiểm tra. Approval chỉ áp dụng cho task và file được nêu. Không xem approval của một Lab trước đó hay yêu cầu dự án rộng là quyền sửa source, notebook, dependencies hoặc tests đang được bảo vệ.

Nhiệm vụ root README này đã theo quy trình trên: plan được tạo dưới thư mục plan hiện hữu cấp repository; owner duyệt nội dung cùng một SVG ở root; phần triển khai giữ trong write-set đã duyệt.

<a id="reproducibility"></a>
## 24 · 🔬 Tái lập kết quả

- Dùng đúng các pin trong [requirements của Lab 1](src/lab/lab_1/requirements.txt) và Python tương thích; repository không pin phiên bản Python.
- Chạy notebook từ repository root bằng kernel dự kiến và thực thi cells theo thứ tự. Hướng dẫn notebook ghi lại kernel metadata và phần runtime prose đang mâu thuẫn.
- Giữ master seed 42 và các seed stream riêng cho baseline/sampling/validation/evaluation khi tái lập protocol đã mô tả.
- Giữ nguyên environment settings, discretization, solver tolerances và evaluation seeds/count khi đối chiếu với output đã lưu.
- Xem fingerprints là kiểm tra identity cấu hình/model. Run metadata đã lưu không ghi source revision; một lần chạy không chứng minh bitwise reproducibility giữa các nền tảng.
- Kết quả ở §18 là output lịch sử; nhiệm vụ README này không chạy notebook hay experiment.

<a id="troubleshooting"></a>
## 25 · 🧰 Xử lý sự cố

| Hiện tượng | Nguyên nhân có thể | Cách xử lý |
|---|---|---|
| Không cài được pin NumPy | Python quá cũ với distribution NumPy 2.5.5 của Lab 1 | Dùng Python 3.12+ tương thích; xem [bug record Python/NumPy](docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md). |
| `ModuleNotFoundError: src...` | Working directory của notebook kernel không phải repository root | Đổi working directory về root checkout, restart kernel và chạy toàn bộ cells. |
| N01 báo thiếu/sai package | Jupyter chọn interpreter khác với môi trường đã cài dependencies Lab | Chọn kernel tương ứng và kiểm tra N01 trước khi chạy tiếp. |
| Notebook output không nhất quán | Cells chạy sai thứ tự hoặc còn output cũ | Restart kernel rồi chạy tuần tự; phân biệt evidence đã lưu với provenance của lần chạy mới. |
| Không thấy code Lab 2–4 hoặc root CLI | Các khu vực đó là placeholder trong checkout đã kiểm tra | Không tìm thấy implementation hay CLI chung; không suy diễn từ tên thư mục. |

<a id="implementation-progress"></a>
## 26 · 🧭 Tiến độ triển khai

| Khu vực | Trạng thái quan sát được | Giới hạn bằng chứng |
|---|---|---|
| Lab 1 | Có source/config/tests; một notebook với outputs đã lưu | Đã xem source; có output notebook lịch sử; nhiệm vụ này không chạy tests |
| Labs 2–4 | Thư mục scaffold và README placeholder rỗng | Không tìm thấy implementation trong checkout hiện tại |
| Practices | Không tìm thấy Practice implementation | Không tạo mục danh mục giả |
| Shared libraries / coursework / presentation | Chỉ có tài liệu placeholder và markers | Không tìm thấy implementation |
| Setup, CLI, license toàn repository | Không tìm thấy manifest chung, CLI hay license | Không tuyên bố có thể cài toàn repo, command interface hoặc license |

Không báo phần trăm hoàn thành tổng thể: chưa có căn cứ cho thấy yêu cầu và khối lượng của từng Lab là các đơn vị có thể so sánh.

<a id="limitations"></a>
## 27 · ⚠️ Giới hạn

- Phạm vi implementation hiện tập trung tại Lab 1; các Lab còn lại là placeholder trong cây thư mục đã kiểm tra.
- Empirical model dựa trên số lượng hữu hạn Random-agent samples. Trong lượt chạy đã lưu, phần lớn ordinary discretized states không có action row được hỗ trợ.
- Discretization và clipping xấp xỉ observation space liên tục; planning cho state không được hỗ trợ dùng zero boundary cố định.
- Planning tối ưu discounted return trên model xấp xỉ; rollout evaluation báo undiscounted environment return.
- VI/PI comparison đã lưu không đạt value-agreement tolerance cấu hình; phần diễn giải có sai khác runtime/timing chưa giải quyết.
- Policy evaluation có một lượt comparison được ghi nhận, không có significance test hay ước lượng bất định giữa các lượt chạy độc lập.
- Không tìm thấy dependency strategy chung, installation entry point, CLI, license, Practice implementation hay quy tắc kiến trúc RL cho toàn repository.
- Kiểm tra tài liệu tĩnh không chứng minh các lần chạy tương lai đúng, hiển thị giống nhau trên mọi nền tảng hay được GitHub render thực tế.

Các ranh giới này mô tả phạm vi bằng chứng; không có nghĩa source đã được xác minh lại bằng cách chạy trong nhiệm vụ này.

<a id="future-improvements"></a>
## 28 · 🚀 Cải tiến và định hướng nghiên cứu

Các hướng có thể xem xét, tùy yêu cầu môn học và approval riêng:

- Xác định mục tiêu dự kiến và bằng chứng nghiệm thu cho Lab 2–4 trước khi triển khai.
- Bổ sung policy evaluation nhiều seed, uncertainty interval và paired analysis để củng cố kết luận thực nghiệm.
- Nghiên cứu coverage, model calibration và uncertainty ở các vùng state-action ít mẫu.
- So sánh discretization và solver tolerances theo protocol xác định trước.
- Chỉ xem Q-Learning hoặc SARSA như implementation tương lai; hiện chưa có các phương pháp này.
- Thông qua governance có owner duyệt để quyết định repository có cần dependency manifest, package entry point hoặc license ở root không.

<a id="research-roadmap"></a>
### Hướng nghiên cứu đề xuất

### D07 · Trạng thái theo bằng chứng và hướng khả thi

```mermaid
flowchart LR
  L1["Current: Lab 1 source and saved evidence"] --> NEXT["Possible: define Lab 2–4 objectives"]
  NEXT -. "proposed, not scheduled" .-> RESEARCH["Multi-seed and uncertainty analysis"]
  NEXT -. "proposed, not implemented" .-> MODEL["Model coverage and calibration study"]
  NEXT -. "proposed learning topics" .-> MFRL["Q-Learning / SARSA study"]
  PLACE["Labs 2–4 placeholders"] --> NEXT
  NO["No Practice implementation found"]
```

Các mũi tên từ trạng thái hiện tại tới hướng đề xuất không phải lịch đã duyệt, cam kết của owner hay milestone hoàn thành. Không có ngày phát hành hoặc phần trăm tiến độ được xác minh.

<a id="contribution-and-extension-guide"></a>
## 29 · 🧩 Hướng dẫn đóng góp và mở rộng

Với công việc tương lai đã được owner duyệt:

1. Xác định mục tiêu Lab/Practice thực tế và kiểm tra evidence hiện có trước khi thêm module.
2. Đề xuất ownership file, interfaces, cấu hình và chiến lược test trong plan phù hợp.
3. Giữ algorithm code dùng lại bên ngoài notebook orchestration; chỉ áp dụng ranh giới module Lab 1 khi phù hợp với task tiếp theo.
4. Ghi seeds, cấu hình, thiết lập environment và định nghĩa metrics cho thí nghiệm.
5. Chỉ cập nhật entry point tài liệu liên quan và danh mục root khi trạng thái source/evidence thay đổi.
6. Trong handoff, phân biệt công việc dự kiến, source hiện hữu, tests đã chạy và runtime evidence.

Đây là khuyến nghị đóng góp, không phải quyền thêm implementation hoặc tests trong nhiệm vụ này.

<a id="contributors-and-acknowledgements"></a>
## 30 · 👥 Người đóng góp và ghi nhận

Plan/notebook Lab 1 phân công các workstream dưới đây. Tên được ghi nhận chỉ cho Lab 1; không khẳng định họ đóng góp cho mọi khu vực repository.

| Tên được ghi nhận | Workstream Lab 1 |
|---|---|
| Thường | Environment setup and exploration |
| Viên | Random Agent and baseline experiments |
| Lạc | CartPole MDP formulation and discretization |
| Minh | Empirical MDP, Value Iteration and Policy Iteration |
| Nhật | Policy evaluation, comparison and notebook integration |

Không suy diễn họ tên đầy đủ, mã số, đơn vị, thông tin liên hệ hoặc tài khoản GitHub.

<a id="documentation-navigation"></a>
## 31 · 📚 Điều hướng tài liệu

| Tài liệu | Mục đích | Phạm vi / trạng thái | Liên kết |
|---|---|---|---|
| Root README | Central entry point | This document | [README](README.md) |
| Lab 1 report | Technical/scientific explanation and results | Implemented Lab | [Lab 1](src/lab/lab_1/README.md) |
| Lab 1 source guide | Module and API responsibilities | Source documentation | [Source guide](src/lab/lab_1/src/README.md) |
| Lab 1 configuration guide | Defaults, validation and invalidation | Configuration documentation | [Config guide](src/lab/lab_1/config/README.md) |
| Lab 1 notebook guide | Cell map, evidence and run procedure | Notebook documentation | [Notebook guide](src/lab/lab_1/notebook/README.md) |
| Lab 1 official notebook | Experiment narrative and saved outputs | Single notebook found | [Notebook](src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb) |
| Lab 1 test guide | Test inventory and commands | No execution claim | [Test guide](src/lab/lab_1/__tests__/README.md) |
| Lab 2–4 README placeholders | Current folder state | No implementation found | [Lab 2](src/lab/lab_2/README.md) · [Lab 3](src/lab/lab_3/README.md) · [Lab 4](src/lab/lab_4/README.md) |
| Lab 1 plan overview | Historical objectives/workstream plan | Planning evidence, not implementation evidence by itself | [Plan overview](docs/plan/plan_overview/lab/lab1/plan_overview.md) |
| Current root README plan | Approved task scope and evidence record | Governance path exception is task-specific | [Pre-process plan](docs/plan/plan_before_process/pre_process_rl_root_master_readme_documentation.md) |
| Python/NumPy compatibility record | Historical package compatibility issue | Lab 1 bug record | [Bug record](docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md) |
| Repository Rule Code | Approval and change workflow | Current governance source | [Rule Code](docs/rule_for_human%26AI/rule_code/rule_code.md) |
| Human–Agent Working Rule | Collaboration principles | Current governance source | [Working Rule](docs/rule_for_human%26AI/working_rule_between_human%26Agent/working_rule.md) |
| Markdown convention | Metadata and links | Agent documentation convention | [Markdown Convention](.agents/rules/MD_CONVENTION.md) |

Các trang `docs/architecture/` nói về UAV Data Pipeline nên được loại khỏi tài liệu kiến trúc RL. ADR index trỏ tới những file không có trong checkout này; README không lặp lại các liên kết hỏng đó.

<a id="references-and-academic-resources"></a>
## 32 · 📖 Tài liệu tham khảo

### Tài liệu học thuật

- Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, 2nd edition, MIT Press, 2018. [Publisher page](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2).
- Không tìm thấy trong checkout các PDF môn học được nhắc trong plan/notebook Lab 1 (`NOT_AVAILABLE` tại máy này); README không phân phối lại tài liệu môn học.

### Tài liệu phần mềm chính thức

- [Gymnasium basic usage](https://gymnasium.farama.org/v1.2.3/introduction/basic_usage/) và [CartPole](https://gymnasium.farama.org/v1.2.3/environments/classic_control/cart_pole/) về tương tác environment và ngữ cảnh bài toán.
- [NumPy random Generator](https://numpy.org/doc/stable/reference/random/generator.html) về random-number stream có seed.
- [Matplotlib Figure API](https://matplotlib.org/stable/api/figure_api.html) về đối tượng hình do Lab 1 helper trả về.
- [Jupyter Notebook documentation](https://jupyter-notebook.readthedocs.io/en/stable/notebook.html) về cách dùng notebook.
- [Hướng dẫn logo Python](https://www.python.org/community/logos/) về sử dụng nhận diện Python.
- [Shields.io static badge documentation](https://shields.io/docs/static-badges) về badge tĩnh đang dùng ở đầu README.

Các trích dẫn là tài liệu tham khảo lý thuyết/phần mềm; không hàm ý repository đã tạo công bố học thuật hay benchmark bên ngoài.

<a id="license-and-usage-notes"></a>
## 33 · 📄 Giấy phép và lưu ý sử dụng

Không tìm thấy file `LICENSE` ở root hoặc khai báo license rõ ràng trong cây thư mục đã kiểm tra. README không hiển thị license badge, cũng không suy diễn quyền phân phối tài liệu môn học hay asset bên thứ ba. Khi cần điều khoản sử dụng để phân phối lại nội dung repository, hãy xác nhận với owner.

<a id="conclusion-and-project-vision"></a>
## 34 · 🧭 Kết luận và định hướng dự án

Repository hiện cung cấp lộ trình Lab 1 đã được tài liệu hóa, từ nền tảng RL tới empirical model và tabular planning, cùng source modules và bằng chứng đã lưu trong một notebook. Cấu trúc vẫn dành chỗ cho coursework sau này, nhưng Lab 2–4 và Practices không được xem là hoàn thành cho tới khi có implementation và evidence.

Định hướng thực tế là giữ mối liên hệ rõ ràng giữa lý thuyết, code, cấu hình, thí nghiệm, báo cáo và bằng chứng. Có thể mở rộng thuật toán/thí nghiệm sau khi xác định yêu cầu và approval. Kết quả hiện tại vẫn bị giới hạn bởi model coverage hữu hạn, một lượt policy comparison đã lưu và sai khác provenance trong notebook chưa giải quyết.

<a id="repository-footer"></a>
## 35 · ✦ Reinforcement Learning · Labs & Practices

<div align="center">
  <strong>HỌC MÔ HÌNH · TRIỂN KHAI PHƯƠNG PHÁP · ĐO LƯỜNG KẾT QUẢ</strong>
  <br />
  <a href="#top">Về đầu trang</a> ·
  <a href="#lab-catalog">Labs</a> ·
  <a href="#documentation-navigation">Tài liệu</a> ·
  <a href="#research-roadmap">Định hướng sau này</a>
</div>
