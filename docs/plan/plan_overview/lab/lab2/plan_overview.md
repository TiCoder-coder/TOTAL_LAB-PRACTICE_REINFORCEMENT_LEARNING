# Lab 2 · Team Implementation Master Plan

- **Motivation/Background**: Năm thành viên cùng triển khai hai thuật toán TD Control trên FrozenLake. Nhóm cần thống nhất cách đo kết quả và cách ghép các phần của notebook.
- **Purpose**: Xác định người phụ trách, đầu vào, đầu ra và bằng chứng nghiệm thu cho từng yêu cầu.
- **Overview Pipeline**: Nhật → Minh → Viên → Lạc → Thường → nghiệm thu.
- **Detailed Plan**: 00–05 quản trị và hợp đồng chung, 06–10 nhiệm vụ cá nhân, 11–13 notebook và Git, 14–19 thực nghiệm và nghiệm thu.
- **References**: Lab2.pdf trang 1–4, [quy trình](../../../../../.agents/rules/AGENT_AI.md), [quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-22T00:59:55+07:00
- **Last Updated**: 2026-12-28T20:40:36+07:00

**Trạng thái** — DRAFT · PENDING_OWNER_REVIEW · NOT_RUN.

<a id="muc-luc"></a>

**Mục lục**

- [00 Document Governance](#sec-00)
- [01 Objectives & Requirements](#sec-01)
- [02 Repository Audit](#sec-02)
- [03 Source Architecture](#sec-03)
- [04 Data & API Contracts](#sec-04)
- [05 Team Coordination & Handoffs](#sec-05)
- [06 M01 · Nhật · Environment Foundation & Configuration](#sec-06)
- [07 M02 · Minh · Tabular Representation & Exploration](#sec-07)
- [08 M03 · Viên · Q-learning](#sec-08)
- [09 M04 · Lạc · SARSA](#sec-09)
- [10 M05 · Thường · Evaluation, Comparison & Integration](#sec-10)
- [11 Notebook Design & Cell Ownership](#sec-11)
- [12 Documentation Governance](#sec-12)
- [13 Git & Integration](#sec-13)
- [14 Experimental Protocol & Reproducibility](#sec-14)
- [15 Verification Plan](#sec-15)
- [16 Risk, Decision & Recovery Registers](#sec-16)
- [17 Requirement Traceability Matrix](#sec-17)
- [18 Implementation Roadmap](#sec-18)
- [19 Final Acceptance & Handover](#sec-19)

<a id="sec-00"></a>

## 00. Document Governance

| Trường | Giá trị |
|---|---|
| Mã tài liệu | RL-LAB2-PLAN-OVERVIEW · v0.7 |
| Tác giả và người chốt | Phạm Xuân Thường · ThuongFEAI |
| Đã xác nhận | Một lượt triển khai mỗi người, bốn lần bàn giao, mỗi người tự viết source, test và notebook thuộc phạm vi mình |
| Chờ review | Master Plan, tên file và API dự kiến, tham số, quy trình tích hợp |
| Thực hiện | PLANNING_ONLY · Chưa triển khai · NOT_RUN |

Thường điều phối và duyệt thay đổi ảnh hưởng nhiều người. Thành viên báo rõ tác động lên file, dữ liệu và người nhận trước khi thay đổi giao diện đã thống nhất.

### Kiểm soát tài liệu

| Thuộc tính | Giá trị áp dụng |
|---|---|
| Loại tài liệu | Technical Specification · Team Implementation Master Plan |
| Nhóm | 5 thành viên · [Phân công và bàn giao](#sec-05) |
| Source root | `src/lab/lab_2/` |
| Notebook chính | `src/lab/lab_2/notebook/lab2_frozenlake.ipynb` · dự kiến |
| Kiến trúc | PROPOSED · [Ma trận file](#sec-03) |
| Giao diện | NOT_FROZEN · [D01–D13 và API](#sec-04) |
| Trạng thái duyệt | PENDING_OWNER_REVIEW · [Điều kiện nghiệm thu](#sec-19) |
| Bằng chứng học thuật | [Ma trận truy vết](#sec-17) · [Danh mục nguồn](#refs) |

| Nguồn quyết định | Phạm vi | Cách xử lý khi có sai lệch |
|---|---|---|
| S01 | Yêu cầu bắt buộc, thuật toán và câu hỏi | Giữ nguyên yêu cầu, sửa diễn giải và liên kết task |
| Quyết định nhóm | Tác giả, phân công, workload và quyền ghép notebook | Thường xác nhận lại nếu chuyển trách nhiệm |
| Quy tắc repo | Workflow, vị trí tài liệu, notebook, Git | Ghi bất đồng và người chốt tại mục 16 |
| S02 và E01–E04 | Lý thuyết và API tham khảo | Đối chiếu phiên bản đang dùng trước khi khóa API |
| RunManifest và output | Kết quả thực nghiệm | Nếu lệch bảng hoặc hình, dừng nghiệm thu và truy về RunKey |

### 00.1. Phạm vi bàn giao

Đọc cùng [bảng điều phối và năm hồ sơ cá nhân](../../../plan_detail/lab/lab2/plan_detail.md). Đối chiếu các quyết định còn mở trước khi khóa thiết kế.
Mỗi người đọc mục 04 và 05 trước, sau đó đọc mục cá nhân, các cell tại mục 11 và bài kiểm tra ở mục 15.
Khi có hai cách hiểu về một trường dữ liệu, ghi quyết định ở mục 16 trước khi đổi cả bên ghi lẫn bên đọc.

### 00.2. Giới hạn

- Đầu ra học thuật gồm hai thuật toán dạng bảng, thí nghiệm và câu trả lời trong một notebook chung.
- Chưa có yêu cầu đổi reward, thay bản đồ hoặc viết thêm thuật toán Deep Q-Learning.
- Chưa cấp quyền ghi đè notebook, cài thư viện, tạo nhánh hoặc phát hành kết quả.
- Mọi tên file chưa xuất hiện trong cây hiện trạng đều là đề xuất.

### 00.3. Cách đọc bằng chứng

| Nhãn | Căn cứ | Ví dụ |
|---|---|---|
| Đề bài | Lab2.pdf, phần A–C | Q ban đầu toàn 0 |
| Nhóm đã chốt | Quyết định phân công | Nhật triển khai contracts, Thường triển khai runner và so sánh |
| Đề xuất | Cần review kỹ thuật | Tie-break ngẫu nhiên, α cố định |
| Minh họa | Tính tay để kiểm tra code | Q mới 0.46 |
| NOT_RUN | Chưa có kết quả chạy | Tỉ lệ thắng cuối của SARSA |

Nếu môi trường thực tế khác giả định, ghi phiên bản và thông số quan sát được. Không âm thầm thay thí nghiệm để khớp ví dụ.

[Trở về mục lục](#muc-luc)

<a id="sec-01"></a>

## 01. Objectives & Requirements

Theo Lab2.pdf, Agent cần học cách đi từ START đến GOAL và tránh hố. Mỗi người phải giải thích được cách trải nghiệm (s, a, r, s′) làm thay đổi Q[s,a] trong phần việc của mình.

Năm thành viên làm lần lượt theo [phân công chính thức](#assignment). Mã B01A–B02C là mã nội bộ tách hai bài trong đề. C01–C05 chỉ năm câu hỏi trang 4.

Tỉ lệ thắng tăng và Q ổn định là mục tiêu cần kiểm tra. Nếu kết quả khác kỳ vọng, báo cáo số liệu và nguyên nhân có thể. Chỉ kết luận tối ưu khi có chuẩn tối ưu độc lập để đối chiếu.

### 01.1. Câu hỏi thực nghiệm

1. Khi giữ nguyên decay và ngân sách học, hai thuật toán khác nhau ra sao về tỉ lệ thắng trong training và khi chọn greedy?
2. Nếu chỉ thay decay, xu hướng đó có giữ nguyên trong từng thuật toán không?
3. Khi xác suất rơi hố giảm, số episode đến đích tăng hay số episode hết giờ tăng?
4. Có bằng chứng nào cho thấy Q còn thay đổi đáng kể ở những state được thăm nhiều?

<a id="assignment"></a>

### 01.2. Official assignment

| Member ID | Thành viên | Requirement | Phạm vi |
| :--- | :--- | :--- | :--- |
| M01 | Nhật | B01A | Environment Foundation & Configuration |
| M02 | Minh | B01B, C03 | Q-table, ε-greedy và Epsilon Decay |
| M03 | Viên | B01C, C01 | Q-learning và Training Analysis |
| M04 | Lạc | B02A, C02 | SARSA và Training Analysis |
| M05 | Thường | B02B, B02C, C04, C05 | Evaluation, Experimental Comparison và Final Integration |

### 01.3. Requirement inventory

| ID | Nguồn Lab2.pdf | Sản phẩm có thể kiểm tra |
|---|---|---|
| B01A | Bài 1, tr. 1–2 | Môi trường FrozenLake, cấu hình, metadata và ví dụ reset/step |
| B01B | Bài 1, tr. 1–2 | Q khởi tạo bằng 0, ε bắt đầu bằng 1 và giảm sau mỗi episode |
| B01C | Bài 1, tr. 1–2 | Q-learning, đường đi, xu hướng thắng và độ ổn định Q theo [quy trình đo](#evidence-b1) |
| B02A | Bài 2, tr. 2–3 | SARSA, trace tái sử dụng action và kết quả riêng |
| B02B | Bài 2, tr. 2–3 | Đánh giá greedy và so sánh trên cùng trục khi is_slippery=True |
| B02C | Bài 2, tr. 2–3 | Đối chiếu hai decay trong từng thuật toán |
| C01 | Tr. 4 | Vì sao Q-learning là off-policy |
| C02 | Tr. 4 | Khác biệt giữa hai TD target |
| C03 | Tr. 4 | Hệ quả của ε cao hoặc thấp qua xác suất và lịch giảm |
| C04 | Tr. 4 | Rủi ro qua tỷ lệ rơi hố, về đích và timeout |
| C05 | Tr. 4 | Reward dao động mạnh hoặc không tăng, ba nguyên nhân kèm kiểm tra và cách khắc phục |

### 01.4. Mô hình bài toán

| Đại lượng | Ý nghĩa trong bài | Cách quan sát |
|---|---|---|
| S | Tập vị trí trên bản đồ | Đọc observation_space.n |
| A | Các hướng Agent có thể chọn | Đọc action_space.n và kiểm tra ánh xạ |
| P | Phân phối vị trí mới khi chọn hướng | Ghi nhiều transition cùng (s,a) ở môi trường trượt |
| R | Phần thưởng tức thời | Ghi reward cả bước cuối |
| γ | Trọng số của phần thưởng tương lai | Lấy từ config của lượt học |

Trong bản đồ minh họa, bước 10 → 14 có thể nhận 0 dù từ 14 có thể đi đến đích.
Điều này giải thích vì sao phải dùng giá trị của bước tiếp theo để học.
Với môi trường trượt, cần phân biệt hướng đã chọn và ô thực tế đến được.
Cập nhật cột action đã chọn ngay cả khi Agent bị trượt sang hướng khác.

### 01.5. Những đại lượng dễ nhầm

- Q(s,a) ước lượng tổng reward có chiết khấu. Một ô Q bằng 0.8 chưa đủ để kết luận xác suất thắng là 80%.
- Reward episode dùng để tính tỉ lệ thắng là tổng không chiết khấu theo reward mặc định.
- Chính sách trong training có thể khám phá. Đánh giá greedy loại bỏ phần khám phá chủ động nhưng vẫn có trượt.
- Khi SARSA được đánh giá greedy, chính sách đánh giá có thể khác chính sách đã tạo dữ liệu học.

### 01.6. Tiêu chí đọc kết quả

Thống kê riêng từng seed trước khi tính trung bình. Nếu chỉ một seed đạt kết quả tốt, nêu rõ khoảng biến thiên.
Khi không đủ bằng chứng phân biệt hai phương án, ghi nhận mức chênh lệch quan sát được và giới hạn của năm lần lặp.

### 01.7. Đọc đề theo mạch học và đánh giá

| S01 | Điều cần thể hiện | Nơi người chấm kiểm tra |
|---|---|---|
| A, tr. 1 | Nối ô với hàng Q, hướng với cột Q. Phân biệt khám phá với trượt và giải thích TD dùng một mẫu để cập nhật ước lượng hiện tại | N02–N06, C03 |
| A và B, tr. 1–2 | Phân biệt hành vi lấy mẫu và hành động trong target. Giải thích vì sao bảng lớn dẫn tới ý tưởng xấp xỉ Q bằng mạng ở chương sau | N06–N09, C01–C02, N15 |
| Bài 1, tr. 1–2 | Từ reset đến cập nhật cuối, giữ Q qua episode. Đối chiếu cả ba mục tiêu với dữ liệu chính thức | N03–N07 minh họa, N10–N11 và N15 kết luận |
| Bài 2, tr. 2–3 | Bước 1–3 dùng D01, Q mới và siêu tham số. Bước 4–6 chọn, cập nhật, chuyển tiếp đúng a′ và lặp đủ ngân sách. Bước 7 đóng băng Q và đánh giá greedy | N01–N05, N08–N10, TC14–23 |
| Bài 2 và C, tr. 2–4 | Hai đường học chung trục trên hồ trơn, thay decay trong từng thuật toán, phân tích rủi ro và chẩn đoán reward | N11–N14, [năm câu hỏi](#sec-17) |

Đề cho 16 hoặc 64 ô. Nhóm đề xuất 4×4 cho so sánh chính, dùng 64 ô để thử kích thước động. Hình trang 1 gợi ý trực quan hóa policy. Sơ đồ buffer trang 3 không bổ sung bước replay vào vòng SARSA. Đồ thị trang 4 minh họa cách đặt các đường cạnh nhau, không đặt chuẩn reward âm hay yêu cầu Expected SARSA. Cấu hình ở mục 14 là lựa chọn của nhóm.

[Trở về mục lục](#muc-luc)

<a id="sec-02"></a>

## 02. Repository Audit

Mốc đối chiếu cấu trúc là `lab2.v1` tại `28ca720`. Kiểm tra lại HEAD và working tree khi nhận từng lượt. Nhánh tích hợp do nhóm quyết định.

- [Khung Lab 2](../../../../../src/lab/lab_2/README.md) có config, src, notebook, __tests__ và reports/assets. Giữ thư mục trống bằng .gitkeep. Các file Python bên dưới là thiết kế dự kiến.
- [Quy tắc audit](../../../../../.agents/rules/CODEBASE_AUDIT.md) yêu cầu đối chiếu trạng thái thật trước thay đổi nhiều file. Chưa xác minh kernel hay phiên bản thư viện cho Lab 2.
- [Rule 011–012](../../../../rule_for_human%26AI/rule_code/rule_code.md) ghi COURSE_WORK/docs/plan-doc/plan_before_process/. Repo dùng docs/plan/plan_before_process/. Thường cần chốt đường dẫn áp dụng trước khi lập pre-process.
- [Bảng điều phối](../../../plan_detail/lab/lab2/plan_detail.md) dẫn tới năm hồ sơ M01–M05. Dùng mục 05 để đối chiếu trách nhiệm, mục 04 để kiểm tra giao diện.

### 02.1. Cây thư mục quan sát được trước implementation

```text
src/lab/lab_2/
├── README.md
├── __tests__/                 README.md, .gitkeep
├── config/
│   ├── README.md
│   └── __tests__/             README.md, .gitkeep
├── notebook/
│   ├── README.md
│   └── __tests__/             .gitkeep
├── reports/assets/            .gitkeep
└── src/
    ├── README.md
    ├── __tests__/             README.md, .gitkeep
    ├── algorithms/            .gitkeep
    ├── environments/          .gitkeep
    ├── evaluation/            .gitkeep
    ├── experiments/           .gitkeep
    ├── policies/              .gitkeep
    └── visualization/         .gitkeep
```

### 02.2. Hồ sơ cần đọc theo phạm vi

| Tài liệu | Người đối chiếu | Câu hỏi trước khi làm |
|---|---|---|
| [Quản trị](../../../../../.agents/README.md) | Cả nhóm | Đâu là rule cố định, đâu là tài liệu đang thay đổi? |
| [Notebook](../../../../../.agents/rules/NOTEBOOK_HEADER_CONVENTION.md) | Tác giả từng section | Cell đầu và liên kết đến source, cấu hình, kết quả đã đủ chưa? |
| [Kết quả](../../../../../.agents/rules/RESULTS_REPORTING.md) | Nhật, Thường | Người đọc truy ra lượt chạy nào từ mỗi kết luận? |
| [Đặt tên](../../../../../.agents/rules/NAMING_CONVENTION.md) | Cả nhóm | Tên module có thống nhất với import và test? |
| [Folder](../../../../../.agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md) | Thường | Có tạo nhầm thư mục run bên trong source? |
| [Ghi nhận lần chạy](../../../../../.agents/rules/LOGGING_CHECKPOINT_RULES.md) | Minh, Thường | Kết quả của hai cấu hình có ghi đè nhau không? |

### 02.3. Kiểm tra trước khi sửa

Tại root repository, ghi lại kết quả của các lệnh đọc sau trong pre-process cá nhân.

```sh
git status --short --branch
git rev-parse HEAD
git ls-files src/lab/lab_2
rg --files --hidden src/lab/lab_2
```

So sánh file được Git theo dõi với file thực tế. Nếu đồng đội đang sửa cùng section, điều phối thứ tự trước khi viết.
Không coi file chưa được track là file có thể xóa.
Nếu kernel khác interpreter chạy test, Nhật ghi cả hai đường dẫn và xử lý trước khi công bố môi trường tái lập.

[Trở về mục lục](#muc-luc)

<a id="sec-03"></a>

## 03. Source Architecture

### Cây đích và quyền sửa file

Đường dẫn tương đối từ `src/lab/lab_2/`. Cây hiện trạng ở mục 02.1. Các tên dưới đây mô tả đích sau triển khai. Giữ .gitkeep tại thư mục trống trước khi có nội dung.

```text
lab_2/
├── README.md                         # Hướng dẫn tái lập
├── config/
│   └── experiment_config.py          # Cấu hình và lịch seed
├── src/
│   ├── contracts.py                  # Kiểu dữ liệu dùng chung
│   ├── environments/factory.py        # Khởi tạo và inspection
│   ├── policies/epsilon_greedy.py     # Q-table và policy
│   ├── algorithms/
│   │   ├── q_learning.py             # Off-policy
│   │   └── sarsa.py                  # On-policy
│   ├── evaluation/evaluate.py         # Rollout greedy
│   ├── experiments/
│   │   ├── history.py                # Chuỗi episode
│   │   ├── comparison.py             # Điều phối và so sánh
│   │   └── results.py                # Đọc và kiểm tra tệp kết quả
│   └── visualization/learning_curves.py
├── __tests__/                        # Test theo module trong bảng dưới
├── notebook/lab2_frozenlake.ipynb    # Notebook duy nhất
└── reports/assets/                   # Hình đã nghiệm thu
```

| ID | File | Owner | Giao diện hoặc phạm vi | Bên nhận | Test dự kiến trong __tests__/ | TC |
|---|---|---|---|---|---|---|
| F01 | `config/experiment_config.py` | Nhật | ExperimentConfig, build_seed_schedule | Cả nhóm | `test_configuration.py` | 04,24 |
| F02 | `src/contracts.py` | Nhật | D01–D13, kiểm tra schema | Cả nhóm | `test_contracts.py` | 33 |
| F03 | `src/environments/factory.py` | Nhật | get_runtime_report, make_env, inspect_env | Hai trainer, runner, N01–02 | `test_environment.py` | 01,24 |
| F04 | `src/policies/epsilon_greedy.py` | Minh | init_q, choose_action, next_epsilon | Hai trainer, runner | `test_policy.py` | 02–03,05–09 |
| F05 | `src/experiments/history.py` | Minh | summarize, kiểm tra TrainingRow | Hai trainer, N11–12 | `test_history.py` | 26,27 |
| F06 | `src/algorithms/q_learning.py` | Viên | train_q_learning | comparison, N06–07 | `test_q_learning.py` | 10–13,18–20,25 |
| F07 | `src/algorithms/sarsa.py` | Lạc | train_sarsa | comparison, N08–09 | `test_sarsa.py` | 14–20,25 |
| F08 | `src/evaluation/evaluate.py` | Thường | evaluate_greedy | comparison | `test_evaluation.py` | 21–23 |
| F09 | `src/experiments/comparison.py` | Thường | run_comparison, compare_by_seed | CLI, N10 | `test_comparison.py` | 25,28,29 |
| F10 | `src/experiments/results.py` | Thường | read_manifest, load_runs, load_evaluation | N10 | `test_results.py` | 31 |
| F11 | `src/visualization/learning_curves.py` | Thường | plot_learning_curves, plot_decay_comparison | N11–12 | `test_visualization.py` | 30 |
| F12 | `notebook/lab2_frozenlake.ipynb` | Cả nhóm | Sections N00–N15 | Người đọc | `test_notebook.py` | 32 |

F10 tách I/O khỏi F09 để notebook có thể đọc kết quả mà không kích hoạt quá trình học. F12 phân quyền theo cell tại mục 11. Tác giả mỗi file chịu trách nhiệm test tương ứng. Các TC xuất hiện ở nhiều file phải được kiểm tra ở cả biên module và khi tích hợp.

Notebook gọi API. Module so sánh gọi từng trainer và runner. Hai trainer dùng chung policy và history, giữ riêng thứ tự chọn action. Runner chỉ đọc Q và dùng môi trường riêng. contracts không import trainer, notebook hay biểu đồ.

### 03.1. Sơ đồ phụ thuộc

```mermaid
flowchart TD
    CLI[Chạy thí nghiệm] --> CMP[comparison]
    CMP --> Q[q_learning]
    CMP --> S[sarsa]
    CMP --> E[evaluate]
    CMP --> F[factory]
    Q --> P[epsilon_greedy]
    S --> P
    E --> P
    Q --> H[history]
    S --> H
    CMP --> R[Kết quả từng lượt]
    R --> NB[Notebook]
    NB --> V[learning_curves]
```

Mũi tên từ CLI đến các module thể hiện lời gọi. Đoạn từ comparison qua kết quả đến notebook thể hiện đường đi dữ liệu.
Factory tạo env và truyền vào hàm nhận. Trainer không tạo lại env giữa chừng.

### 03.2. Biên giới khi thay đổi file

| Thay đổi | Người sửa | Người cần kiểm tra lại |
|---|---|---|
| Kiểu hoặc thứ tự trường transition | Nhật | Cả hai trainer và runner |
| Giới hạn bước, reward hoặc bản đồ | Nhật | Cả nhóm vì định nghĩa thí nghiệm đổi |
| Cách xử lý hòa điểm | Minh | Viên, Lạc, Thường vì action có thể thay đổi |
| Target Q-learning | Viên | Thường kiểm tra lại số liệu dùng trong so sánh |
| Thời điểm chọn a′ | Lạc | Lạc kiểm tra trace, Thường kiểm tra bảng kết quả |
| Cửa sổ trung bình | Minh | Thường cập nhật hình, chú thích và nhận xét |
| Màu và nhãn hình | Thường | Thường kiểm tra tham chiếu |

### 03.3. Import và cách tổ chức code

Dự kiến chạy module từ root repository bằng cùng interpreter với notebook.
Kiểm tra import đầy đủ theo cấu trúc src.lab.lab_2 trước khi quyết định thêm package marker.
Tránh import trần một module tên config vì nhiều thư mục có cùng tên.
Không gắn đường dẫn tuyệt đối máy cá nhân vào notebook. Ghi rõ working directory cần thiết.

- Các hàm cập nhật một bước nhận số hoặc mảng nhỏ để có thể test mà không cần chạy môi trường.
- Không đặt vòng lặp huấn luyện vào cell. Đề xuất dùng comparison.py làm entry point chạy từ terminal và cung cấp hàm đọc kết quả cho notebook.
- Tên src/experiments chỉ nơi chứa code điều phối. Dữ liệu từng lượt thuộc thư mục runtime tách biệt, cần chốt ở mục 16.
- Khi xuất hình, dùng dữ liệu đã kiểm tra và trả về Figure để người gọi quyết định hiển thị hoặc lưu.

[Trở về mục lục](#muc-luc)

### 03.4. Runtime Data Flow

Đọc sơ đồ dưới theo hướng truyền dữ liệu. Một mũi tên mô tả đầu ra mà bên nhận cần, không mặc định hai module import trực tiếp lẫn nhau.

```text
F01 + F02 → F09 → F03 + F04 → F06 hoặc F07 → TrainingResult
                                                 ├── Q → F08 → EpisodeResult
                                                 └── history → F05 → CurveSeries
F09 → kết quả theo RunKey → F10 → F12 → F11 → N11, N12
```

**Khởi tạo.** F09 xác định RunKey trước khi mở môi trường. F03 cung cấp kích thước cho F04. Hai trainer nhận cùng quy ước state và action. Mỗi lượt sở hữu một Q-table riêng.

**Học.** F06 và F07 có chung đầu ra D09. Chúng khác nhau ở cách tính target và thời điểm chọn action. Giữ quyết định này trong từng trainer để có thể kiểm chứng độc lập bằng V03 và V04.

**Đánh giá.** F08 đọc Q đã học, dùng môi trường đánh giá riêng và trả kết cục theo episode. Nếu Q thay đổi trong rollout, loại kết quả đánh giá bị ảnh hưởng và kiểm tra lại bản Q dùng làm đầu vào.

**Đọc lại.** F10 kiểm tra dữ liệu lưu theo D13 trước khi notebook tổng hợp. Khi thiếu một khóa, nêu rõ thuật toán, decay và seed bị thiếu. N10 không được tự thay dữ liệu thiếu bằng kết quả của lượt khác.

### 03.5. Change Impact Analysis

| Thay đổi dự kiến | Đường ảnh hưởng | Bằng chứng cần kiểm tra lại |
|---|---|---|
| Kích thước bản đồ | F03 → F04 → F06, F07, F08 | Shape, miền state và diễn giải N02–N03 |
| Quy tắc hòa điểm | F04 → hai trainer và runner | TC08–09, lịch seed và khả năng so sánh lượt cũ |
| Ý nghĩa timeout | F06, F07 → F08 → N10 | TC18–23 và số lượt trong từng nhóm kết cục |
| Cửa sổ thống kê | F05 → F11 → N11–N12 | TC26–27, TC30 và vị trí điểm đầu |
| Schema kết quả | F02 → F09, F10 → F12 | TC28–29, TC31–32 và phiên bản trên manifest |

Ví dụ khi chỉ đổi cửa sổ, Thường có thể tính lại đường cong từ history còn đủ episode. Nếu đổi quy tắc hòa điểm, dữ liệu cũ đã phát sinh từ một policy khác. Thường phải đánh giá lại điều kiện ghép cặp trước khi dùng lại kết quả.

<a id="sec-04"></a>

## 04. Data & API Contracts

| Giao diện | Đầu vào → đầu ra | Bất biến |
|---|---|---|
| make_env(config) | Cấu hình → môi trường mới | Mỗi lượt chạy có instance riêng, bên tạo chịu trách nhiệm đóng |
| init_q(n_states, n_actions) | Hai số nguyên dương → mảng float | Toàn 0, không dùng chung vùng nhớ giữa lần chạy |
| choose_action(q, state, epsilon, rng) | Hàng Q theo state và RNG → action | Chỉ số hợp lệ, đề xuất bốc đều giữa các cực đại khi hòa |
| next_epsilon(epsilon, decay, floor) | Ba số → max(floor, epsilon × decay) | Gọi một lần sau mỗi episode |
| train_q_learning / train_sarsa | (env, config, seeds) → TrainingResult | Cùng cấu trúc kết quả, giữ Q qua các episode |
| evaluate_greedy(env, q, seeds) | Q cuối và lịch seed → danh sách EpisodeResult | ε = 0, không sửa Q |
| summarize(history, window) | Chuỗi episode → thống kê theo cửa sổ | Giữ thứ tự episode, tách seed và thuật toán |

**EpisodeResult** gồm episode, reward_sum, steps, terminated, truncated, outcome. Với reward mặc định, nếu terminated thì phân biệt goal (+1) và hole (0). Chỉ timeout khi truncated mà không terminated. Giữ cả hai cờ gốc.

**TrainingResult** gồm run_key, config, seeds, q_table, history và q_diagnostics. Mỗi dòng history gắn EpisodeResult với ε đã dùng. Diagnostics lưu mốc episode, mức thay đổi Q và số lượt thăm từng cặp (s,a). Khóa so sánh là (algorithm, decay_id, base_seed). Từ chối khóa trùng, dữ liệu không hữu hạn hoặc sai kích thước.

**Quy tắc TD** dùng Q[s,a] ← Q[s,a] + α × (target − Q[s,a]). Nếu terminated, target = r kể cả khi hai cờ cùng bật. Đề xuất coi timeout là giới hạn ngoài của lượt chạy, vẫn tính giá trị kế tiếp rồi dừng. Với SARSA ở timeout, lấy mẫu a′ để tính target nhưng không gọi step thêm.

### 04.1. Sổ cấu hình

| Khóa | Kiểu | Mặc định dự kiến | Quy tắc kiểm tra | Phụ trách |
|---|---|---|---|---|
| env_id | string | FrozenLake-v1 | Đăng ký được ở runtime | Nhật |
| map_name | string | 4x4 | Đọc lại ma trận ô thực tế | Nhật |
| is_slippery | bool | True | Giữ nguyên cho toàn bộ phép so sánh | Nhật |
| max_episode_steps | int hoặc None | None | Ghi giới hạn hiệu lực do wrapper áp dụng | Nhật |
| alpha | float | 0.1 | 0 < α ≤ 1 | Viên, Lạc |
| gamma | float | 0.99 | 0 ≤ γ ≤ 1 | Viên, Lạc |
| epsilon_start | float | 1.0 | Theo yêu cầu B01B | Minh |
| epsilon_floor | float | 0.05 | 0 ≤ floor ≤ start | Minh |
| decays | tuple | 0.999, 0.9999 | Mỗi số thuộc (0,1], không trùng | Minh |
| training_episodes | int | 20000 | Dương, loại bool | Thường |
| evaluation_episodes | int | 1000 | Dương, loại bool | Thường |
| base_seeds | tuple | 0,1,2,3,4 | Số nguyên không âm và phân biệt | Nhật |
| window | int | 500 | 1 đến training_episodes | Minh |
| diagnostic_interval | int | 1000 | Dương, giữ cả mốc cuối | Viên, Lạc |
| tie_break | enum | uniform_max | Cùng cách xử lý hòa điểm cho hai thuật toán | Minh |
| bootstrap_on_timeout | bool | True | Chỉ áp dụng nếu chưa terminated | Thường |

Tham số thật dùng cho lượt chạy phải được lưu cùng kết quả. Không suy ngược từ giá trị mặc định trong source sau khi cấu hình thay đổi.
Từ chối NaN và vô cực trước khi kiểm tra miền số.

### 04.2. Quy ước kiểu và chỉ số

- State và Action là chỉ số nguyên bắt đầu từ 0. Cấm dùng -1 để thay cho action chưa chọn vì NumPy có thể truy cập cột cuối.
- Episode trong báo cáo bắt đầu từ 1. Phần tử history[0] là episode 1 với ε ban đầu.
- Chỉ số step trong trace bắt đầu từ 1 sau reset. Tổng steps bao gồm cả hành động kết thúc.
- Q dùng số thực float64, shape (S,A). Visits có cùng shape và kiểu số nguyên không âm.
- Outcome nhận một trong goal, hole, timeout với FrozenLake mặc định. Dữ liệu khác quy ước dừng ở bước kiểm tra.
- Một giá trị chưa được đo để trống với lý do hoặc NOT_RUN. Số 0 chỉ dùng cho phép đo hay khởi tạo có nghĩa.

### 04.3. Danh mục hợp đồng dữ liệu

Các cấu trúc dưới đây mô tả dữ liệu trao đổi. Không yêu cầu tạo một class riêng cho từng khối. Ưu tiên tái sử dụng cấu trúc có cùng vòng đời.

#### D01 · EnvironmentInfo

F03 cung cấp metadata. Các module phía sau đọc dữ liệu đã nhận qua phiên bản tích lũy.

```text
env_id: str
map_rows: tuple[str]
n_states: int
n_actions: int
action_labels: tuple[str]
is_slippery: bool
effective_horizon: int
reward_mode: str
```

- Kiểm tra đầu ra — Số ô bằng n_states và số nhãn bằng n_actions.
- Khi có sai lệch — Nếu map không đúng, dừng trước khi cấp phát Q.

#### D02 · SeedSchedule

F01 tạo lịch seed để trainer và runner dùng cùng quy ước.

```text
base_seed: int
train_env_seed: int
train_policy_seed: int
eval_env_seeds: tuple[int]
eval_policy_seeds: tuple[int]
derivation_version: str
```

- Kiểm tra đầu ra — Mỗi dãy evaluation đủ số episode và cùng thứ tự cho từng cặp so sánh.
- Khi có sai lệch — Nếu thiếu seed, tạo lại toàn bộ lịch từ cùng đặc tả.

#### D03 · RunKey

Nhật định nghĩa RunKey trong F02. Mỗi trainer sử dụng khóa của lượt hiện tại. F09 tạo danh sách khóa của thí nghiệm chính thức.

```text
algorithm: enum
decay_id: str
base_seed: int
```

- Kiểm tra đầu ra — Duy nhất trong một phiên cấu hình đã khóa.
- Khi có sai lệch — Dùng nhãn decay chuẩn để tránh lỗi so khớp chuỗi số thực.

#### D04 · Transition

Viên, Lạc tạo dữ liệu cho Test thuật toán và trace.

```text
state: int
action: int
reward: float
next_state: int
terminated: bool
truncated: bool
```

- Kiểm tra đầu ra — Cả hai state hợp lệ và action thuộc state trước bước đi.
- Khi có sai lệch — Nếu action sai, ghi step gây lỗi và dừng lượt.

#### D05 · UpdateTrace

Viên, Lạc tạo dữ liệu cho N06, N08, C02.

```text
transition: Transition
next_action: int hoặc None
old_q: float
bootstrap_value: float
target: float
td_error: float
new_q: float
```

- Kiểm tra đầu ra — new_q gần bằng old_q + alpha × td_error.
- Khi có sai lệch — Giữ ví dụ nhỏ để tái hiện lỗi thay vì lưu mọi step.

#### D06 · EpisodeResult

F02 định nghĩa EpisodeResult. Trainer và runner tạo từng bản ghi theo cùng quy ước.

```text
episode: int
reward_sum: float
steps: int
terminated: bool
truncated: bool
outcome: enum
```

- Kiểm tra đầu ra — Có ít nhất một cờ dừng, reward bằng 1 khi và chỉ khi goal.
- Khi có sai lệch — Nếu cả hai cờ bật, dùng kết cục tự nhiên và giữ cờ gốc.

#### D07 · TrainingRow

Minh tạo dữ liệu cho Viên, Lạc, Thường.

```text
run_key: RunKey
result: EpisodeResult
epsilon_used: float
```

- Kiểm tra đầu ra — Mỗi khóa có một dòng cho mỗi episode.
- Khi có sai lệch — Nếu thiếu episode, báo khoảng bị thiếu trước khi vẽ.

#### D08 · QDiagnostic

Viên và Lạc ghi chẩn đoán cho thuật toán của mình. Thường đọc lại khi so sánh.

```text
episode: int
q_snapshot: float[S,A]
max_abs_delta: float
visits: int[S,A]
distinct_pairs: int
```

- Kiểm tra đầu ra — Tổng số lượt thăm bằng tổng số bước tích lũy.
- Khi có sai lệch — Nếu hai mốc dùng chung vùng nhớ, chụp lại Q bằng bản sao.

#### D09 · TrainingResult

Mỗi trainer trả kết quả cho bên gọi. Thường dùng chung cấu trúc này cho hai thuật toán.

```text
run_key: RunKey
config: ExperimentConfig
seeds: SeedSchedule
q_table: float[S,A]
history: sequence[TrainingRow]
q_diagnostics: sequence[QDiagnostic]
```

- Kiểm tra đầu ra — Chiều dài history khớp ngân sách, Q cuối hữu hạn.
- Khi có sai lệch — Ở M05, chặn đánh giá nếu cấu hình khác manifest. M03 và M04 kiểm tra kết quả riêng theo RunKey đã truyền.

#### D10 · EvaluationRow

Thường tạo dữ liệu cho N10 và C04.

```text
run_key: RunKey
eval_index: int
env_seed: int
policy_seed: int
result: EpisodeResult
```

- Kiểm tra đầu ra — Một dòng trên mỗi lượt đánh giá của mỗi Q cuối.
- Khi có sai lệch — Trùng eval_index thì kiểm tra việc chạy nối hoặc ghi lặp.

#### D11 · CurveSeries

Minh đặc tả phép tổng hợp và kiểm tra trên history mẫu. Thường gọi lại cho N11–N12.

```text
run_key: RunKey
window: int
ending_episodes: int[]
win_rates: float[]
```

- Kiểm tra đầu ra — Hai vector dài E − W + 1 và cùng mốc x.
- Khi có sai lệch — Nếu E nhỏ hơn W, yêu cầu chọn cửa sổ smoke test riêng.

#### D12 · RunSummary

Thường tạo dữ liệu cho Cả nhóm.

```text
key: RunKey
phase: enum
first_episode: int
last_episode: int
episodes: int
reward_sum: float
goals: int
holes: int
timeouts: int
mean_steps: float
```

- Kiểm tra đầu ra — Ba bộ đếm cộng lại bằng episodes của đúng phase.
- Khi có sai lệch — Nếu khác, truy ngược episode thiếu trước khi chia tỉ lệ.

#### D13 · RunManifest

Thường tạo dữ liệu cho người tái lập.

```text
schema_version: str
source_revision: str
working_tree_state: str
runtime_versions: mapping
config: ExperimentConfig
environment: EnvironmentInfo
seed_schedules: mapping[int, SeedSchedule]
artifacts: mapping[RunKey, relative_paths]
run_keys: sequence[RunKey]
status: enum
```

- Kiểm tra đầu ra — Chỉ đánh dấu hoàn tất khi kiểm tra đủ khóa và dữ liệu.
- Khi có sai lệch — Giữ trạng thái partial nếu tiến trình dừng giữa chừng.

### 04.4. Giao diện gọi giữa các module

Chữ ký dưới đây là đề xuất phục vụ review. Các mảng do bên gọi sở hữu, ngoại trừ Q đang được cập nhật bên trong trainer.

**Nhật** · `make_env(config) -> Env`

- Hành vi — Mỗi lần gọi tạo một env và các wrapper cần thiết.
- Ràng buộc — Bên gọi đóng env trong finally kể cả khi kiểm tra thất bại.

**Nhật** · `inspect_env(env) -> EnvironmentInfo`

- Hành vi — Đọc runtime và ánh xạ state, action.
- Ràng buộc — Không dùng lượt reset minh họa để khởi đầu training.

**Nhật** · `build_seed_schedule(base_seed, evaluation_episodes) -> SeedSchedule`

- Hành vi — Tạo luồng độc lập có tên cố định.
- Ràng buộc — Thêm thuật toán khác không làm thay đổi lịch đã tạo.

**Minh** · `init_q(n_states, n_actions) -> QTable`

- Hành vi — Cấp phát mảng mới toàn 0.
- Ràng buộc — Không trả mảng global dùng chung.

**Minh** · `choose_action(q, state, epsilon, rng) -> int`

- Hành vi — So sánh số ngẫu nhiên với ε và xử lý hòa điểm.
- Ràng buộc — Không sửa hàng Q hoặc dùng RNG của env.

**Minh** · `next_epsilon(epsilon, decay, floor) -> float`

- Hành vi — Áp dụng decay sau khi ghi xong episode.
- Ràng buộc — Không tự giảm ε trong choose_action.

**Minh** · `summarize(history, window) -> CurveSeries`

- Hành vi — Yêu cầu một RunKey và thứ tự 1 đến E liên tục. Báo lỗi tại vị trí lệch đầu tiên trước khi tính trung bình.
- Ràng buộc — Không nối cuối seed trước với đầu seed sau.

**Viên** · `train_q_learning(env, config, seeds) -> TrainingResult`

- Hành vi — Dùng max Q cho target khi còn bootstrap.
- Ràng buộc — Không lấy action ngẫu nhiên làm target.

**Lạc** · `train_sarsa(env, config, seeds) -> TrainingResult`

- Hành vi — Tái sử dụng action đã chọn cho bước kế tiếp.
- Ràng buộc — Không lấy max thay cho action đã chọn.

**Thường** · `evaluate_greedy(env, q, seeds) -> sequence[EpisodeResult]`

- Hành vi — Reset theo lịch evaluation và dùng ε bằng 0.
- Ràng buộc — Không khởi tạo lại Q hoặc cập nhật Q.

**Thường** · `run_comparison(config) -> RunManifest`

- Hành vi — Gọi trainer phù hợp, đánh giá và lưu từng RunKey.
- Ràng buộc — Không ghi đè kết quả đã hoàn thành.

**Thường** · F10 · `load_runs(manifest, algorithm) -> sequence[TrainingResult]`

- Hành vi — Đọc kết quả đúng phiên đã chọn.
- Ràng buộc — Không tự huấn luyện nếu thiếu tệp.

**Thường** · `plot_learning_curves(series, decay) -> Figure`

- Hành vi — Vẽ hai thuật toán ở cùng decay.
- Ràng buộc — Từ chối hai series lệch trục episode.

#### 04.4.1. Giao diện đọc kết quả và trực quan hóa

| Chữ ký dự kiến | Owner · File | Tiền điều kiện | Đầu ra và quy tắc lỗi |
|---|---|---|---|
| `get_runtime_report() -> RuntimeReport` | Nhật · F03 | Kernel hiện tại | Python, executable, working directory, phiên bản gói. Ghi rõ gói thiếu, chặn chạy nếu thiếu dependency bắt buộc |
| `read_manifest(run_path) -> RunManifest` | Thường · F10 | Đường dẫn phiên được chọn | D13 đúng schema, trạng thái complete và đủ khóa. Báo đường dẫn khi thiếu, từ chối partial trong chế độ báo cáo |
| `load_evaluation(manifest) -> sequence[EvaluationRow]` | Thường · F10 | D13 đã kiểm tra | D10 sắp theo RunKey và eval_index. Từ chối dòng trùng, seed sai hoặc thiếu episode |
| `compare_by_seed(all_runs, eval_rows) -> ComparisonSummary` | Thường · F09 | Seq D09 và D10 cùng phiên | D12 theo từng khóa và phase, K08–K09 theo cặp. Báo khóa thừa, thiếu hoặc khác cấu hình cố định |
| `plot_decay_comparison(series) -> Figure` | Thường · F11 | D11 cho cả hai decay và hai thuật toán | Hai ô dùng chung thang đo, mỗi ô hai đường kèm dải theo seed. Từ chối thiếu nhóm hoặc lệch mốc x |

**Ràng buộc bên đọc**

- RuntimeReport mô tả môi trường đang mở notebook. Giữ riêng runtime_versions trong D13 để kiểm tra phiên đã sinh kết quả.
- Mỗi base_seed trong D13 ánh xạ đến đúng một D02. Mỗi RunKey tham chiếu tệp training và evaluation của chính nó. Đường dẫn tương đối được giải từ thư mục manifest.
- ComparisonSummary gồm bảng summaries theo (RunKey, phase, first_episode, last_episode) và bảng contrasts theo (phase, khoảng episode, yếu tố cố định, seed, cặp phương án). Với training phải chỉ rõ khoảng episode khi so sánh.
- D03 dùng decay_id dạng chuỗi chuẩn. Khi lọc bằng số, ánh xạ về ID theo sổ cấu hình. Không dùng so sánh gần đúng để gộp hai lịch khác nhau.
- TC24 kiểm tra môi trường với lịch seed. TC28–29 kiểm tra ghép cặp. TC30 kiểm tra cả hai hình. TC31 áp dụng cho cả ba hàm đọc F10.

#### 04.4.2. Quy tắc ghép dữ liệu từ H01 đến FINAL

- F01 tạo D02 theo đề xuất seed-v1. Với mỗi seed gốc, dùng NumPy SeedSequence với entropy [base_seed, stream_id], lần lượt 0, 1, 2, 3 cho train_env, train_policy, eval_env, eval_policy. Sinh một uint32 mỗi luồng training và một vector dài evaluation_episodes mỗi luồng đánh giá. Đổi từng phần tử sang int khi lưu. Kiểm tra lại toàn lịch khi tải. Seed huấn luyện chỉ khởi tạo một lần mỗi lượt, policy dùng Generator riêng với PCG64. Tách demo khỏi phiên chính.
- D13 giữ lưới đầy đủ. F09 chiếu về cấu hình cục bộ có đúng một decay và một base_seed. F06/F07 tự lập D03 từ tên thuật toán cố định, decay_id dạng chuỗi thập phân chuẩn (ví dụ "0.999") và D02.base_seed. Từ chối giá trị không khớp. F09 so D09.config với phép chiếu, không so trực tiếp tuple một phần tử với cả lưới.
- D08 lưu bản sao độc lập của Q và visits sau cập nhật cuối mốc. Với E không chia hết khoảng đo, ghi thêm E đúng một lần. Dùng Q ban đầu toàn 0 làm mốc ngầm. D09.q_table phải bằng snapshot cuối. Trace D05 dùng tại bước kiểm tra hoặc demo qua hàm cập nhật nội bộ trả D05, tránh lưu toàn bộ transition của lưới.
- F08 trả D06. F09 ghép phần tử thứ i của kết quả với hai seed ở vị trí i−1 cho eval_index = episode = i, bắt đầu từ 1. D12 có episodes = last_episode − first_episode + 1 và reward_sum bằng tổng D06.reward_sum trong đoạn, bằng goals với reward mặc định.
- F09 ghi D09 và D10 riêng cho từng khóa dưới thư mục phiên mới. D13 lưu đường dẫn tương đối, kích thước và SHA-256 từng tệp. Khi tuần tự hóa JSON, biểu diễn mapping có khóa D03 bằng danh sách bản ghi khóa và giá trị, kiểm tra trùng trước khi dựng mapping. Gắn schema và giữ đủ độ chính xác float64.
- D13 chuyển từ partial sang complete khi kiểm tra nội bộ đọc lại đủ lưới, checksum, schema, số dòng, D02, D08 và D10 thành công. Ghi manifest hoàn tất qua tệp tạm rồi đổi tên trong cùng thư mục. F10 dùng chung bộ kiểm tra nhưng API báo cáo chỉ nhận complete. Phiên lỗi giữ partial và ghi khóa lỗi. TC31 thử cả thiếu tệp lẫn sửa nội dung cùng kích thước.

### 04.5. Báo lỗi

Dùng lỗi kiểu dữ liệu khi sai kiểu, lỗi giá trị khi ngoài miền và lỗi runtime khi kết quả môi trường không thỏa giả định.
Đính kèm tên trường, RunKey và episode nếu đã bắt đầu. Không thay reward hỏng bằng 0.
Một lượt lỗi không đóng góp vào mẫu số của báo cáo đủ năm seed. Ghi rõ lượt thiếu và tạm dừng so sánh chính thức.

[Trở về mục lục](#muc-luc)

<a id="sec-05"></a>

## 05. Team Coordination & Handoffs

**Nhật → Minh → Viên → Lạc → Thường → nghiệm thu.**

Mỗi người nhận đúng một phiên bản tích lũy, bổ sung source, test, notebook và bằng chứng của mình rồi chuyển cả phiên bản cho người kế tiếp. Người nhận dùng được toàn bộ phần trước mà không phải xin riêng từng module.

| Mốc | Bên giao → bên nhận | Phần bổ sung | Điều kiện chuyển |
|---|---|---|---|
| H01 | Nhật → Minh | F01–F03, N00–N02 | Tạo và đóng env, kiểm tra schema, tái lập seed |
| H02 | Minh → Viên | F04–F05, N03–N05 | Q độc lập, policy và history qua test với dữ liệu mẫu |
| H03 | Viên → Lạc | F06, N06–N07 | V03, Q cuối, history và nhận xét Q-learning |
| H04 | Lạc → Thường | F07, N08–N09 | V04, trace action và hai trainer cùng kiểu D09 |
| FINAL | Thường → nghiệm thu | F08–F11, N10–N15, F12 hoàn chỉnh | Manifest, hai hình, năm câu trả lời, clean run |

### 05.1. Execution Boundaries

- Người đang giữ phiên bản là người duy nhất thêm nội dung vào notebook F12. Mỗi lần chuyển, chạy từ N00 tới section mới nhất.
- Trước M01, Thường với vai trò tác giả trình thiết kế để duyệt. Nhật triển khai F02 từ mục 04 trong lượt M01. Thường bắt đầu viết code ở M05.
- M04 nhận H03 để dùng chung cấu hình và đối chiếu kết quả. F07 không import F06 và không khởi tạo SARSA bằng Q của Q-learning.
- M05 tự chạy bộ so sánh bằng hai trainer đã nhận. Việc gọi lại module không tạo thêm lượt làm việc cho tác giả.

### 05.2. Workload

| Thành viên | Effort dự kiến | Phạm vi đã tính |
|---|---:|---|
| Nhật | 4 | Runtime, config, contracts và environment |
| Minh | 3.5 | Policy, history và C03 bằng ví dụ |
| Viên | 4 | Trainer, test số học và phân tích riêng |
| Lạc | 4 | Trainer, trace action và phân tích riêng |
| Thường | 5.5 | Runner, hai thí nghiệm, phân tích và tích hợp |
| **Tổng** | **21** | Trọng số tương đối, không quy đổi thành giờ |

### 05.3. Handoff Failure

Nếu ví dụ bàn giao không chạy trên phiên bản nhận được, ghi mã task, lệnh tái hiện, kết quả mong đợi và kết quả thực tế. Giữ nguyên mốc đang kiểm tra đến khi sửa xong. Nếu lỗi nằm trong contract đã duyệt, báo tác động và xin duyệt thay đổi trước khi sửa. Không mở hai lượt triển khai cùng lúc.

Điểm nghẽn chính là M05. Thường chạy kiểm tra ngắn trước khi khởi động cả lưới, xác minh một cặp seed trước khi tổng hợp và chỉ ghép kết quả có cùng điều kiện.

[Trở về mục lục](#muc-luc)


<a id="sec-06"></a>

## 06. M01 · Nhật · Environment Foundation & Configuration

Nhật triển khai nền tảng từ thiết kế đã duyệt, kiểm tra bằng fixture cục bộ và chuyển cả phiên bản H01 cho Minh.

| Phạm vi | Đặc tả |
|---|---|
| Đọc trước | [S01 tr. 1–3, E01–E02](#refs) và [hợp đồng dùng chung](#sec-04) |
| Phụ thuộc | Master Plan và cấu hình đã duyệt |
| Bàn giao | H01 → Minh |
| Cell tự viết | N00–N02 |
| Effort | 4 |

- F03 · `src/environments/factory.py` · `__tests__/test_environment.py`
- F01 · `config/experiment_config.py` · `__tests__/test_configuration.py`
- F02 · `src/contracts.py` · `__tests__/test_contracts.py`
- F12 · `notebook/lab2_frozenlake.ipynb` · `__tests__/test_notebook.py` (chỉ phần cá nhân)

<a id="T01-1"></a>

### 06.1. T01.1 — Runtime & Dependency Specification

`get_runtime_report` → **Versions** · F03 · N01 · [TC24](#TC24)

Đối chiếu phiên bản package trong chính kernel chạy N01 với runtime report. Nếu shell và kernel dùng hai interpreter khác nhau, Nhật xác định lại kernel trước khi bàn giao H01. Một lần import thành công trong shell chưa xác nhận được môi trường notebook.

**Điều kiện runtime** — Kernel dự kiến và terminal tại root.

**Hành vi của hệ thống** — Đọc đường dẫn interpreter, phiên bản Python và thư viện trong cả hai nơi. Đối chiếu phiên bản đang import với gói được khai báo, ghi lệnh chạy từ root.

**Kết quả quan sát** — N01 lưu bảng tên, phiên bản, đường dẫn kernel và working directory.

**Sai lệch** — Import được ở terminal nhưng kernel báo thiếu module. Chọn đúng kernel và khởi động lại trước khi đề xuất cài gói.

<a id="T01-2"></a>

### 06.2. T01.2 — FrozenLake Configuration

`make_env` → **Env** · F01, F03 · N02 · [TC01,04](#TC01)

Dùng cấu hình đã duyệt ở mục 04 cho cả train và evaluation. Với bản đồ 4×4, kiểm tra 16 trạng thái và bốn action trước khi cấp phát Q. Nếu metadata khác cấu hình, dừng tại factory và ghi cả giá trị yêu cầu lẫn giá trị quan sát.

**Điều kiện runtime** — Cấu hình map, cờ trượt, reward và horizon.

**Hành vi của hệ thống** — Tạo hai instance tách biệt cho training và evaluation, ghi spec hiệu lực. Kiểm tra reset và một step hợp lệ, đóng cả hai khi kết thúc.

**Kết quả quan sát** — H01 gồm EnvironmentInfo và ví dụ reset/step.

**Sai lệch** — Đổi cấu hình một env làm thay đổi env còn lại. Kiểm tra factory có dùng biến dùng chung hoặc wrapper được tái sử dụng.

<a id="T01-3"></a>

### 06.3. T01.3 — Environment Factory & Inspection

`inspect_env` → **D01** · F03 · N02 · [TC01](#TC01)

Đối chiếu state $s$ với ô $(s \mathbin{//} n_{cols}, s \bmod n_{cols})$. Ví dụ state 6 trên bản đồ rộng 4 nằm ở hàng 1, cột 2 nếu đếm từ 0. Phân biệt hướng agent yêu cầu với ô thực tế sau khi trượt.

**Điều kiện runtime** — Ma trận ký hiệu từ môi trường.

**Hành vi của hệ thống** — Đánh số theo hàng và đối chiếu state đầu với ký hiệu S. Kiểm tra G và H trong metadata, đối chiếu bốn chỉ số action với implementation đã cài.

**Kết quả quan sát** — N02 trình bày hình hoặc bảng và chú thích hướng đã chọn.

**Sai lệch** — Số ô đúng nhưng thứ tự hàng/cột sai. Dùng bước đi có kết quả xác định trong fixture riêng để kiểm tra ánh xạ.

<a id="T01-4"></a>

### 06.4. T01.4 — Seed Management & Reproducibility

`build_seed_schedule` → **D02** · F01 · N01 · [TC24](#TC24)

Chạy hai bản sao cùng cấu hình và cùng lịch seed. So sánh state đầu, chuỗi action và kết cục theo episode. Nếu state đầu trùng nhưng action khác, kiểm tra thứ tự tiêu thụ RNG của policy trước khi điều tra môi trường.

**Điều kiện runtime** — Seed gốc và số lượt đánh giá.

**Hành vi của hệ thống** — Tách luồng train_env, train_policy, eval_env và eval_policy bằng thứ tự cố định. Seed lần đầu khi train, các reset tiếp theo để luồng tiếp tục. Khi đánh giá dùng từng seed theo lịch.

**Kết quả quan sát** — H01 có lịch tái lập và ví dụ hai lần tạo giống nhau.

**Sai lệch** — Thay thứ tự chạy làm đổi kết quả cùng seed. Kiểm tra trạng thái RNG toàn cục và sinh lại luồng theo khóa.

<a id="T01-5"></a>

### 06.5. T01.5 — Shared Contracts & Foundation Acceptance

`src/contracts.py` · F02 · N00–N02 · [TC33](#TC33)

Nhật chuyển D01–D13 thành các kiểu dữ liệu và quy tắc kiểm tra ở mục 04. F02 phải import độc lập khi F04–F11 còn trống. Dùng dữ liệu mẫu để kiểm tra miền chỉ số, kích thước Q và tính nhất quán của RunKey.

**Ví dụ nghiệm thu** — Với D01 có 16 state và 4 action, tạo một transition hợp lệ. Thay chỉ số action bằng 4, xác minh lỗi nêu rõ trường và miền hợp lệ. Dùng mảng mẫu thay cho hàm init_q của M02.

**Bàn giao** — H01 gồm cấu hình, lịch seed mẫu, báo cáo runtime, test schema và notebook chạy qua N02. Minh có thể xác định S và A từ metadata mà chưa cần trainer.

[Trở về mục lục](#muc-luc)

<a id="sec-07"></a>

## 07. M02 · Minh · Tabular Representation & Exploration

Policy nhận RNG từ bên gọi. History chỉ nhận episode đã kết thúc. Cả hai trainer dùng cùng lịch ε và cùng quy ước chỉ số.

| Phạm vi | Đặc tả |
|---|---|
| Đọc trước | [S01 tr. 1–3, S02 tr. 22, E03](#refs) và [hợp đồng dùng chung](#sec-04) |
| Phụ thuộc | H01 từ Nhật |
| Bàn giao | H02 → Viên |
| Cell tự viết | N03–N05 gồm C03 |
| Effort | 3.5 |

- F04 · `src/policies/epsilon_greedy.py` · `__tests__/test_policy.py`
- F05 · `src/experiments/history.py` · `__tests__/test_history.py`
- F12 · `notebook/lab2_frozenlake.ipynb` · `__tests__/test_notebook.py` (chỉ phần cá nhân)

<a id="T02-1"></a>

### 07.1. T02.1 — Q-table Data Structure

`init_q` → **float[S,A]** · F04 · N03 · [TC02–03](#TC02)

Với $S=16$ và $A=4$, mỗi lượt học có 64 ước lượng độc lập. Hàng $Q[s,:]$ mô tả các lựa chọn tại cùng một state. Giá trị 0 ban đầu chưa cho biết action đã được thử hay chưa. Dùng số lượt thăm để phân biệt hai trường hợp.

**Miền dữ liệu** — S và A đã kiểm tra trong D01.

**Quy tắc biến đổi** — Khởi tạo Q(s,a) là ước lượng return khi chọn a ở s, dùng 0 làm giá trị ban đầu. Tạo hai bảng độc lập rồi ghi thử vào một ô của bảng đầu.

**Bất biến đầu ra** — N03 cho thấy shape, dtype và hàng mẫu trước khi học.

**Sai lệch** — Hai seed dùng chung mảng do khởi tạo ngoài vòng lặp. Đưa init_q vào phạm vi từng RunKey.

<a id="T02-2"></a>

### 07.2. T02.2 — ε-greedy Distribution

`choose_action` · F04 · N04 · [TC08–09](#TC08)

Đặt $G(s)=\arg\max_b Q(s,b)$ là tập các action cực đại. Với $A$ action hợp lệ và cách chọn đều khi hòa điểm, xác suất chọn $a$ là

$$
\pi_\epsilon(a\mid s)=\frac{\epsilon}{A}+
(1-\epsilon)\frac{\mathbf{1}[a\in G(s)]}{|G(s)|}.
$$

Với ε = 0.2 và một cực đại trong bốn action, xác suất chọn cực đại là 0.85. Mỗi action còn lại có xác suất 0.05. Kiểm tra tổng bằng 1 rồi đối chiếu hai biên ε = 0 và ε = 1 với TC08.

<a id="T02-3"></a>

### 07.3. T02.3 — Action Selection Algorithm

`choose_action` → **Action** · F04 · N04 · [TC05,08–09](#TC05)

**Miền dữ liệu** — Một hàng Q và RNG điều khiển được.

**Quy tắc biến đổi** — Nếu u < ε chọn đều trong A, nếu không tìm các chỉ số bằng max. Chọn đều trong tập cực đại, trả chỉ số action thay vì giá trị Q.

**Bất biến đầu ra** — N04 mô tả một nhánh khám phá và một nhánh khai thác.

**Sai lệch** — Luôn trả về 0 khi mọi ô bằng nhau. Kiểm tra tập chỉ số hòa và test với RNG chỉ định.

#### Mã giả cho policy dùng chung

```text
choose_action(q, state, epsilon, rng)
    kiểm tra chỉ số state, miền epsilon và hàng hữu hạn
    u ← số ngẫu nhiên trong [0, 1)
    nếu u < epsilon
        trả một chỉ số đều trong [0, A)
    best ← max(q[state, :])
    candidates ← các chỉ số có giá trị đúng bằng best
    trả một chỉ số lấy đều từ candidates
```

Nếu có k cực đại và A action, mỗi action cực đại có xác suất (1 − ε)/k + ε/A.
Mỗi action còn lại có xác suất ε/A. Tổng xác suất của A action phải bằng 1.
Ở thời điểm Q toàn 0, k = A nên lựa chọn đều dù nhánh khai thác được gọi.

<a id="T02-4"></a>

### 07.4. T02.4 — Tie-breaking Strategy

`choose_action` · F04 · N04 · [TC09](#TC09)

Với hàng `[0, 1, 1, 0]`, tập cực đại là `{1, 2}`. Khi ε = 0, mỗi action trong tập có xác suất 1/2. Khi ε = 0.2, phân phối theo chỉ số là `[0.05, 0.45, 0.45, 0.05]`.

Dùng RNG giả ép chọn từng phần tử của tập cực đại. Nếu luôn trả chỉ số đầu tiên, kiểm tra việc dùng `argmax` đơn lẻ. Với hàng toàn 0, cả bốn action đều hợp lệ.

<a id="T02-5"></a>

### 07.5. T02.5 — Epsilon Decay Schedule & C03

`next_epsilon` → **ε kế** · F04 · N05 · [TC06–07](#TC06)

Episode $e$ tính từ 1 dùng $\epsilon_e=\max(\epsilon_{min},\epsilon_1 d^{e-1})$. Ghi ε đang dùng vào history trước khi giảm. C03 tính hai lịch theo episode trước khi có trainer. N12 đối chiếu thực nghiệm theo cùng thuật toán và seed.

**Miền dữ liệu** — ε đầu, hệ số nhân d và sàn.

**Quy tắc biến đổi** — Dùng ε hiện tại cho toàn episode kể cả a′ cuối nếu cần. Ghi ε đã dùng trước khi đổi sang max(floor, ε × d).

**Bất biến đầu ra** — H02 có bảng ε tại episode 1, 2 và mốc chạm sàn.

**Sai lệch** — Episode đầu đã dùng ε nhỏ hơn 1. Chuyển phép giảm xuống sau khi ghi history.

#### C03 — Exploration Analysis

**C03 · MD05** — Từ cùng ε ban đầu và cùng sàn, lập bảng hoặc vẽ ε theo episode cho hai decay. Liên hệ xác suất khai thác ở T02.2 với hai trường hợp giảm quá nhanh và quá chậm.

Dùng số liệu tính từ công thức. Không suy ra tỷ lệ thắng hoặc mức an toàn từ lịch ε. Thường kiểm tra ảnh hưởng lên kết quả học ở N12.

#### Mốc kiểm tra decay

Với chỉ số episode e bắt đầu từ 1, giá trị sử dụng là max(floor, start × d^(e−1)).
Các số dưới đây tính từ công thức, chưa phải log thực nghiệm.

| Episode | d = 0.999 | d = 0.9999 |
|---:|---:|---:|
| 1 | 1.000000 | 1.000000 |
| 2 | 0.999000 | 0.999900 |
| 500 | 0.606986 | 0.951322 |
| 1000 | 0.368063 | 0.904923 |
| 2995 | 0.050012 | 0.741252 |
| 2996 | 0.050000 | 0.741178 |
| 5000 | 0.050000 | 0.606576 |
| 10000 | 0.050000 | 0.367898 |
| 15000 | 0.050000 | 0.223136 |
| 20000 | 0.050000 | 0.135335 |

Phân biệt mốc sau 2.995 lần giảm với ε sử dụng trong episode 2.995. Giá trị chạm sàn được dùng từ episode 2.996.

<a id="T02-6"></a>

### 07.6. T02.6 — Training History Contract

`TrainingRow` → **D07** · F05 · N05 · [TC27](#TC27)

Đối chiếu từng TrainingRow với episode vừa đóng. Nếu episode cuối bị timeout, dòng cuối vẫn phải có mặt. Kiểm tra thứ tự theo từng RunKey trước khi chuyển history sang bước tổng hợp.

**Miền dữ liệu** — EpisodeResult từ hai trainer.

**Quy tắc biến đổi** — Kiểm tra khóa, số thứ tự, reward, steps, cờ và ε tương ứng. Tách episode training khỏi danh sách evaluation ngay khi nhận.

**Bất biến đầu ra** — H02 có fixture history hợp lệ và trường hợp thiếu dòng.

**Sai lệch** — Ghi một dòng cho mỗi step làm sai mẫu số. Đặt thao tác ghi duy nhất sau vòng step.

<a id="T02-7"></a>

### 07.7. T02.7 — Statistical Aggregation

`summarize` → **D11** · F05 · N05 · [TC26–27](#TC26)

Với reward $r_i$, điểm tại episode $t$ là $m_t=\frac{1}{W}\sum_{i=t-W+1}^{t}r_i$ khi $t\ge W$. Ví dụ `[0, 1, 1, 0]` với W = 2 cho `[0.5, 1, 0.5]` ở episode 2–4. Tính riêng từng seed trước khi lấy trung bình giữa các seed.

**Miền dữ liệu** — Lịch sử một seed và kích thước W.

**Quy tắc biến đổi** — Dùng tổng trượt để tính số lần thắng trong W episode gần nhất. Đặt x ở cuối cửa sổ và giữ trục giống nhau khi so các seed.

**Bất biến đầu ra** — N05 nhận đúng E − W + 1 điểm cho mỗi đường theo seed.

**Sai lệch** — Điểm đầu thấp giả do điền 0 trước khi đủ W. Chỉ xuất điểm khi cửa sổ đủ W phần tử.

[Trở về mục lục](#muc-luc)

<a id="sec-08"></a>

## 08. M03 · Viên · Q-learning

Target = r nếu terminated, ngược lại r + γ max Q[s′,:]. Tách action thu thập dữ liệu khỏi phép max trong target.

| Phạm vi | Đặc tả |
|---|---|
| Đọc trước | [S01 tr. 1–2, S02 tr. 19–23](#refs) và [hợp đồng dùng chung](#sec-04) |
| Phụ thuộc | H02 từ Minh |
| Bàn giao | H03 → Lạc |
| Cell tự viết | N06–N07 gồm C01 |
| Effort | 4 |

- F06 · `src/algorithms/q_learning.py` · `__tests__/test_q_learning.py`
- F12 · `notebook/lab2_frozenlake.ipynb` · `__tests__/test_notebook.py` (chỉ phần cá nhân)

<a id="T03-1"></a>

### 08.1. T03.1 — Off-policy Control

`train_q_learning` → **D05** · F06 · N06 · [TC10](#TC10)

Behavior policy lấy mẫu $A_t$ bằng ε-greedy. Target policy đánh giá action có giá trị lớn nhất ở state kế tiếp. Hai policy có thể chọn cùng action trong một bước. Thuộc tính off-policy được xác định bởi cách xây dựng target.

**Trạng thái trước cập nhật** — Bảng Q tại state 14 trong V03.

**Phép cập nhật và thứ tự ghi** — Viết xác suất chọn action theo ε-greedy và đánh dấu action greedy. Chọn cố ý một action khác cực đại rồi xác minh target vẫn lấy max.

**Kiểm chứng Q-learning** — N06 giải thích policy tạo trải nghiệm và policy mục tiêu.

**Sai lệch** — Dùng Q của action vừa lấy mẫu ở state kế. So với kết quả 0.46 của V03.

<a id="T03-2"></a>

### 08.2. T03.2 — Bellman Optimality Target

`train_q_learning` → **Target** · F06 · N06 · [TC10–13](#TC10)

Với $s^{\prime}$ là state sau bước đi, dùng $Y_t=r$ nếu terminated. Trong các trường hợp còn lại, $Y_t=r+\gamma\max_b Q(s^{\prime},b)$.

Dùng fixture V03 ở mục 15. Hàng kế tiếp `[0.1, 0.2, 0.8, 0.3]` cho $Y_t=0+0.9\times0.8=0.72$. Thay đổi action khám phá kế tiếp phải giữ nguyên target khi hàng Q còn nguyên.

<a id="T03-3"></a>

### 08.3. T03.3 — Temporal Difference Error

`train_q_learning` · F06 · N06 · [TC10–13](#TC10)

Đọc $q_{old}=Q(s,a)$ trước phép ghi. Sai số có dấu là $\delta_t=Y_t-q_{old}$. Với V03, $\delta_t=0.72-0.20=0.52$.

Nếu target nhỏ hơn giá trị cũ, δ phải âm. Chỉ lấy trị tuyệt đối khi tổng hợp độ lớn sai số. Dùng trị tuyệt đối trong phép cập nhật sẽ khiến Q tăng cả khi ước lượng quá cao.

<a id="T03-4"></a>

### 08.4. T03.4 — Q-value Update

`train_q_learning` · F06 · N06 · [TC10–13](#TC10)

Cập nhật $Q(s,a)\leftarrow q_{old}+\alpha\delta_t$. V03 cho $0.20+0.5\times0.52=0.46$. So toàn bộ bảng trước và sau để phát hiện phép ghi lan sang action khác.

**Trạng thái trước cập nhật** — Q cũ, r, γ, α và hàng Q kế tiếp.

**Phép cập nhật và thứ tự ghi** — Tính bootstrap trước khi ghi Q kể cả khi s′ bằng s. Trả về trace gồm target, error và giá trị mới. So các ô còn lại với snapshot.

**Kiểm chứng Q-learning** — Test độc lập cho bước thường, self-loop và reward âm trong fixture số học.

**Sai lệch** — Lấy max toàn bảng thay vì hàng s′. Tạo một hàng khác có giá trị rất lớn để phát hiện sai trục.

#### Truy vết hai lần thăm

Ví dụ dùng môi trường không trượt để kiểm tra phép tính, α = 0.5 và γ = 0.9.
Các ô Q chưa đề cập đều bằng 0.

| Thời điểm | Transition | Q trước | Target | Q sau |
|---|---|---:|---:|---:|
| Episode A | 10 → 14, r = 0 | 0 | 0 | 0 |
| Episode A | 14 → 15, r = 1, terminal | 0 | 1 | 0.5 |
| Episode B | 10 → 14, r = 0 | 0 | 0.45 | 0.225 |

Sau khi đạt đích ở episode A, ô Q[10, xuống] vẫn là 0. Chỉ khi thăm lại cặp này ở episode B thì phép cập nhật một bước mới dùng được giá trị 0.5 tại state 14.
Nếu bảng ở bước đầu episode B đã đổi trước khi thăm lại, kiểm tra xem code có cập nhật ngược toàn quỹ đạo ngoài thiết kế hay không.

<a id="T03-5"></a>

### 08.5. T03.5 — Training Algorithm

`train_q_learning` → **D09** · F06 · N07 · [TC25](#TC25)

**Trạng thái trước cập nhật** — H02 và một RunKey.

**Phép cập nhật và thứ tự ghi** — Reset môi trường, chọn action từ state hiện tại và thực hiện step. Sau update, ghi lượt thăm, xử lý cờ dừng rồi mới quyết định có chọn bước nữa hay không.

**Kiểm chứng Q-learning** — H03 có TrainingResult từ lượt ngắn kết thúc hợp lệ.

**Sai lệch** — Reset Q mỗi lần reset env. So Q sau episode thắng với giá trị đầu episode kế.

#### Mã giả vòng học Q-learning

```text
train_q_learning(env, config, seeds)
    q ← init_q(S, A)
    epsilon ← config.epsilon_start
    rng ← RNG của policy training
    khởi tạo history, visits và snapshot Q
    với episode từ 1 đến E
        state ← reset, chỉ seed env lúc bắt đầu lượt học
        khởi tạo bộ đếm episode
        lặp
            action ← choose_action(q, state, epsilon, rng)
            next_state, reward, terminated, truncated ← step(env, action)
            old ← q[state, action]
            nếu terminated hoặc (truncated và không config.bootstrap_on_timeout)
                target ← reward
            ngược lại
                target ← reward + gamma × max(q[next_state, :])
            q[state, action] ← old + alpha × (target − old)
            tăng visits[state, action], cộng reward và tăng steps
            nếu terminated hoặc truncated
                thoát vòng step
            state ← next_state
        ghi history với epsilon vừa sử dụng
        ghi diagnostics nếu đến mốc
        epsilon ← next_epsilon(epsilon, decay, floor)
    trả TrainingResult
```

<a id="T03-6"></a>

### 08.6. T03.6 — Terminal & Truncation Handling

`train_q_learning` → **D06** · F06 · N07 · [TC18–20](#TC18)

**Trạng thái trước cập nhật** — Fixture goal, hole, timeout và hai cờ cùng bật.

**Phép cập nhật và thứ tự ghi** — Khi terminated chỉ dùng r dù hàng kế tiếp có số lớn. Khi chỉ timeout dùng max hàng kế tiếp theo đề xuất rồi kết thúc.

**Kiểm chứng Q-learning** — V05 ghi target thực tế cho cả bốn trường hợp.

**Sai lệch** — Dùng done để xóa bootstrap mọi timeout. Tách điều kiện dừng vòng lặp và điều kiện tính target.

<a id="T03-7"></a>

### 08.7. T03.7 — Convergence Diagnostics

`train_q_learning` → **D08** · F06 · N07 · [TC25](#TC25)

Đọc đồng thời độ lớn cập nhật, độ phủ và reward theo mốc. Nếu agent chưa từng tới đích và Q vẫn toàn 0, sai số nhỏ chưa đủ để kết luận hội tụ.

**Trạng thái trước cập nhật** — Snapshot Q tại hai mốc và visits.

**Phép cập nhật và thứ tự ghi** — Tính max trị tuyệt đối của hiệu hai bảng và số cặp đã thăm. Đọc đồng thời số cập nhật và tỉ lệ thắng trong cửa sổ cuối.

**Kiểm chứng Q-learning** — N07 có bảng theo mốc và nhận xét trên từng seed minh họa. N15 tổng hợp theo [ba mục tiêu](#evidence-b1).

**Sai lệch** — Delta luôn bằng 0 vì snapshot là tham chiếu. Sao chép mảng khi lưu mốc, test bằng một thay đổi biết trước.

<a id="T03-8"></a>

### 08.8. T03.8 — Off-policy Interpretation & C01

`D05` → **Giải thích off-policy** · F12 · MD07 · [TC10–13](#TC10)

**Trạng thái trước cập nhật** — Trace đã kiểm tra và kết quả training.

**Luận điểm và bằng chứng** — Giải thích vì sao reward bằng 0 vẫn làm Q tăng khi max Q kế tiếp dương. Đối chiếu trường hợp khám phá với bước kết thúc chỉ còn reward.

**Nghiệm thu** — MD07 gồm công thức, phép thay số và lý do off-policy.

**Sai lệch** — Mô tả max là giá trị tối ưu thật của môi trường. Ghi rõ max là ước lượng hiện tại trong Q-table.

[Trở về mục lục](#muc-luc)

<a id="sec-09"></a>

## 09. M04 · Lạc · SARSA

Target = r nếu terminated, ngược lại r + γ Q[s′,a′]. Lấy mẫu a′ trước khi ghi Q. Nếu episode tiếp tục, chuyển đúng a′ sang bước sau.

| Phạm vi | Đặc tả |
|---|---|
| Đọc trước | [S01 tr. 2–3, S02 tr. 19, 22, 24–25](#refs) và [hợp đồng dùng chung](#sec-04) |
| Phụ thuộc | H03 từ Viên |
| Bàn giao | H04 → Thường |
| Cell tự viết | N08–N09 gồm C02 |
| Effort | 4 |

- F07 · `src/algorithms/sarsa.py` · `__tests__/test_sarsa.py`
- F12 · `notebook/lab2_frozenlake.ipynb` · `__tests__/test_notebook.py` (chỉ phần cá nhân)

<a id="T04-1"></a>

### 09.1. T04.1 — On-policy Control

`train_sarsa` · F07 · N08 · [TC14–15](#TC14)

SARSA đánh giá chính policy đang tạo trải nghiệm. Bộ $(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})$ chứa action kế tiếp do ε-greedy lấy mẫu. Khi terminated, reward đã xác định target và không cần lấy mẫu thêm.

<a id="T04-2"></a>

### 09.2. T04.2 — On-policy TD Target

`train_sarsa` → **D05** · F07 · N08 · [TC14–15](#TC14)

Khi còn bootstrap, $Y_t=r+\gamma Q(s^{\prime},a^{\prime})$ và $Q(s,a)\leftarrow Q(s,a)+\alpha(Y_t-Q(s,a))$.

Với V04, chọn chỉ số 1 cho target $0.9\times0.2=0.18$, sai số $-0.02$ và Q mới $0.19$. Khôi phục Q ban đầu rồi chọn chỉ số 2 cho Q mới $0.46$. Đây là phép đối chiếu trực tiếp với [T03.4](#T03-4).

**Sự kiện đầu vào** — Hàng Q kế tiếp và a′ đã chọn.

**Chuyển trạng thái và vòng đời action** — Lấy đúng Q[s′,a′] trước khi cập nhật ô hiện tại. Thử a′ thấp hơn cực đại và a′ bằng cực đại trên hai bản Q độc lập.

**Bằng chứng on-policy** — V04 cho hai Q mới 0.19 và 0.46.

**Sai lệch** — Vô tình dùng np.max ở cả hai trainer. Dùng hàng có bốn giá trị khác nhau và ép a′ bằng 1.

<a id="T04-3"></a>

### 09.3. T04.3 — State-Action Transition Lifecycle

`train_sarsa` → **Action đầu** · F07 · N08 · [TC17](#TC17)

Sau reset, lấy action đầu tại state mới. Sau mỗi `step`, giữ lại reward, state kế tiếp và hai cờ kết thúc. Nếu cần bootstrap, chọn action kế tiếp từ bảng Q trước phép ghi. Khi vòng lặp tiếp tục, chuyển cả state và action sang lần lặp sau.

**Sự kiện đầu vào** — Q chưa đổi sau reset và ε hiện tại.

**Chuyển trạng thái và vòng đời action** — Chọn action đầu từ state vừa reset đúng một lần. Ghi state và action thực hiện đầu tiên để so với chuỗi RNG cố định.

**Bằng chứng on-policy** — N08 mô tả vai trò của từng phần tử S, A, R, S′, A′.

**Sai lệch** — Dùng action còn sót từ episode trước. Khởi tạo action bên trong mỗi episode sau reset.

<a id="T04-4"></a>

### 09.4. T04.4 — Next-action Selection & Reuse

`train_sarsa` → **Trace** · F07 · N09 · [TC16](#TC16)

Ví dụ RNG lần lượt trả 3, 1, 2. Nếu bước đầu thực hiện action 3 và dùng action 1 để tính target, bước thứ hai phải thực hiện 1. Quan sát 2 ở lần `step` thứ hai cho thấy trainer đã lấy mẫu thừa.

**Sự kiện đầu vào** — Môi trường giả ghi lại các lệnh step.

**Chuyển trạng thái và vòng đời action** — Bắt cặp a′ của transition t với action được thực thi ở t+1. Tạo hai lựa chọn liên tiếp khác nhau để phát hiện việc bốc lại action.

**Bằng chứng on-policy** — H04 chứng minh a′ và action ở bước sau trùng nhau.

**Sai lệch** — Chọn action lần thứ hai ở đầu vòng lặp. Dùng phép gán s, a ← s′, a′ khi tiếp tục.

<a id="T04-5"></a>

### 09.5. T04.5 — Training Algorithm

`train_sarsa` → **D09** · F07 · N09 · [TC25](#TC25)

**Sự kiện đầu vào** — Cấu hình chung và history theo RunKey.

**Chuyển trạng thái và vòng đời action** — Giữ cùng lịch ε với Viên và kiểm tra cùng ngân sách episode. Đối chiếu tỉ lệ thắng, số bước và phân bố kết cục trong các mốc.

**Bằng chứng on-policy** — N09 hiển thị Q cuối, history và diễn giải riêng.

**Sai lệch** — So kết quả ở hai decay khác nhau rồi gán cho thuật toán. Lọc theo cặp decay và seed trước khi so.

#### Mã giả vòng học SARSA

```text
train_sarsa(env, config, seeds)
    q ← init_q(S, A)
    epsilon ← config.epsilon_start
    rng ← RNG của policy training
    khởi tạo history, visits và snapshot Q
    với episode từ 1 đến E
        state ← reset, chỉ seed env lúc bắt đầu lượt học
        action ← choose_action(q, state, epsilon, rng)
        khởi tạo bộ đếm episode
        lặp
            next_state, reward, terminated, truncated ← step(env, action)
            old ← q[state, action]
            nếu terminated hoặc (truncated và không config.bootstrap_on_timeout)
                next_action ← None
                target ← reward
            ngược lại
                next_action ← choose_action(q, next_state, epsilon, rng)
                target ← reward + gamma × q[next_state, next_action]
            q[state, action] ← old + alpha × (target − old)
            tăng visits[state, action], cộng reward và tăng steps
            nếu terminated hoặc truncated
                thoát vòng step
            state, action ← next_state, next_action
        ghi history với epsilon vừa sử dụng
        ghi diagnostics nếu đến mốc
        epsilon ← next_epsilon(epsilon, decay, floor)
    trả TrainingResult
```

<a id="T04-6"></a>

### 09.6. T04.6 — Terminal & Truncation Handling

`train_sarsa` → **D06** · F07 · N09 · [TC18–20](#TC18)

**Sự kiện đầu vào** — Cờ step và bộ đếm số lần lấy mẫu.

**Chuyển trạng thái và vòng đời action** — Khi terminated bỏ hoàn toàn bước chọn a′. Chỉ khi timeout thuần và bootstrap được duyệt mới chọn a′ để tính target rồi dừng.

**Bằng chứng on-policy** — Trace mô tả cả số action chọn và số step thật.

**Sai lệch** — Thực hiện thêm một step sau giới hạn. Kiểm tra cờ dừng trước khi chuyển cặp state và action.

#### Đối chiếu vòng đời action

| Trường hợp với T bước | Số lần chọn action của SARSA | Số lần step |
|---|---:|---:|
| Kết thúc tự nhiên | T | T |
| Chỉ timeout và vẫn bootstrap | T + 1 | T |
| Cả hai cờ bật | T | T |

Kiểm tra số lần gọi hàm chọn action, không đếm số lần rút số ngẫu nhiên trong hàm.
Khi state lặp lại do trượt, việc chọn a′ trước khi cập nhật Q có thể cho kết quả khác với chọn sau khi cập nhật. Ghi lại hàng Q trước phép ghi để giải thích khác biệt.

<a id="T04-7"></a>

### 09.7. T04.7 — Behavioral Analysis & C02

`D05` → **Hai phép tính** · F12 · MD09 · [TC14–16](#TC14)

**Sự kiện đầu vào** — Một transition và hai target từ N06, N08.

**Luận điểm và bằng chứng** — Viết hiệu hai target bằng γ nhân hiệu giữa max Q và Q của a′. Giải thích khi hòa điểm hai hành động khác nhau vẫn có thể cho cùng target.

**Nghiệm thu** — MD09 nêu hệ quả đối với chiến lược học và ví dụ số.

**Sai lệch** — Suy ra SARSA luôn có Q thấp hơn trên mọi lần chạy. Giới hạn phép so sánh cho cùng Q, cùng transition và cùng α.

[Trở về mục lục](#muc-luc)

<a id="sec-10"></a>

## 10. M05 · Thường · Evaluation, Comparison & Integration

Thường nhận một lần từ Lạc. Kiểm tra H04, xây dựng runner và thực hiện so sánh chính thức. Giữ nguyên nội dung N00–N09 đã nghiệm thu.

| Phạm vi | Đặc tả |
|---|---|
| Đọc trước | [S01 tr. 1–4, S02 tr. 23–25, E04](#refs) và [hợp đồng dùng chung](#sec-04) |
| Phụ thuộc | H04 từ Lạc |
| Bàn giao | FINAL → nghiệm thu |
| Cell tự viết | N10–N15 gồm C04 và C05 |
| Effort | 5.5 |

- F08 · `src/evaluation/evaluate.py` · `__tests__/test_evaluation.py`
- F09 · `src/experiments/comparison.py` · `__tests__/test_comparison.py`
- F10 · `src/experiments/results.py` · `__tests__/test_results.py`
- F11 · `src/visualization/learning_curves.py` · `__tests__/test_visualization.py`
- F12 · `notebook/lab2_frozenlake.ipynb` · `__tests__/test_notebook.py` (chỉ phần cá nhân)

<a id="T05-1"></a>

### 10.1. T05.1 — Integration Readiness

`run_comparison` · F09 · N10 · [TC25](#TC25)

Thường kiểm tra đường đi từ cấu hình đến notebook theo mục 03. Dùng một lượt ngắn cho mỗi thuật toán để xác nhận runner nhận cùng kiểu kết quả. Nếu một trainer cần nhánh chuyển đổi riêng trong notebook, đối chiếu lại D09 trước khi mở lưới thực nghiệm.

**Điều kiện mở mốc** — H04 có đủ F01–F07. Kiểm tra từng trainer trước khi nối F08.

**Kiểm tra tích hợp** — Chạy riêng từng trainer trên cùng cấu hình ngắn. Kiểm tra schema D09, số episode, khóa và tính độc lập của hai bảng Q. Sau T05.2, chạy thử một lượt có cả evaluation.

**Sản phẩm nghiệm thu** — Báo cáo smoke test có cả hai algorithm và đủ cờ kết thúc từ fixture.

**Sai lệch** — Chạy được riêng lẻ nhưng tên khóa không khớp. Sửa tại nơi tạo dữ liệu sau khi bên nhận đồng ý.

<a id="T05-2"></a>

### 10.2. T05.2 — Greedy Evaluation Runner

`evaluate_greedy` → **D06** · F08 · N10 · [TC21–23](#TC21)

Giữ Q cố định suốt rollout. Chụp Q trước lượt đầu và so lại sau lượt cuối. Khi ε = 0, các action đồng hạng vẫn có thể được chọn ngẫu nhiên theo [T02.4](#T02-4). Ghi riêng số lần về đích, rơi hố và hết thời gian.

**Điều kiện runtime** — Một Q cuối cùng với lịch đánh giá cố định.

**Hành vi của hệ thống** — Gọi choose_action với ε bằng 0, tích lũy reward và steps đến khi một cờ dừng bật. Ghi riêng outcome, so snapshot Q trước và sau rồi trả danh sách EpisodeResult.

**Kết quả quan sát** — N10 có ba trace đích, hố và hết thời gian.

**Sai lệch** — Policy vô tình cập nhật Q hoặc dùng lại env training. Truy vết mọi vị trí ghi Q và tạo lại env đánh giá trước khi đo.

#### Mã giả cho Evaluation Runner

```text
evaluate_greedy(env, q, seeds)
    kiểm tra shape của q và độ dài hai lịch seed
    rows ← danh sách rỗng
    với mỗi cặp (env_seed, policy_seed) theo thứ tự đã chốt
        state ← reset(env, env_seed)
        rng ← tạo RNG từ policy_seed
        total ← 0
        steps ← 0
        lặp
            action ← choose_action(q, state, 0, rng)
            next_state, reward, terminated, truncated ← step(env, action)
            total ← total + reward
            steps ← steps + 1
            nếu terminated hoặc truncated
                outcome ← phân loại theo D06
                thêm EpisodeResult vào rows
                thoát vòng step
            state ← next_state
    trả rows
```

**Ví dụ phân loại ở bước giới hạn**

| Reward | Terminated | Truncated | Outcome |
|---:|---|---|---|
| 1 | Có | Không | goal |
| 0 | Có | Không | hole |
| 1 | Có | Có | goal |
| 0 | Có | Có | hole |
| 0 | Không | Có | timeout |
| 0 | Không | Không | Tiếp tục, chưa ghi EpisodeResult |

Với reward mặc định, reward 1 khi chưa terminated là dấu hiệu cần kiểm tra lại wrapper. Không suy outcome chỉ bằng tổng reward.

<a id="T05-3"></a>

### 10.3. T05.3 — Experiment Orchestration

`run_comparison, read_manifest, load_runs` → **D13** · F09, F10 · N10 · [TC28–29,31](#TC28)

Khóa lưới $2\times2\times5=20$ RunKey trước khi chạy. Một lần chạy lại cùng khóa không được tính như seed thứ sáu. Khi thiếu lượt, ghi khóa thiếu và giữ nguyên dữ liệu của các lượt hợp lệ để kiểm tra.

**Điều kiện mở mốc** — Lưới tham số đã duyệt và danh sách seed.

**Kiểm tra tích hợp** — Liệt kê RunKey dự kiến trước khi chạy và đánh dấu trạng thái từng lượt. So sánh tập khóa thật với tập kỳ vọng, kiểm tra metadata rồi mới tổng hợp.

**Sản phẩm nghiệm thu** — D13 truy được kết quả từng seed và phase.

**Sai lệch** — Đủ 20 dòng nhưng một khóa trùng, một khóa thiếu. Kiểm tra cả tính duy nhất và hiệu hai tập khóa.

#### Mã giả điều phối một lượt

```text
run_one(key, config)
    kiểm tra key thuộc lưới đã duyệt
    schedule ← build_seed_schedule(key.base_seed, config.evaluation_episodes)
    local_config ← bản cấu hình chỉ có decay và base_seed của key
    trainer ← hàm ứng với key.algorithm
    train_env ← make_env(local_config)
    thử
        trained ← trainer(train_env, local_config, schedule)
    cuối cùng
        đóng train_env
    kiểm tra D09 và khóa trả về
    eval_env ← make_env(local_config)
    thử
        episodes ← evaluate_greedy(eval_env, trained.q_table, schedule)
    cuối cùng
        đóng eval_env
    ghép từng EpisodeResult với key và seed tương ứng thành D10
    kiểm tra đủ episode và tính bất biến của Q
    ghi kết quả theo key
    xác nhận khóa sau kiểm tra nội bộ, giữ phiên partial cho đến khi đủ lưới
```

#### Ví dụ kiểm tra chuỗi dữ liệu

Với R01, xác nhận lần lượt các điểm sau trước khi nhân rộng.

1. F03 trả metadata cho 4×4. F01 tạo lịch D02 từ seed gốc 0.
2. F04 trả ε đầu bằng 1, sau episode đầu giảm còn 0.999.
3. F06 trả history mang đúng nhãn q_learning và đủ số dòng theo chế độ đang chạy.
4. F08 chạy trên Q đã đóng băng. F09 ghép kết cục theo đúng lịch seed.
5. M05 kiểm tra hình từ history và bảng đánh giá từ evaluation. Hai nguồn có mẫu số khác nhau.

Khi kiểm tra R02, thay M03 bằng M04 và giữ cùng các biến kiểm soát. Không yêu cầu quỹ đạo của hai thuật toán phải trùng nhau.

<a id="T05-4"></a>

### 10.4. T05.4 — Evaluation Methodology

`load_evaluation` · F08, F10 · N10 · [TC21–23,29](#TC21)

F08 trả các rollout cho F09. Thường kiểm tra cấu hình, ngân sách evaluation và Q đã đóng băng trước khi nhận dữ liệu. Với mỗi RunKey, tính tỷ lệ thành công bằng số lượt về đích chia cho tổng số lượt đánh giá. Tỷ lệ phải tính cả timeout trong mẫu số.

Nếu thiếu episode hoặc điều kiện đánh giá khác nhau, đánh dấu cặp chưa đủ dữ liệu. Giữ kết quả train và greedy evaluation ở hai nhóm riêng.

<a id="T05-5"></a>

### 10.5. T05.5 — Statistical Comparison

`compare_by_seed` · F09, F10 · N10 · [TC28–29](#TC28)

Ghép theo seed và decay. Khi báo cáo theo chiều Q-learning trừ SARSA, dùng $d_i=p_{Q,i}-p_{S,i}$ và $\bar d=\frac{1}{n}\sum_i d_i$. Ví dụ 0.60 và 0.50 cho chênh lệch +10 điểm phần trăm. Ghi rõ chiều trừ trên bảng và giữ từng cặp để người đọc thấy trường hợp đổi dấu.

<a id="T05-6"></a>

### 10.6. T05.6 — Visualization Specification

`plot_learning_curves` · F11 · N11 · [TC30](#TC30)

Hình 1 dùng episode trên trục ngang và trung bình trượt của reward trên trục dọc. Dùng cùng cửa sổ và cùng miền trục cho hai thuật toán. Chú thích ghi decay, số seed và ý nghĩa dải biến thiên.

Đối chiếu điểm đầu, giữa và cuối với D11. Nếu đường bắt đầu ở episode 1 khi W > 1, kiểm tra căn chỉnh cửa sổ. Áp dụng cùng quy ước cho hình 2.

<a id="T05-7"></a>

### 10.7. T05.7 — Epsilon Decay Experiment

`plot_decay_comparison` · F11 · N12 · [TC30](#TC30)

Giữ thuật toán và seed cố định, thay duy nhất decay rồi đối chiếu ε thực tế, độ phủ, đường học và kết quả greedy. Kiểm tra các cặp bằng D13 trước khi tổng hợp. Nếu α cũng khác, loại cặp khỏi phép so sánh và ghi khóa cần chạy lại.

Hình 2 gồm hai ô, mỗi thuật toán một ô. Phân biệt dữ liệu thực nghiệm tại N12 với dự đoán từ lịch ε ở N05.

<a id="T05-8"></a>

### 10.8. T05.8 — Risk Analysis & C04

`D10 và D12` → **Ba kết cục** · F12 · MD13 · [TC21–23](#TC21)

Với 100 lượt giả định gồm 60 lần về đích, 25 lần rơi hố và 15 lần hết giờ, tỷ lệ thất bại là 40% nhưng tỷ lệ rơi hố chỉ là 25%. C04 phải nêu rõ kết cục nào được dùng để đo rủi ro.

**Điều kiện runtime** — Bảng N10 và thống kê training theo seed.

**Luận điểm và bằng chứng** — Đối chiếu xác suất rơi hố ở cùng decay trước khi so thời gian. Kiểm tra liệu tỉ lệ timeout tăng có giải thích mức giảm rơi hố hay không.

**Nghiệm thu** — MD13 dẫn chứng từng nhóm kết cục và nêu điều kiện giới hạn.

**Sai lệch** — Kết luận an toàn chỉ từ số lần thắng. Bổ sung phân bố ba kết cục và tách hiệu ứng trượt khỏi khám phá.

<a id="T05-9"></a>

### 10.9. T05.9 — Notebook Integration & C05

`D08, D11` → **Ba giả thuyết** · F12 · MD14 · [TC10,14,27](#TC10)

Kiểm tra N10–N12 cùng dùng một manifest. N07 và N09 minh họa từng thuật toán riêng. Chỉ dùng dữ liệu chính thức để kết luận so sánh.

**Điều kiện mở mốc** — Đường học và kết quả test một bước.

**Kiểm tra tích hợp** — Đặt ba giả thuyết độc lập về trượt, khám phá và logic cập nhật. Với mỗi giả thuyết ghi dấu hiệu, kiểm tra, cách khắc phục và giới hạn.

**Sản phẩm nghiệm thu** — MD14 đối chiếu hiện tượng với bằng chứng thật hoặc nêu rõ tình huống giả định.

**Sai lệch** — Chọn kết quả đẹp nhất sau nhiều lần chạy. Công bố đủ seed, nêu lần chạy lỗi và lý do loại.

<a id="T05-10"></a>

### 10.10. T05.10 — Final Acceptance

`Clean run` → **Notebook** · F12 · N00–N15 · [TC31–32](#TC31)

**Điều kiện mở mốc** — N00–N09 đã nhận qua H04 và N10–N15 do Thường hoàn thành.

**Kiểm tra tích hợp** — Đọc N00, kiểm tra nguồn kết quả rồi chạy từ kernel mới theo thứ tự. So bảng, hình, câu trả lời và giới hạn với dữ liệu đầu vào.

**Nghiệm thu** — FINAL có xác nhận từng phần và danh sách điểm còn mở.

**Sai lệch** — Cell phụ thuộc biến do người viết tự tạo ngoài notebook. Xác định cell tạo biến, giao đúng tác giả sửa rồi chạy lại từ đầu.

[Trở về mục lục](#muc-luc)

<a id="sec-11"></a>

## 11. Notebook Design & Cell Ownership

Mỗi người bổ sung một khối liên tiếp trong cùng notebook. Nxx là section, MDxx là Markdown, CODExx là cell thực thi. C01–C05 luôn chỉ câu hỏi trong đề.

| Section | Tác giả | Nội dung | Đầu ra kiểm tra |
|---|---|---|---|
| N00 | Nhật | Introduction & Objectives | Mục tiêu và phân công |
| N01 | Nhật | Runtime & Dependencies | Cấu hình và kernel |
| N02 | Nhật | FrozenLake Environment | Metadata, reset và step |
| N03 | Minh | Q-table Initialization | Q toàn 0 |
| N04 | Minh | ε-greedy Policy | Ví dụ chọn action |
| N05 | Minh | Epsilon Decay & C03 | Hai lịch ε và history mẫu |
| N06 | Viên | Q-learning Theory | Target V03 |
| N07 | Viên | Q-learning Training & C01 | Kết quả riêng và giải thích off-policy |
| N08 | Lạc | SARSA Theory | Target V04 |
| N09 | Lạc | SARSA Training & C02 | Trace và kết quả riêng |
| N10 | Thường | Greedy Evaluation | Bảng greedy từng seed |
| N11 | Thường | Q-learning vs SARSA | Hình 1 |
| N12 | Thường | Epsilon Decay Experiment | Hình 2 |
| N13 | Thường | Risk Analysis & C04 | Goal, hole, timeout |
| N14 | Thường | Diagnostics & C05 | Ba giả thuyết |
| N15 | Thường | Conclusion | Giới hạn và kết luận |

### 11.1. Quy ước notebook chính thức

Theo [quy tắc notebook](../../../../../.agents/rules/NOTEBOOK_HEADER_CONVENTION.md), cell đầu ghi tiêu đề, ngữ cảnh, ngày tạo, cập nhật, tác giả và mục tiêu.
Liệt kê liên kết tương đối đến từng module đã import, cấu hình, tài liệu quản trị và kết quả thực nghiệm được đọc.
Chỉ tạo liên kết đến kết quả khi đường dẫn thật đã được xác nhận.

N00–N09 chạy được trước khi có F08–F11. Đặt import của mỗi phần tại nơi bắt đầu dùng. Không đọc manifest hoặc import module của M05 trong phần của bốn người trước.

N06 và N08 dùng cùng ví dụ số. N07 và N09 tự gọi trainer để minh họa. Từ N10, Thường đọc kết quả thực nghiệm chính thức do F09 tạo theo mục 14.

### 11.2. Thiết kế chi tiết từng section

Các biểu thức dưới đây minh họa cách nối dữ liệu dự kiến. Chúng chưa phải API đã cài đặt.

#### N01 · Kiểm tra điều kiện tái lập

Nhật viết MD01 và CODE01. Tạo config từ F01 theo tham số đã duyệt, ghi phiên bản interpreter và đường dẫn kernel. Kiểm tra cấu hình trước khi gọi factory.

```python
config = ExperimentConfig()
runtime_report = get_runtime_report()
```

- Biến bàn giao — `runtime_report`, `config`.
- Câu hỏi diễn giải — Kernel có dùng đúng môi trường đã khai báo không?
- Khi review — Không suy diễn phiên bản từ tên kernel.

#### N02 · Mô tả FrozenLake

Nhật viết MD02a, CODE02, MD02b. Đầu vào cần có là config đã được kiểm tra.

```python
env = make_env(config)
try:
    metadata = inspect_env(env)
finally:
    env.close()
```

- Biến bàn giao — `metadata`.
- Câu hỏi diễn giải — Vì sao chọn cùng hướng có thể đến ô khác?
- Khi review — Chỉ diễn giải đúng bản đồ và reward đã ghi.

#### N03 · Liên hệ state với hàng Q

Minh viết MD03, CODE03. Đầu vào cần có là metadata từ N02.

```python
demo_q = init_q(metadata.n_states, metadata.n_actions)
display(demo_q.shape, demo_q[14])
```

- Biến bàn giao — `demo_q`.
- Câu hỏi diễn giải — Một phần tử Q[14,2] biểu diễn điều gì?
- Khi review — Chỉ dùng hàng 14 sau khi xác nhận bản đồ 4×4.

#### N04 · Chọn hành động và giảm ε

Minh viết MD04, CODE04. Đầu vào cần có là bảng Q minh họa, RNG tách biệt.

```python
demo_row = [0.1, 0.2, 0.8, 0.3]
demo_q[14] = demo_row
epsilon_2 = next_epsilon(1.0, 0.999, 0.05)
```

- Biến bàn giao — `demo_row`, `epsilon_2`.
- Câu hỏi diễn giải — Nếu ε = 0.2, vì sao xác suất chọn phải có thể bằng 0.85?
- Khi review — Số 0.999 dùng cho ví dụ, không ghi vào cấu hình chạy.

#### N05 · Epsilon Decay & C03

Minh lập bảng ε ở episode đầu, sau lần giảm đầu và mốc chạm sàn của từng decay. Nếu chưa chạm sàn trong ngân sách đã chọn, ghi ε cuối kỳ. MD05 giải thích xác suất chọn action cực đại khi ε = 0.2.

Dùng history mẫu có reward [0, 1, 1, 0] và W = 2 để đối chiếu D11. Đây là dữ liệu kiểm tra, không dùng để kết luận thuật toán nào tốt hơn.

#### N06 · Tính target off-policy

Viên viết MD06, CODE06. Đầu vào cần có là hàng demo_row còn nguyên.

```python
q_target = 0.0 + 0.9 * max(demo_row)
q_example = 0.2 + 0.5 * (q_target - 0.2)
```

- Biến bàn giao — `q_target`, `q_example`.
- Câu hỏi diễn giải — Tại sao target dương dù r = 0?
- Khi review — Phân biệt α và γ minh họa với tham số thực nghiệm.

#### N07 · Training Q-learning & C01

Với thiết kế dataclass, import replace từ dataclasses tại N07. Viên dùng một cấu hình chỉ có một decay, ghi rõ seed và ngân sách. Với từng seed minh họa, tạo lại env và Q. Chọn cùng điều kiện cho hai phần để đối chiếu trace. Kết quả của lần chạy riêng không tính vào 20 RunKey chính thức.

```python
base_seed = config.base_seeds[0]
local_config = replace(config, decays=(config.decays[0],), base_seeds=(base_seed,))
schedule = build_seed_schedule(base_seed, local_config.evaluation_episodes)
env = make_env(local_config)
try:
    q_demo = train_q_learning(env, local_config, schedule)
finally:
    env.close()
display(q_demo.run_key, q_demo.q_table)
```

- MD07 — Đối chiếu target với action đã lấy mẫu và giải thích off-policy.
- Câu hỏi diễn giải — Delta Q thấp có đi cùng mức thăm đủ rộng không?
- Khi review — Ghi seed và decay của từng kết quả minh họa, nêu giới hạn của số lượt đã chạy.

#### N08 · Tính target on-policy

Lạc viết MD08, CODE08. Đầu vào cần có là hàng demo_row và action kế tiếp đã chọn.

```python
next_action = 1
sarsa_target = 0.9 * demo_row[next_action]
sarsa_example = 0.2 + 0.5 * (sarsa_target - 0.2)
```

- Biến bàn giao — `sarsa_target`, `sarsa_example`.
- Câu hỏi diễn giải — Nếu chọn action 2 thì chênh lệch target còn không?
- Khi review — Dùng cùng state, r, Q cũ và α như N06.

#### N09 · Training SARSA & C02

Lạc dùng một cấu hình chỉ có một decay, ghi rõ seed và ngân sách. Với từng seed minh họa, tạo lại env và Q. Chọn cùng điều kiện cho hai phần để đối chiếu trace. Kết quả của lần chạy riêng không tính vào 20 RunKey chính thức.

```python
base_seed = config.base_seeds[0]
local_config = replace(config, decays=(config.decays[0],), base_seeds=(base_seed,))
schedule = build_seed_schedule(base_seed, local_config.evaluation_episodes)
env = make_env(local_config)
try:
    sarsa_demo = train_sarsa(env, local_config, schedule)
finally:
    env.close()
display(sarsa_demo.run_key, sarsa_demo.q_table)
```

- MD09 — Đối chiếu hai target và giải thích vì sao cần giữ a′ cho bước sau.
- Câu hỏi diễn giải — Việc khám phá được phản ánh vào target như thế nào?
- Khi review — Dẫn trace a′ cụ thể, không suy từ hình dạng curve.

#### N10 · So sánh chính sách greedy

Thường đối chiếu [ba mục tiêu](#evidence-b1) từ dữ liệu chính thức. Thường viết MD10 và CODE10. Chỉ định run_path tại đây. Kiểm tra manifest khớp config, runtime và metadata, đủ khóa và đúng phiên trước khi so sánh.

```python
manifest = read_manifest(run_path)
q_runs = load_runs(manifest, "q_learning")
sarsa_runs = load_runs(manifest, "sarsa")
all_runs = [*q_runs, *sarsa_runs]
eval_rows = load_evaluation(manifest)
summary = compare_by_seed(all_runs, eval_rows)
```

- Biến bàn giao — `all_runs`, `eval_rows`, `summary`.
- Câu hỏi diễn giải — Tỉ lệ thắng chênh bao nhiêu điểm phần trăm ở từng decay?
- Khi review — Kiểm tra khóa ghép trước khi lấy trung bình.

#### N11 · Vẽ đường học cùng decay

Thường viết CODE11 và MD11. Dùng lịch sử chính thức từ N10.

```python
series = [summarize(run.history, config.window) for run in all_runs]
figure_1 = plot_learning_curves(series, decay=0.999)
```

- Biến bàn giao — `series`, `figure_1`.
- Câu hỏi diễn giải — Hai đường khác nhau ở giai đoạn nào?
- Khi review — Không ghép history của nhiều seed thành một lượt dài.

#### N12 · Đánh giá tác động của decay

Thường viết CODE12 và MD12. Dùng series và summary.

```python
figure_2 = plot_decay_comparison(series)
display(figure_2, summary)
```

- Biến bàn giao — `figure_2`.
- Câu hỏi diễn giải — Khi đổi decay, training và evaluation có cùng chiều thay đổi không?
- Khi review — Giữ nguyên thuật toán khi so decay.

### 11.3. N13–N14 · Interpretation

- MD13 trả lời C04 bằng ba tỷ lệ tại N10. So cùng decay và seed, giải thích timeout trước khi diễn giải mức an toàn.
- MD14 trả lời C05 theo mục 17.2. Phân biệt lỗi cập nhật, thiếu khám phá và biến thiên do môi trường. Với mỗi giả thuyết, chỉ rõ phép kiểm tra và mức bằng chứng hiện có.

### 11.4. N15 · Kết luận và kiểm tra từ kernel mới

- Thường ghi kết luận riêng cho từng decay và từng phase dựa trên N10–N12.
- Ghi rõ số lượt hợp lệ, cấu hình, giới hạn và trường hợp chưa đủ bằng chứng.
- Khởi động lại kernel, chạy từ N00 đến N15 trong thư mục làm việc đã công bố.
- Kiểm tra thứ tự execution count, lỗi trong outputs, hình trống và liên kết.
- Thử mở bản đã lưu để xác minh người đọc thấy được bảng và hình.
- Nếu phải chạy một cell ngoài thứ tự, ghi cell phát sinh và chuyển về tác giả trước khi nghiệm thu.

### 11.5. Notebook Variable Registry

| Biến | Producer | Kiểu hoặc kích thước | Consumer | Điều kiện sử dụng |
|---|---|---|---|---|
| run_path | N10 · Thường | Path | read_manifest | Chọn phiên đã chạy từ root |
| manifest | N10 | D13 | N10–N15 | Đủ khóa, trạng thái complete |
| config | N01 | ExperimentConfig | N02–N12 | Phân biệt cấu hình chung với local_config của một lượt |
| runtime_report | N01 | RuntimeReport | N01, N15 | So với runtime_versions |
| metadata | N02 | D01 | N03, N10 | So với môi trường đã ghi trong D13 tại N10 |
| demo_q, demo_row | N03–04 | float[S,A], float[A] | N04–N08 | Dữ liệu riêng cho ví dụ |
| epsilon_2 | N04 | float | N04 | Sau một lần giảm |
| q_target, q_example | N06 | float | N07–N09 | Dữ liệu TC10 |
| q_demo, sarsa_demo | N07, N09 | D09 | MD07, MD09 | Chỉ dùng minh họa |
| next_action, sarsa_target, sarsa_example | N08 | int, float, float | MD09 | Dữ liệu TC14–15 |
| q_runs, sarsa_runs | N10 | 10 × D09 mỗi thuật toán | N10 | Đọc cùng D13 |
| all_runs | N10 | 20 × D09 | N10–N11 | RunKey không trùng |
| eval_rows | N10 | 20.000 × D10 | N10, MD13 | 1.000 lượt mỗi khóa |
| summary | N10 | ComparisonSummary | N11–N15 | Tách hai phase |
| series | N11 | 20 × D11 | N11, N12 | 19.501 điểm mỗi chuỗi khi E = 20.000, W = 500 |
| figure_1, figure_2 | N11, N12 | Figure | N13–N15 | Cùng phiên và thang đo |

Kích thước trên áp dụng cho ma trận đầy đủ đang đề xuất. Nếu đổi phiên ở N10, khởi động lại kernel và chạy lại toàn bộ. Không dùng kết quả từ phiên trước để điền phần thiếu.

[Trở về mục lục](#muc-luc)

<a id="sec-12"></a>

## 12. Documentation Governance

[Bảng điều phối](../../../plan_detail/lab/lab2/plan_detail.md) liên kết năm Plan Detail theo thứ tự bàn giao. Đối chiếu hồ sơ với quyết định đã duyệt trước khi bắt đầu từng lượt.

Mỗi bản ghi nhiệm vụ, tiền điều kiện, file được sửa, giao diện, thứ tự làm, test, điều kiện dừng và bên nhận. Trước implementation, từng người lập pre-process theo trạng thái Git lúc đó. Áp dụng header bảy trường và cập nhật thời gian theo quy chuẩn. Mỗi tác giả đối chiếu README phần mình với code sau triển khai.

### 12.1. Danh mục hồ sơ

| Loại | Người viết | Thời điểm | Vị trí dự kiến |
|---|---|---|---|
| Master Plan | Thường | Trước chia task | Tài liệu này |
| Plan Detail | Mỗi thành viên | Sau review Master Plan | docs/plan/plan_detail/lab/lab2/ |
| Pre-process | Người sắp code | Ngay trước phase | Chờ quyết định đường dẫn |
| Hướng dẫn chạy | Thường | Khi đã chạy thành công | src/lab/lab_2/README.md |
| Giải thích API | Người viết module | Khi giao diện ổn định | src/lab/lab_2/src/README.md |
| Hướng dẫn notebook | Thường tổng hợp | Sau clean run | src/lab/lab_2/notebook/README.md |
| Danh mục test | Tác giả test | Sau khi chạy test | src/lab/lab_2/__tests__/README.md |

### 12.2. Quy ước năm hồ sơ cá nhân

| ID | Plan Detail | Pre-process dự kiến | Phạm vi |
|---|---|---|---|
| M01 | [plan_detail_nhat_m01.md](../../../plan_detail/lab/lab2/plan_detail_nhat_m01.md) | pre_process_nhat_m01.md | T01.1–T01.5 |
| M02 | [plan_detail_minh_m02.md](../../../plan_detail/lab/lab2/plan_detail_minh_m02.md) | pre_process_minh_m02.md | T02.1–T02.7 |
| M03 | [plan_detail_vien_m03.md](../../../plan_detail/lab/lab2/plan_detail_vien_m03.md) | pre_process_vien_m03.md | T03.1–T03.8 |
| M04 | [plan_detail_lac_m04.md](../../../plan_detail/lab/lab2/plan_detail_lac_m04.md) | pre_process_lac_m04.md | T04.1–T04.7 |
| M05 | [plan_detail_thuong_m05.md](../../../plan_detail/lab/lab2/plan_detail_thuong_m05.md) | pre_process_thuong_m05.md | T05.1–T05.10 |

### 12.3. Mẫu nội dung theo loại tài liệu

Các mẫu là danh mục thông tin cho người viết. Chỉ mở hồ sơ khi phát sinh nhu cầu tương ứng.

#### Mẫu 1 · Plan Detail

Người nhận việc phải xác định được mình thay đổi file nào và người nào cần kết quả.

- Mã thành viên và nhiệm vụ
- Yêu cầu PDF và cell phụ trách
- Phiên bản Master Plan làm căn cứ
- Bằng chứng về source hiện tại
- Phạm vi file và người review
- Mốc nhận duy nhất theo mục 05, hoặc thiết kế đã duyệt nếu là M01
- API và kiểu dữ liệu liên quan
- Công thức hoặc quy tắc xử lý
- Thứ tự thực hiện
- Trường hợp bất thường
- Chi phí tính toán
- Test và kết quả mong đợi
- Tiêu chí nghiệm thu
- Bên nhận và mốc bàn giao
- Quyết định chờ chốt

#### Mẫu 2 · Pre-process

Ghi lại hiện trạng thật ngay trước khi tác giả sửa file.

- Thời điểm, branch và HEAD
- Working tree và thay đổi của người khác
- Rule đã đọc
- Plan Detail được duyệt
- Dependency thực tế
- File được phép tạo hoặc sửa
- File cần bảo vệ
- Phép kiểm tra dự kiến
- Điều kiện dừng
- Cách phục hồi
- Xác nhận của người quyết định

#### Mẫu 3 · Quyết định kiến trúc

Dùng khi thay đổi giao diện, cách bootstrap hoặc quy tắc đánh giá.

- Câu hỏi
- Bối cảnh kỹ thuật
- Các phương án
- Hệ quả với phép so sánh
- Quyết định và người duyệt
- Bên sản xuất và bên nhận bị ảnh hưởng
- Dữ liệu cần chạy lại
- Ngày có hiệu lực

#### Mẫu 4 · Báo lỗi

Mỗi lỗi phải có một trường hợp tái hiện đủ nhỏ để người khác kiểm tra.

- Mã lỗi và người phụ trách
- RunKey hoặc cell
- Thao tác tái hiện
- Kết quả mong đợi
- Quan sát thực tế
- Điểm khác đầu tiên
- Nguyên nhân đã kiểm chứng
- Phạm vi ảnh hưởng
- Cách khắc phục
- Regression test
- Trạng thái

#### Mẫu 5 · Bàn giao

Gửi cùng ví dụ chạy được, không chỉ đường dẫn file.

- Mốc H và người nhận
- Branch và HEAD
- Working tree
- API và cấu hình
- Ví dụ đầu vào
- Kết quả thực tế
- Lệnh kiểm tra và test pass hoặc fail
- Giới hạn
- Vấn đề chờ người quyết định
- Lệnh tiếp tục
- Xác nhận bên nhận

#### Mẫu 6 · Phiếu thí nghiệm

Mỗi phiên chính thức cần truy được dữ liệu đã dùng khi người đọc mở notebook.

- Mục tiêu
- Các biến được giữ cố định
- Các biến thay đổi
- Mã phiên và phiên bản code
- Seed và phiên bản thư viện
- Kích thước mẫu
- Tệp kết quả
- Bảng tổng hợp
- Run lỗi hoặc bị loại
- Kết luận và giới hạn

### 12.4. Vòng đời tài liệu

| Mốc | Người chịu trách nhiệm | Điều kiện chuyển trạng thái | Khi có thay đổi |
|---|---|---|---|
| DRAFT → IN_REVIEW | Tác giả | Có phạm vi, nguồn, file, test và câu hỏi mở | Ghi phiên bản, ngày và phần bị ảnh hưởng |
| IN_REVIEW → APPROVED | Thường | Chốt quyết định trong phạm vi, lưu bằng chứng duyệt | Mở review lại phần đổi giao diện |
| APPROVED → IN_PROGRESS | Người thực hiện | Có Plan Detail và pre-process đúng revision | Đối chiếu working tree trước khi sửa |
| IN_PROGRESS → VERIFIED | Người thực hiện và reviewer | Đủ output và test, consumer xác nhận | Bằng chứng cũ mất hiệu lực nếu input đổi |
| VERIFIED → ACCEPTED | Thường và nhóm | Đủ H01–H04, FINAL và bằng chứng kiểm tra theo mục 19 cho bản cuối | Đưa bản cũ về SUPERSEDED khi có phiên thay thế |

Khi giao diện thay đổi, đồng bộ bảng điều phối, hồ sơ bên giao và bên nhận cùng các ca kiểm tra phụ thuộc. Phân biệt duyệt thiết kế với nghiệm thu thực nghiệm.

[Trở về mục lục](#muc-luc)

### 12.5. Document Review & Change Control

Master Plan quản lý giao diện, quyền sở hữu và điều kiện bàn giao. Plan Detail mô tả cách từng thành viên thực hiện nhiệm vụ đã nhận. Pre-process ghi trạng thái thực tế ngay trước giai đoạn triển khai tương ứng.

| Tài liệu | Tác giả cần ghi | Người review đối chiếu |
|---|---|---|
| Master Plan | Quyết định chung, phạm vi, mốc và vấn đề mở | Phân công ở mục 05 và truy vết ở mục 17 |
| Plan Detail | Task ID, file, API, dữ liệu mẫu, lỗi dự kiến và test | Đầu ra có đủ cho người nhận mốc kế tiếp |
| Pre-process | Phiên bản đầu vào, phụ thuộc đã nhận, lệnh kiểm tra và rủi ro | Cấu hình thực tế có khớp bản đã duyệt |
| Notebook | Giải thích, lời gọi, output và giới hạn | Tái lập được kết quả và nhận diện đúng tác giả |

#### Worked Example — SARSA Handoff

Lạc dẫn [T04.4](#T04-4) trong Plan Detail và mô tả trace của hai bước liên tiếp. Trước khi triển khai, pre-process ghi phiên bản policy trong bản nhận từ Viên và trạng thái H03. Khi có kết quả, N09 đối chiếu action dùng trong target với action thực thi. TC16 kiểm tra chính quan hệ này.

Nếu thay đổi cách chọn action, người đề xuất ghi hành vi cũ, hành vi mới, lý do và các mốc chịu ảnh hưởng. Thường đối chiếu mục 03 và 04, trình duyệt thay đổi rồi mới đồng bộ tài liệu cá nhân. Giữ kết quả trước thay đổi gắn với phiên bản đã sinh ra chúng.

#### Ownership Across Notebook Cells

Nhật mở notebook ở N00. Mỗi tác giả kiểm tra khối vừa thêm từ kernel mới trước khi chuyển. Thường nhận bản N00–N09 qua H04, thêm N10–N15 và xác minh toàn bài.

<a id="sec-13"></a>

## 13. Git & Integration

- Trước khi làm, ghi branch, HEAD, trạng thái working tree và phạm vi file. Chốt nhánh đích với Thường trước khi tích hợp.
- Chỉ bắt đầu từ phiên bản tích lũy đã nhận theo mục 05. Chuyển source, test, notebook và tài liệu cùng lần.
- Khi trùng cell hoặc thay đổi schema, dừng ghép và cùng tác giả đối chiếu. Không tự động chọn cả file của một phía.
- Mỗi bàn giao ghi revision, thay đổi chưa commit, test đã chạy và kết quả, vấn đề còn mở, lệnh tiếp tục. Commit, push và merge là các thao tác riêng cần có phê duyệt tương ứng.

### 13.1. Trình tự tích hợp

| Người đang làm | Điểm bắt đầu | Kiểm tra trước khi chuyển |
|---|---|---|
| Nhật | Thiết kế đã duyệt | F01–F03 và notebook đến N02 |
| Minh | H01 | F04–F05 và notebook đến N05 |
| Viên | H02 | F06 và notebook đến N07 |
| Lạc | H03 | F07 và notebook đến N09 |
| Thường | H04 | F08–F11, F12 đến N15, kết quả và hướng dẫn chạy |

### 13.2. Phiên sửa notebook

Chỉ một người giữ quyền chỉnh sửa trong mỗi lượt. Kiểm tra diff của các cell cũ sau khi lưu. Tách thay đổi output do chạy lại khỏi thay đổi nội dung. Khi người nhận xác nhận được phiên bản, kết thúc lượt trước.

### 13.3. Xử lý bất đồng phiên bản

Nếu hai người cùng thêm section trên bản cũ, xác định bản đã nghiệm thu gần nhất.
Tách phần cell do từng tác giả phụ trách, kiểm tra dependency rồi ghép lại tuần tự sau khi thống nhất.
Lưu bằng chứng về output cũ trước khi chạy lại nếu cần so sánh.
Không mang kết quả từ phiên cũ sang phiên có sơ đồ dữ liệu mới mà chưa kiểm tra tương thích.

### 13.4. Kiểm tra trước khi đề nghị tích hợp

```sh
git status --short --branch
git diff --stat
git diff --check
git diff --cached --stat
```

Kiểm tra riêng file untracked vì diff mặc định không bao gồm chúng.
Đối chiếu file thay đổi với pre-process của thành viên. Tách thay đổi không thuộc bài khỏi danh sách đề nghị tích hợp.

### 13.5. Quy trình Git theo phạm vi sở hữu

| Thời điểm | Thao tác | Tiêu chí review |
|---|---|---|
| Nhận việc | Ghi nhánh gốc, HEAD và file chưa commit, đối chiếu F01–F12 | Nhóm xác nhận nhánh đích, tên branch và người ghép |
| Phát triển | Tách thay đổi theo nhiệm vụ và test liên quan | File ngoài quyền sở hữu có xác nhận của owner |
| Bàn giao | Ghi phạm vi diff, TC đã chạy, kết quả, phiên bản H và lỗi còn mở | Reviewer chạy lại ví dụ trên revision được bàn giao |
| Tích hợp | Kiểm tra thay đổi của người hiện tại trên toàn bộ phiên bản tích lũy | Kiểm tra lại các test ở mục 15 theo phần bị tác động |
| Sau tích hợp | Ghi HEAD mới, chạy lại kiểm tra phụ thuộc và đối chiếu output | Trả kết quả cho bên giao, ghi rõ trạng thái từng gate |

Nếu nhánh đích thay đổi khi đang làm, so sánh các file dùng chung trước khi đồng bộ. Khi phát hiện xung đột schema, dừng ở giao diện đầu tiên bị lệch. Tác giả và consumer thống nhất cách chuyển đổi trước khi ghép tiếp. Không tự động rebase, reset hoặc ghi đè output chưa được bàn giao.

[Trở về mục lục](#muc-luc)

<a id="sec-14"></a>

## 14. Experimental Protocol & Reproducibility
Thường thực hiện phần này sau H04. Kết quả minh họa của M03 và M04 không thay thế bất kỳ lượt nào trong ma trận.

| Tham số | Phương án chờ duyệt |
|---|---|
| Môi trường | FrozenLake-v1 4×4, is_slippery=True, reward mặc định |
| Học | α = 0.1, γ = 0.99, ε bắt đầu 1 theo đề, sàn 0.05 |
| Decay nhân sau mỗi episode | 0.999 và 0.9999 |
| Seed gốc | 0, 1, 2, 3, 4 |
| Mỗi lượt | 20.000 episode training, 1.000 episode greedy evaluation |
| Thống kê | Cửa sổ 500 episode, lấy mốc Q mỗi 1.000 episode |

Hai thuật toán × hai decay × năm seed tạo 20 lượt độc lập về Q, tổng 400.000 episode học và 20.000 episode đánh giá. Ghi cấu hình thực tế, phiên bản, giới hạn bước và seed từng luồng. So sánh theo cặp cùng seed gốc. Tách seed đánh giá khỏi training và dùng cùng lịch đánh giá giữa các phương án.

**Hình 1** đặt hai đường học cùng trục ở decay 0.999. **Hình 2** chia hai ô theo thuật toán, mỗi ô chồng hai decay. Trục x bắt đầu từ episode 500, trục y là tỉ lệ thắng từ 0 đến 1. Chú thích dải ±1 độ lệch chuẩn giữa năm seed. Báo cáo riêng bảng greedy theo từng seed và trung bình nhóm.

Decay 0.999 chạm sàn sau khoảng 2.995 lần giảm. Với 0.9999, ε còn khoảng 0.135 sau 20.000 lần. Mức khám phá cuối kỳ khác nhau nên đọc cả hai hình cùng bảng greedy. Đánh giá rủi ro qua tỉ lệ rơi hố, đến đích và timeout. Phân biệt trượt do môi trường với chọn ngẫu nhiên do ε.

### 14.1. Tách các lượt chạy

| Chế độ | Dữ liệu | Mục đích | Có dùng trong kết luận? |
|---|---|---|---|
| Ví dụ một bước | Q và transition dựng tay | Kiểm tra công thức | Chỉ giải thích |
| Smoke test | Ít episode, seed riêng | Phát hiện lỗi kết nối | Không |
| Training chính thức | Đúng lưới đã duyệt | Học Q và ghi lịch sử | Có, nhãn training |
| Greedy evaluation | Q cuối, seed đánh giá riêng | Đo chính sách | Có, nhãn evaluation |

### 14.2. Sổ lượt chạy dự kiến

Mã R chỉ để tra cứu trong báo cáo. Khi ghép dữ liệu dùng RunKey. Mỗi cặp cùng decay và seed dùng lịch đánh giá tương ứng.

| Mã | Thuật toán | Decay | Seed gốc | Cặp so thuật toán | Trạng thái |
|---|---|---:|---:|---|---|
| R01 | q_learning | 0.999 | 0 | R02 | NOT_RUN |
| R02 | sarsa | 0.999 | 0 | R01 | NOT_RUN |
| R03 | q_learning | 0.999 | 1 | R04 | NOT_RUN |
| R04 | sarsa | 0.999 | 1 | R03 | NOT_RUN |
| R05 | q_learning | 0.999 | 2 | R06 | NOT_RUN |
| R06 | sarsa | 0.999 | 2 | R05 | NOT_RUN |
| R07 | q_learning | 0.999 | 3 | R08 | NOT_RUN |
| R08 | sarsa | 0.999 | 3 | R07 | NOT_RUN |
| R09 | q_learning | 0.999 | 4 | R10 | NOT_RUN |
| R10 | sarsa | 0.999 | 4 | R09 | NOT_RUN |
| R11 | q_learning | 0.9999 | 0 | R12 | NOT_RUN |
| R12 | sarsa | 0.9999 | 0 | R11 | NOT_RUN |
| R13 | q_learning | 0.9999 | 1 | R14 | NOT_RUN |
| R14 | sarsa | 0.9999 | 1 | R13 | NOT_RUN |
| R15 | q_learning | 0.9999 | 2 | R16 | NOT_RUN |
| R16 | sarsa | 0.9999 | 2 | R15 | NOT_RUN |
| R17 | q_learning | 0.9999 | 3 | R18 | NOT_RUN |
| R18 | sarsa | 0.9999 | 3 | R17 | NOT_RUN |
| R19 | q_learning | 0.9999 | 4 | R20 | NOT_RUN |
| R20 | sarsa | 0.9999 | 4 | R19 | NOT_RUN |

Ví dụ R01 so với R02 để xem hiệu ứng thuật toán. R01 so với R11 để xem hiệu ứng decay với Q-learning.
Không dùng R01 so với R12 để kết luận riêng về decay vì cả hai yếu tố cùng thay đổi.

### 14.3. Các phép đo

#### K01 · Tỉ lệ thắng

- Cách tính — Tổng số episode goal chia cho số episode hợp lệ trong nhóm.
- Cách đọc — Đối chiếu với trung bình reward không chiết khấu khi reward mặc định.
- Giới hạn — Nếu hai giá trị khác nhau, kiểm tra reward và bước terminal.

#### K02 · Tỉ lệ rơi hố

- Cách tính — Số episode hole chia cho tổng episode.
- Cách đọc — Đọc cùng timeout và số bước trung bình.
- Giới hạn — Một policy đứng yên có thể ít rơi hố nhưng không tới đích.

#### K03 · Tỉ lệ hết giờ

- Cách tính — Số episode truncated mà không terminated chia cho tổng.
- Cách đọc — Tách bước đạt goal đúng giới hạn khỏi timeout.
- Giới hạn — Đếm cả hai cờ như hai kết cục làm sai tổng.

#### K04 · Độ dài episode

- Cách tính — Tổng steps chia cho số episode.
- Cách đọc — Tách thêm nhóm thắng nếu muốn so chiều dài đường đi thành công.
- Giới hạn — Không có lượt thắng thì trung bình nhóm thắng chưa xác định.

#### K05 · Tỉ lệ thắng trượt

- Cách tính — Tại episode t, cộng chỉ báo goal từ t−W+1 đến t rồi chia W.
- Cách đọc — Với W = 500, điểm đầu tại 500 và điểm cuối tại 20.000.
- Giới hạn — Hai cửa sổ chồng lấn có tương quan.

#### K06 · Trung bình theo seed

- Cách tính — Tại từng mốc, lấy tổng giá trị của năm seed chia 5.
- Cách đọc — Mỗi seed có trọng số bằng nhau.
- Giới hạn — Nếu thiếu seed, không gọi đó là kết quả đủ nhóm.

#### K07 · Độ lệch chuẩn mẫu

- Cách tính — Căn bậc hai của tổng bình phương sai lệch chia cho n−1.
- Cách đọc — Tính theo seed tại cùng mốc, n = 5 cho lượt chính thức.
- Giới hạn — Với một seed không ước lượng độ lệch chuẩn mẫu.

#### K08 · Chênh lệch thuật toán

- Cách tính — 100 × (win_rate_Q − win_rate_SARSA) theo cùng seed và decay.
- Cách đọc — Giá trị dương nghĩa là Q-learning thắng nhiều hơn trong cặp đó.
- Giới hạn — Đơn vị điểm phần trăm, không phải phần trăm tăng tương đối.

#### K09 · Chênh lệch decay

- Cách tính — 100 × (win_rate_0.9999 − win_rate_0.999) trong cùng thuật toán và seed.
- Cách đọc — Ghi dấu và số cặp cùng chiều.
- Giới hạn — Không quy hết chênh lệch cho chính sách greedy khi đọc training.

#### K10 · Độ biến động Q

- Cách tính — max trên s,a của trị tuyệt đối Q tại mốc hiện tại trừ Q tại mốc trước.
- Cách đọc — Mốc đầu dùng bảng toàn 0 làm tham chiếu.
- Giới hạn — Giá trị nhỏ không chứng minh hội tụ lý thuyết.

#### K11 · Mức thăm

- Cách tính — Đếm các cặp có visits > 0 và ghi tổng steps.
- Cách đọc — Báo số cặp đã thăm cùng số state có thể ra quyết định.
- Giới hạn — Không đòi hành động từ ô terminal hoặc ô không thể tới.

<a id="evidence-b1"></a>

#### 14.3.1. Bằng chứng cho ba mục tiêu Bài 1

Báo riêng từng decay và seed ở N10–N11. N15 trả lời từng mục bằng quan sát, số liệu, giới hạn. N07 dùng cùng phép đo cho demo. Nếu kết quả yếu, giữ nguyên toàn bộ năm seed.

| Mục tiêu | Dữ liệu và phép kiểm tra | Giới hạn kết luận |
|---|---|---|
| Tìm đường từ S tới G | Với mỗi Q cuối, vẽ tập argmax tại các ô quyết định, đánh dấu S/H/G và ô chưa thăm bằng visits. Tái hiện lượt greedy eval_index 1 theo D02, ghi state, hướng chọn, ô đến, reward và cờ cuối. Đối chiếu tổng với D10 kể cả khi thất bại | Một trace thành công không chứng minh tối ưu. Trượt có thể đưa cùng hành động đến các ô khác nhau |
| Q hội tụ | Tính lại K10 từ D08 và K11 từ visits. Báo dãy toàn kỳ và ba khoảng cuối, số cặp được cập nhật trong mỗi khoảng, số state đổi tập argmax trên các hàng được thăm ở cả hai mốc. Ghi số lần đạt goal cùng khoảng | α cố định và trượt có thể duy trì dao động. Nếu bảng không đổi vì thiếu thăm hoặc chưa có reward, ghi thiếu bằng chứng. Không suy ra hội tụ lý thuyết từ đồ thị |
| Tỷ lệ thắng tăng | So hai đoạn không giao nhau 1–500 và 19.501–20.000 theo từng khóa. Báo 100 × (cuối − đầu), trung bình, SD mẫu và số seed tăng, bằng, giảm. So với toàn bộ D11 để phát hiện tăng rồi giảm | Không yêu cầu tăng đều từng episode. Phân biệt biến thiên do ε khi học với điểm greedy cuối. Với demo cần E ≥ 2W để so hai cửa sổ độc lập về chỉ số |

**Chuẩn đối chiếu tối ưu nếu nhóm muốn kiểm chứng mạnh hơn.** Ưu tiên mục tiêu discounted return của trainer với DEC02 bật và γ < 1. Chỉ dùng mô hình chuyển đã xác minh đúng bản đồ, xác suất trượt và reward cho khâu đối chiếu sau học. Không đưa mô hình vào trainer. Từ V bằng 0, lặp Bellman tối ưu với tổng theo mọi nhánh xác suất của r + γ × (1 − terminated) × V(s′), rồi lấy max theo action. Đánh giá policy greedy học được bằng cùng phép lặp nhưng lấy trung bình theo tập cực đại khi hòa. Giữ V terminal bằng 0. Ghi residual chuẩn vô cùng cho cả hai phép lặp và sai số chặn trên của khoảng cách tại S bằng tổng hai residual chia (1 − γ). Báo khoảng cách ước lượng, sai số và ngưỡng chấp nhận đã chốt trước khi xem kết quả. Nếu thiếu mô hình hoặc chưa đạt độ chính xác, ghi “chưa xác minh tối ưu”. Tỷ lệ thắng trong giới hạn H là phép đo riêng.

#### 14.3.2. Kiểm tra chéo kết quả chính thức

- Với cấu hình mục 14, mỗi khóa có 20 mốc D08, 19.501 điểm D11 và 1.000 dòng D10. Đối chiếu điểm đầu và cuối D11 với hai đoạn D12 tương ứng. Báo tổng và trung bình reward từng phase cùng ba tỷ lệ và mean_steps.
- Tạo D12 cho toàn bộ training, đầu kỳ, cuối kỳ và toàn bộ greedy. Với từng khoảng, K08 có 10 cặp và K09 có 10 cặp. Tổng hợp riêng từng nhóm năm hiệu, ghi đơn vị điểm phần trăm. Dải ±1 SD mô tả độ phân tán giữa seed, không phải khoảng tin cậy.
- N13 tính thêm hiệu tỷ lệ hố và timeout cùng chiều với K08. Ba hiệu goal, hole, timeout phải cộng thành 0 trước làm tròn. SARSA tính cả hậu quả của khám phá trong target nên đôi khi tránh đường rủi ro. Cả hai vẫn chịu trượt. Reward mặc định cho 0 ở cả hố lẫn timeout nên không thể bảo đảm SARSA ít rơi hố hơn.

### 14.4. Ví dụ đối chiếu độc lập

Giả sử 10 lượt đánh giá có 6 goal, 3 hole và 1 timeout. Khi đó nhóm có 60% thắng, 30% hố và 10% hết giờ.
Nếu thuật toán còn lại cùng cặp seed đạt 50% thắng, chênh lệch là 10 điểm phần trăm.
Đây là bộ số nhỏ để kiểm tra hàm thống kê. Không đưa vào hình chính thức.

### 14.5. Khối lượng tính toán

Gọi E là số episode, H là số bước tối đa đã xác minh và A là số hướng.
Một lần tìm cực đại trên hàng chi phí O(A). Giới hạn trên của một trainer là O(E × H × A) khi bỏ qua chi phí nội bộ của env.
Q và visits cần O(S × A). Với 16 × 4 và float64, một bảng Q chiếm 512 byte phần dữ liệu.
History tốn O(E) trên mỗi RunKey. Lưu toàn bộ transition có thể tốn O(E × H), nên ưu tiên trace nhỏ để debug.
Tổng số bước thật phụ thuộc vào thời điểm Agent đến đích, rơi hố hoặc hết giờ. Đo thời gian lượt ngắn trước khi ước lượng chi phí chạy đầy đủ.

### 14.6. Tương thích kết quả

Chỉ ghép các lượt cùng phiên bản schema, map, reward, giới hạn, tie-break, α, γ và ngân sách.
Nếu lịch seed, phiên bản thư viện hoặc cách xử lý timeout khác nhau, lập nhóm riêng và ghi nguyên nhân.
Đánh giá lại cùng Q chỉ đo biến thiên rollout. Để xem độ ổn định của học, cần huấn luyện độc lập từ Q mới qua nhiều seed.

[Trở về mục lục](#muc-luc)

<a id="sec-15"></a>

## 15. Verification Plan

Dữ liệu kiểm thử một bước dùng α = 0.5, γ = 0.9, Q cũ = 0.2, r = 0 và hàng kế tiếp [0.1, 0.2, 0.8, 0.3]. Các giá trị này chỉ phục vụ test.

| ID | Trường hợp | Kết quả cần đạt |
|---|---|---|
| V01 | Môi trường 4×4, khởi tạo hai bảng | Shape (16, 4), Q toàn 0, sửa một bảng không ảnh hưởng bảng kia |
| V02 | ε ngoài [0,1], decay ngoài (0,1], số episode âm hoặc 0 | Báo lỗi cấu hình trước khi chạy |
| V03 | Q-learning | Target 0.72, Q mới 0.46, các ô còn lại giữ nguyên |
| V04 | SARSA a′ = 1 rồi thử lại từ đầu với a′ = 2 | Q mới lần lượt 0.19 và 0.46 |
| V05 | Đích, hố, timeout, hai cờ cùng bật | Đúng quy tắc mục 04, không bước tiếp khi đã dừng |
| V06 | Evaluation | Q bất biến, tổng ba nhóm kết cục bằng số episode |
| V07 | Lượt chạy ngắn lặp cùng seed | Cùng cấu hình và runtime cho cùng lịch sử và Q |
| V08 | Tích hợp | Đủ 20 khóa duy nhất, mỗi nhóm có 5 seed, biểu đồ khớp history |
| V09 | Kernel mới chạy từ đầu | Không cần biến tạo thủ công, không có error output, đủ N00–N15 |

Trình tự kiểm tra là unit test → lượt chạy ngắn → ma trận đầy đủ → notebook. Ghi lệnh và kết quả thực tế khi chạy. Chưa có bằng chứng thực thi.

### 15.1. Ca kiểm thử có thể tái hiện

Các ca dưới đây là đặc tả cho test, chưa phải kết quả. Mỗi ca phải chạy độc lập, không phụ thuộc Q hoặc RNG còn lại từ ca trước.

<a id="TC01"></a>

#### TC01 · Kiểm tra factory

V01 · Nhật

1. Chuẩn bị — Tạo hai env với cùng cấu hình.
2. Thực hiện — Reset cả hai và step chỉ env thứ nhất.
3. Đối chiếu — Trạng thái env thứ hai không bị thay đổi.

<a id="TC02"></a>

#### TC02 · Tách Q giữa các lần chạy

V01 · Minh

1. Chuẩn bị — Hai lần init_q(16,4).
2. Thực hiện — Gán Q thứ nhất tại [14,2] bằng 1.
3. Đối chiếu — Bảng thứ hai vẫn toàn 0.

<a id="TC03"></a>

#### TC03 · Kích thước theo metadata

V01 · Minh

1. Chuẩn bị — Dùng fixture 64 state và 4 action.
2. Thực hiện — Khởi tạo bảng rồi truy cập hàng 63.
3. Đối chiếu — Shape là (64,4), không gắn cứng 16.

<a id="TC04"></a>

#### TC04 · Chặn ngân sách sai

V02 · Nhật

1. Chuẩn bị — Các giá trị 0, -1, 1.5 và True.
2. Thực hiện — Tạo config cho từng giá trị.
3. Đối chiếu — Từ chối trước khi tạo môi trường.

<a id="TC05"></a>

#### TC05 · Chặn ε sai

V02 · Minh

1. Chuẩn bị — ε lần lượt là -0.01, 1.01 và NaN.
2. Thực hiện — Gọi hàm chọn action.
3. Đối chiếu — Báo rõ ε không hợp lệ, không trả action.

<a id="TC06"></a>

#### TC06 · Kiểm tra decay

V02 · Minh

1. Chuẩn bị — d lần lượt bằng 0, -1, 1.1 và 1.
2. Thực hiện — Tính ε kế tiếp.
3. Đối chiếu — Ba trường hợp đầu lỗi, d = 1 giữ nguyên ε hợp lệ.

<a id="TC07"></a>

#### TC07 · Chạm sàn

V02 · Minh

1. Chuẩn bị — ε = 0.051, d = 0.9, floor = 0.05.
2. Thực hiện — Giảm hai lần.
3. Đối chiếu — Cả hai lần trả 0.05.

<a id="TC08"></a>

#### TC08 · Phân nhánh ε

V02 · Minh

1. Chuẩn bị — Hàng có cực đại ở action 2 và RNG giả cho action ngẫu nhiên 0.
2. Thực hiện — Dùng ε = 0 rồi ε = 1.
3. Đối chiếu — Lần đầu chọn 2, lần sau chọn 0.

<a id="TC09"></a>

#### TC09 · Hòa điểm

V02 · Minh

1. Chuẩn bị — Hàng [0, 1, 1, 0], ε = 0.
2. Thực hiện — Điều khiển RNG lấy lần lượt hai cực đại.
3. Đối chiếu — Chọn lần lượt 1 rồi 2, không chọn 0 hay 3.

<a id="TC10"></a>

#### TC10 · Cập nhật chuẩn

V03 · Viên

1. Chuẩn bị — Dữ liệu V03 ở đầu mục.
2. Thực hiện — Tính target, TD error, giá trị mới.
3. Đối chiếu — 0.72, 0.52, 0.46 trong dung sai đã chọn.

<a id="TC11"></a>

#### TC11 · Sai trục max

V03 · Viên

1. Chuẩn bị — Thêm hàng không liên quan có Q bằng 100.
2. Thực hiện — Lặp lại V03.
3. Đối chiếu — Q mới vẫn bằng 0.46.

<a id="TC12"></a>

#### TC12 · Self-loop

V03 · Viên

1. Chuẩn bị — s′ = s, Q[s,a] = max hàng = 0.8, α = 0.5, γ = 0.9, r = 0.
2. Thực hiện — Cập nhật một bước.
3. Đối chiếu — Q mới bằng 0.76.

<a id="TC13"></a>

#### TC13 · Không dùng giá trị tương lai

V03 · Viên

1. Chuẩn bị — γ = 0, Q cũ = 0.2, α = 0.5, r = 0.
2. Thực hiện — Lặp lại với hai hàng Q kế tiếp khác nhau.
3. Đối chiếu — Cả hai cho 0.1.

<a id="TC14"></a>

#### TC14 · Action khám phá

V04 · Lạc

1. Chuẩn bị — Bộ V04 với a′ = 1.
2. Thực hiện — Tính TD và ghi trace.
3. Đối chiếu — Target 0.18, error −0.02, Q mới 0.19.

<a id="TC15"></a>

#### TC15 · Action cực đại

V04 · Lạc

1. Chuẩn bị — Cùng dữ liệu ban đầu với a′ = 2.
2. Thực hiện — So với V03.
3. Đối chiếu — Target 0.72, Q mới 0.46.

<a id="TC16"></a>

#### TC16 · Không chọn lại a′

V04 · Lạc

1. Chuẩn bị — Policy giả lần lượt trả 0, 2, 1. Env kết thúc ở step 2.
2. Thực hiện — Ghi action thực thi.
3. Đối chiếu — Hai action là 0 và 2, policy được gọi đúng hai lần.

<a id="TC17"></a>

#### TC17 · Action mới sau reset

V04 · Lạc

1. Chuẩn bị — Hai episode đều kết thúc ở bước đầu.
2. Thực hiện — Cấp hai action khác nhau theo thứ tự.
3. Đối chiếu — Mỗi episode dùng action đầu của chính nó.

<a id="TC18"></a>

#### TC18 · Đến đích

V05 · Viên, Lạc

1. Chuẩn bị — Q cũ 0.2, α = 0.5, r = 1, terminated.
2. Thực hiện — Cho hàng kế tiếp có Q rất lớn.
3. Đối chiếu — Cả hai cập nhật thành 0.6.

<a id="TC19"></a>

#### TC19 · Rơi xuống hố

V05 · Viên, Lạc

1. Chuẩn bị — Giống ca đích nhưng r = 0.
2. Thực hiện — Cập nhật terminal.
3. Đối chiếu — Q mới bằng 0.1, outcome hole.

<a id="TC20"></a>

#### TC20 · Chỉ hết giờ

V05 · Viên, Lạc

1. Chuẩn bị — V03 và V04 với truncated bật, terminated tắt.
2. Thực hiện — Dùng quy tắc bootstrap đề xuất.
3. Đối chiếu — 0.46 và 0.19, không có step kế tiếp.

<a id="TC21"></a>

#### TC21 · Hai cờ cùng bật

V05 · Thường

1. Chuẩn bị — Reward bằng 1 ở bước cuối đúng horizon.
2. Thực hiện — Phân loại episode.
3. Đối chiếu — Ghi goal một lần, giữ hai cờ.

<a id="TC22"></a>

#### TC22 · Bảo toàn Q

V06 · Thường

1. Chuẩn bị — Tạo snapshot Q và lịch seed đánh giá. Dùng hàng có cực đại duy nhất để bắt lỗi chọn action khi ε = 0.
2. Thực hiện — Chạy evaluation rồi so từng phần tử.
3. Đối chiếu — Q giữ nguyên và đúng số episode.

<a id="TC23"></a>

#### TC23 · Đếm kết cục

V06 · Thường

1. Chuẩn bị — Fixture một goal, một hole, một timeout.
2. Thực hiện — Chạy runner giả lập.
3. Đối chiếu — Mỗi loại bằng 1, tổng steps có tính bước cuối.

<a id="TC24"></a>

#### TC24 · Tính độc lập của RNG

V07 · Nhật

1. Chuẩn bị — Giữ nguyên seed và runtime.
2. Thực hiện — Thêm một lượt minh họa trước training bằng RNG riêng.
3. Đối chiếu — Trace với action cố định và lịch D02 không đổi.

<a id="TC25"></a>

#### TC25 · Khởi tạo lại từ đầu

V07 · Viên, Lạc

1. Chuẩn bị — Hai lượt cùng config, seed và runtime.
2. Thực hiện — Tạo mới Q và env cho từng lượt.
3. Đối chiếu — So Q, outcome và history, loại thời gian đo khỏi so sánh.

<a id="TC26"></a>

#### TC26 · Cửa sổ tối thiểu

V08 · Minh

1. Chuẩn bị — Dãy [0,1,1] với W = 1 rồi W = 3.
2. Thực hiện — Tính rolling mean.
3. Đối chiếu — Dãy gốc và một điểm 2/3 tại episode 3.

<a id="TC27"></a>

#### TC27 · History lỗi

V08 · Minh

1. Chuẩn bị — Episode 1,2,4 hoặc 1,2,2.
2. Thực hiện — Gọi summarize.
3. Đối chiếu — Chỉ ra khóa và vị trí thiếu hoặc trùng.

<a id="TC28"></a>

#### TC28 · Lưới thừa thiếu

V08 · Thường

1. Chuẩn bị — Thay R11 bằng bản sao R01.
2. Thực hiện — Kiểm tra manifest.
3. Đối chiếu — Phát hiện cả R11 thiếu và R01 trùng dù đủ 20 dòng.

<a id="TC29"></a>

#### TC29 · Sai điều kiện so sánh

V08 · Thường

1. Chuẩn bị — Đổi gamma của một seed.
2. Thực hiện — Gộp theo nhóm chuẩn.
3. Đối chiếu — Dừng tổng hợp và nêu trường gamma.

<a id="TC30"></a>

#### TC30 · Kiểm tra hình

V08 · Thường

1. Chuẩn bị — Fixture có W = 2 và reward [1,0,0].
2. Thực hiện — Đọc dữ liệu đường trước khi lưu.
3. Đối chiếu — Hai điểm tại x = 2,3 và y = 0.5,0.

<a id="TC31"></a>

#### TC31 · Thiếu dữ liệu

V09 · Thường

1. Chuẩn bị — Manifest trỏ đến kết quả bị thiếu.
2. Thực hiện — Gọi loader từ notebook.
3. Đối chiếu — Chỉ ra lượt thiếu, không tự chạy bù.

<a id="TC32"></a>

#### TC32 · Clean run

V09 · Thường

1. Chuẩn bị — Kernel mới và manifest đầy đủ.
2. Thực hiện — Chạy các cell theo thứ tự và mở lại bản lưu.
3. Đối chiếu — Đủ N00–N15, không lỗi và đủ năm câu trả lời.

<a id="TC33"></a>

#### TC33 · Kiểm tra contracts độc lập

V01 · Nhật

1. Chuẩn bị — Chỉ dùng F01–F03, D01 có 16 state và 4 action.
2. Thực hiện — Kiểm tra transition với action 3, sau đó thử action 4 và state 16.
3. Đối chiếu — Nhận mẫu hợp lệ, từ chối từng chỉ số ngoài miền và nêu trường sai. Test không import policy, trainer hoặc runner.

#### Kiểm tra bổ sung trong các ca hiện có

| Ca | Tình huống và kết quả bắt buộc |
|---|---|
| TC01, TC24 | Dùng action cố định để kiểm tra hai env trước H01. So cả lịch D02, thử thay số lượt đánh giá, hai seed training giữ nguyên. Đối chiếu runtime thực với cấu hình |
| TC18–20 | F06 và F07 thử cả goal và hole đúng horizon, giữ hai cờ, target chỉ r. Với timeout thuần và bootstrap tắt, Q mới bằng 0.1 cho fixture V03/V04, không chọn thêm a′ |
| TC25 | E = 5, khoảng đo 2, có mốc 2, 4, 5. Sửa Q cuối trong bản thử không làm đổi mốc 4. Tính lại K10 và tổng visits tại từng mốc |
| TC27–29 | Từ chối cả chuỗi 2,1,3 và thiếu episode cuối khi biết E. Thử đảo thứ tự RunKey, kết quả sau ghép theo khóa giữ nguyên |
| TC30–32 | Tính tay một cửa sổ mỗi hình, so D11 và SD. Tái tạo một lượt D10 bằng Q cuối. Đối chiếu đủ ba mục tiêu Bài 1 và năm câu C trong bản lưu |

### 15.2. Quy tắc báo cáo test

Test xác định dùng fixture có chủ đích. So float bằng dung sai được nêu trong test, đề xuất atol = 1e-12 và rtol = 1e-9 cho các phép một bước float64.
Đối với Q bất biến, kiểm tra bằng nhau chính xác.
Không đặt điều kiện pass theo kiểu một seed phải thắng trên một ngưỡng do nhóm tự chọn.
Ghi rõ lệnh, phiên bản, số ca đạt, lỗi, skip và người nhận xử lý.
Khi test dựa trên quy tắc chưa được duyệt, cập nhật kỳ vọng cùng quyết định trước khi triển khai.

[Trở về mục lục](#muc-luc)

<a id="sec-16"></a>

## 16. Risk, Decision & Recovery Registers

| Dấu hiệu | Người xử lý | Kiểm tra và phục hồi |
|---|---|---|
| Reward luôn 0 | Nhật, Minh | Kiểm tra bản đồ, action, lịch ε và số lần đến đích trước khi tăng ngân sách |
| Hai trainer cho cùng trace bất thường | Viên, Lạc | Dùng V03–V04 ép a′ khác cực đại và kiểm tra action thực thi |
| Q ít đổi nhưng ít cặp được thăm | Minh, Thường | Đối chiếu lượt thăm với max thay đổi Q giữa hai mốc, giới hạn kết luận |
| Thiếu seed hoặc phiên bản khác | Nhật, Thường | Cô lập lượt sai, chạy lại đúng cấu hình, ghi lý do |
| Mâu thuẫn output notebook | Tác giả section, Thường | Xác định cell đầu tiên sai, sửa nguồn rồi chạy lại từ kernel mới |

### 16.1. Các quyết định kỹ thuật cần duyệt

#### DEC01 · Chọn giữa các action bằng điểm

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Minh, Nhật.
- Phương án — Bốc đều trong tập cực đại bằng RNG riêng.
- Cân nhắc — Luôn lấy chỉ số đầu dễ tái hiện nhưng thiên về một hướng khi bảng Q còn toàn 0.
- Ảnh hưởng — TC08–TC09, tất cả run bị ảnh hưởng nếu đổi sau training.

#### DEC02 · Giới hạn thời gian

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Nhật, Viên, Lạc.
- Phương án — Bootstrap khi chỉ truncated, dừng vòng lặp.
- Cân nhắc — Nếu coi giới hạn là một phần bài toán hữu hạn, cần xem lại biểu diễn thời gian và target.
- Ảnh hưởng — TC18–TC21, dữ liệu học và kết quả greedy phụ thuộc Q.

#### DEC03 · Seed đánh giá

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Nhật, Thường.
- Phương án — Dùng cùng lịch seed theo cặp, tách khỏi training.
- Cân nhắc — Dùng seed khác nhau vẫn có thể đánh giá nhưng làm khó đối chiếu theo cặp.
- Ảnh hưởng — F08, F09 và bảng chênh lệch.

#### DEC04 · Cửa sổ biểu đồ

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Minh, Thường.
- Phương án — Chọn 500 episode, chỉ vẽ cửa sổ đủ mẫu.
- Cân nhắc — Cửa sổ nhỏ bộc lộ nhiễu nhiều hơn, cửa sổ lớn che biến động ngắn.
- Ảnh hưởng — Tính lại từ history, không cần học lại.

#### DEC05 · Dòng lệnh và kết quả

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Thường, Nhật.
- Phương án — Đề xuất module comparison chạy từ root, dữ liệu lưu ngoài src trong experiments/runs/<run_id>/.
- Cân nhắc — Dữ liệu trong biến kernel khó tái sử dụng và phụ thuộc thứ tự chạy.
- Ảnh hưởng — Xác nhận quy tắc ignore, đường dẫn bàn giao và liên kết N00 trước khi ghi.

#### DEC06 · Tổ chức pre-process

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Thường.
- Phương án — Đề xuất docs/plan/plan_before_process/lab/lab2/ theo cấu trúc repo.
- Cân nhắc — Đường dẫn trong Rule 011 khác cây thực tế, cần người quyết định xác nhận.
- Ảnh hưởng — Chặn việc tạo pre-process sai vị trí.

#### DEC07 · Ngân sách học

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Thường và toàn nhóm.
- Phương án — Hai decay, năm seed, 20.000 episode mỗi lượt.
- Cân nhắc — Tăng số seed giúp đánh giá biến thiên nhưng tốn thêm runtime.
- Ảnh hưởng — Nếu đổi ngân sách, sửa ma trận và số điểm trên hình trước khi chạy.

#### DEC08 · Cách đo rủi ro

- Trạng thái — Chờ duyệt.
- Bên cần tham vấn — Nhật, Thường.
- Phương án — Báo ba outcome riêng cùng số bước cho cả hai phase.
- Cân nhắc — Chỉ dùng reward không phân biệt được hole với timeout.
- Ảnh hưởng — N10, MD13 và C04.

### 16.2. Phục hồi theo phạm vi ảnh hưởng

| Tình huống | Được giữ lại nếu hợp lệ | Cần thực hiện lại |
|---|---|---|
| Sai công thức TD của một trainer | Dữ liệu thuật toán còn lại cùng cấu hình | Huấn luyện nhánh sai, đánh giá, ghép cặp, hình và nhận xét |
| Sai tie-break chung | Hồ sơ đầu vào và seed | Hai trainer, runner và mọi kết luận phụ thuộc |
| Runner đếm timeout sai | Q và training history | Tính lại từ cờ gốc nếu đủ, nếu thiếu thì đánh giá lại |
| Thiếu một hình | Manifest và dữ liệu đạt kiểm tra | Vẽ lại hình, kiểm tra nhãn và cell |
| Sai thứ tự notebook | Dữ liệu nguồn hợp lệ | Chỉnh dependency và chạy từ kernel mới |
| Lỗi giữa lượt | Run đã hoàn tất và có metadata tương thích | Chạy lại khóa lỗi từ đầu với Q mới, không nối history dở |

Mỗi lần khắc phục cần ghi nguyên nhân, các khóa liên quan, người chịu trách nhiệm và phép kiểm tra sau sửa. Giữ bản gốc để đối chiếu khi có thể.

[Trở về mục lục](#muc-luc)

<a id="sec-17"></a>

## 17. Requirement Traceability Matrix

37 task theo [phân công](#assignment). C01–C05 cần review học thuật ngoài test hỗ trợ. Mã F tra tại [mục 03](#sec-03), TC tại [mục 15](#sec-15). Mỗi dòng giữ trạng thái NOT_RUN đến khi có bằng chứng thực thi.

| Yêu cầu | Hạng mục | Owner | Task | File | Cell | TC | Bằng chứng | Trạng thái |
|---|---|---|---|---|---|---|---|---|
| B01A | Runtime | Nhật | [T01.1](#T01-1) | F03 | N01 | [TC24](#TC24) | Versions | NOT_RUN |
| B01A | Factory | Nhật | [T01.2](#T01-2) | F01, F03 | N02 | [TC01,04](#TC01) | Env | NOT_RUN |
| B01A | Observation | Nhật | [T01.3](#T01-3) | F03 | N02 | [TC01](#TC01) | D01 | NOT_RUN |
| B01A | Seed | Nhật | [T01.4](#T01-4) | F01 | N01 | [TC24](#TC24) | D02 | NOT_RUN |
| B01A | Contracts | Nhật | [T01.5](#T01-5) | F02 | N00–N02 | [TC33](#TC33) | Schema độc lập | NOT_RUN |
| B01B | Q ban đầu | Minh | [T02.1](#T02-1) | F04 | N03 | [TC02–03](#TC02) | float[S,A] | NOT_RUN |
| B01B | Phân phối ε-greedy | Minh | [T02.2](#T02-2) | F04 | N04 | [TC08–09](#TC08) | Tổng xác suất bằng 1 | NOT_RUN |
| B01B | ε-greedy | Minh | [T02.3](#T02-3) | F04 | N04 | [TC05,08–09](#TC05) | Action | NOT_RUN |
| B01B | Hòa điểm | Minh | [T02.4](#T02-4) | F04 | N04 | [TC09](#TC09) | Chọn được cả hai cực đại | NOT_RUN |
| B01B,C03 | Decay | Minh | [T02.5](#T02-5) | F04, F12 | N05 | [TC06–09](#TC06) | Hai lịch ε | NOT_RUN |
| B01B | History | Minh | [T02.6](#T02-6) | F05 | N05 | [TC27](#TC27) | D07 | NOT_RUN |
| B01B | Rolling mean | Minh | [T02.7](#T02-7) | F05 | N05 | [TC26–27](#TC26) | D11 | NOT_RUN |
| B01C | Off-policy | Viên | [T03.1](#T03-1) | F06 | N06 | [TC10](#TC10) | D05 | NOT_RUN |
| B01C | TD target | Viên | [T03.2](#T03-2) | F06 | N06 | [TC10–13](#TC10) | Target 0.72 | NOT_RUN |
| B01C | TD error | Viên | [T03.3](#T03-3) | F06 | N06 | [TC10–13](#TC10) | δ = 0.52 với V03 | NOT_RUN |
| B01C | Q update | Viên | [T03.4](#T03-4) | F06 | N06 | [TC10–13](#TC10) | Chỉ ô đích đổi thành 0.46 với V03 | NOT_RUN |
| B01C | Learning loop | Viên | [T03.5](#T03-5) | F06 | N07 | [TC25](#TC25) | D09 | NOT_RUN |
| B01C | Kết thúc | Viên | [T03.6](#T03-6) | F06 | N07 | [TC18–20](#TC18) | D06 | NOT_RUN |
| B01C | Độ ổn định | Viên | [T03.7](#T03-7) | F06 | N07 | [TC25](#TC25) | D08 | NOT_RUN |
| C01 | Nguyên lý | Viên | [T03.8](#T03-8) | F12 | MD07 | [TC10–13](#TC10) | Giải thích off-policy | NOT_RUN |
| B02A | Policy | Lạc | [T04.1](#T04-1) | F07 | N08 | [TC14–15](#TC14) | Xác định đúng action tạo target | NOT_RUN |
| B02A | On-policy | Lạc | [T04.2](#T04-2) | F07 | N08 | [TC14–15](#TC14) | D05 | NOT_RUN |
| B02A | Reset | Lạc | [T04.3](#T04-3) | F07 | N08 | [TC17](#TC17) | Action đầu | NOT_RUN |
| B02A | Tái sử dụng a′ | Lạc | [T04.4](#T04-4) | F07 | N09 | [TC16](#TC16) | Trace | NOT_RUN |
| B02A | Training | Lạc | [T04.5](#T04-5) | F07 | N09 | [TC25](#TC25) | D09 | NOT_RUN |
| B02A | Terminal | Lạc | [T04.6](#T04-6) | F07 | N09 | [TC18–20](#TC18) | D06 | NOT_RUN |
| C02 | So sánh TD | Lạc | [T04.7](#T04-7) | F12 | MD09 | [TC14–16](#TC14) | Hai phép tính | NOT_RUN |
| B02B | Tích hợp | Thường | [T05.1](#T05-1) | F09 | N10 | [TC25](#TC25) | Smoke run | NOT_RUN |
| B02B | Runner | Thường | [T05.2](#T05-2) | F08 | N10 | [TC21–23](#TC21) | D06 | NOT_RUN |
| B02B | Ma trận | Thường | [T05.3](#T05-3) | F09, F10 | N10 | [TC28–29,31](#TC28) | D13 | NOT_RUN |
| B02B | Greedy evaluation | Thường | [T05.4](#T05-4) | F08, F10 | N10 | [TC21–23,29](#TC21) | Đủ episode và cùng điều kiện đánh giá | NOT_RUN |
| B02B | Đối chiếu | Thường | [T05.5](#T05-5) | F09, F10 | N10 | [TC28–29](#TC28) | D12 | NOT_RUN |
| B02B | Hình 1 | Thường | [T05.6](#T05-6) | F11 | N11 | [TC30](#TC30) | Ba điểm khớp D11 | NOT_RUN |
| B02C | Hai decay | Thường | [T05.7](#T05-7) | F11 | N12 | [TC30](#TC30) | Hình 2 | NOT_RUN |
| C04 | Rủi ro | Thường | [T05.8](#T05-8) | F12 | MD13 | [TC21–23](#TC21) | Ba kết cục | NOT_RUN |
| C05 | Chẩn đoán | Thường | [T05.9](#T05-9) | F12 | MD14 | [TC10,14,27](#TC10) | Ba giả thuyết | NOT_RUN |
| B02B,B02C | Bàn giao | Thường | [T05.10](#T05-10) | F12 | N10–N15 | [TC31–32](#TC31) | Notebook | NOT_RUN |

### 17.1. Khung trả lời chi tiết cho các câu hỏi

#### C01 · Q-learning học gì khi Agent vẫn khám phá?

Viên viết MD07.

1. Viết target r + γ max Q(s′,a′) cho bước chưa kết thúc tự nhiên và r cho terminal.
2. Mô tả hành động thực tế do ε-greedy sinh và vì sao phép max có thể dùng hành động khác.
3. Dẫn bằng chứng từ N06, N07, TC10–TC13.
4. Không đồng nhất action có Q cao nhất hiện tại với action tối ưu đã chứng minh.

#### C02 · Hai công thức tác động đến chiến lược ra sao?

Lạc viết MD09.

1. Viết target SARSA r + γ Q(s′,a′) khi a′ được lấy từ policy đang dùng.
2. Giữ chung transition, so 0.46 với 0.19 rồi thay a′ bằng action cực đại để thấy khi nào bằng nhau.
3. Dẫn bằng chứng từ N06, N08, TC14–TC16.
4. Phân biệt target một bước với hiệu suất dài hạn của hai Q-table đã học riêng.

#### C03 · Khi nào ε quá lớn hoặc quá nhỏ?

Minh viết MD05.

1. Với bốn action và một cực đại, xác suất chọn cực đại bằng 1 − ε + ε/4.
2. Tính 0.85 khi ε = 0.2. Liên hệ khám phá quá lâu hoặc khai thác quá sớm với hai đường decay.
3. Dẫn bằng chứng từ N04, N05, TC07–TC09.
4. Giải thích vì sao ε = 0 vẫn có thể cho quỹ đạo khác nhau khi mặt hồ trơn.

#### C04 · Có cơ sở nào để gọi một phương án an toàn hơn?

Thường viết MD13.

1. SARSA lấy mẫu hành động kế theo policy đang khám phá, nên có thể phản ánh chi phí đi gần vị trí nguy hiểm.
2. So sánh tỉ lệ hố theo cặp và xem đồng thời goal, timeout, phase.
3. Dẫn bằng chứng từ N10, N13, TC21–TC23.
4. Không coi rủi ro trượt và rủi ro khám phá là cùng một nguyên nhân.

#### C05 · Vì sao reward dao động hoặc không tăng?

Thường viết MD14.

1. Phân biệt reward từng episode với trung bình trượt, rồi kiểm tra ba giả thuyết.
2. Đối chiếu từng giả thuyết với dữ liệu, nêu cách xử lý và phép đo lại.
3. Dẫn bằng chứng từ N10–N12 và V03–V08.
4. Nếu chưa quan sát tình huống thì trình bày như kịch bản chẩn đoán.

### 17.2. Ba hướng điều tra cho C05

| Giả thuyết | Phép kiểm tra | Hành động có điều kiện | Đo lại |
|---|---|---|---|
| Trượt và reward nhị phân gây dao động | Đối chiếu từng seed, từng outcome và đường trung bình | Tăng số lần đánh giá khi được duyệt, giữ nguyên cờ trượt trong phép so chính | Độ phân tán tỉ lệ thắng |
| Khám phá giảm quá nhanh hoặc quá chậm | Xem ε đã dùng và số cặp (s,a) đã thăm | Thử decay còn lại trong ma trận đã duyệt | So training và greedy cùng seed |
| Sai cập nhật hoặc xử lý terminal | Chạy lại phép tính một bước, kiểm tra Q có bị reset | Sửa vị trí sai sau khi tái hiện được lỗi | Chạy regression test và các RunKey bị ảnh hưởng |

[Trở về mục lục](#muc-luc)

<a id="sec-18"></a>

## 18. Implementation Roadmap

Sau khi duyệt Master Plan, mỗi thành viên đi qua cùng một chu trình trong lượt của mình.

1. Đọc phiên bản tích lũy và đối chiếu đầu vào ở mục 05.
2. Rà lại Plan Detail theo phạm vi được giao và trình duyệt.
3. Ghi pre-process trên trạng thái thực tế, xác nhận trước implementation.
4. Hoàn thành source, test, notebook và tự review. Ghi kết quả và giới hạn.
5. Chuyển phiên bản đã kiểm tra cho đúng người kế tiếp. M05 trình FINAL.

| Thứ tự | Thành viên | Nhận | Hoàn tất |
|---|---|---|---|
| 1 | Nhật | Thiết kế đã duyệt | H01 |
| 2 | Minh | H01 | H02 |
| 3 | Viên | H02 | H03 |
| 4 | Lạc | H03 | H04 |
| 5 | Thường | H04 | FINAL |

### 18.1. Danh sách bàn giao theo người

#### M01 · Nhật

- [ ] [T01.1](#T01-1) · N01 lưu bảng tên, phiên bản, đường dẫn kernel và working directory.
- [ ] [T01.2](#T01-2) · H01 gồm EnvironmentInfo và ví dụ reset/step.
- [ ] [T01.3](#T01-3) · N02 trình bày hình hoặc bảng và chú thích hướng đã chọn.
- [ ] [T01.4](#T01-4) · H01 có lịch tái lập và ví dụ hai lần tạo giống nhau.
- [ ] [T01.5](#T01-5) · TC33 chạy độc lập và H01 chạy đến N02.

#### M02 · Minh

- [ ] [T02.1](#T02-1) · N03 cho thấy shape, dtype và hàng mẫu trước khi học.
- [ ] [T02.2](#T02-2) · Tổng xác suất bằng 1.
- [ ] [T02.3](#T02-3) · N04 mô tả một nhánh khám phá và một nhánh khai thác.
- [ ] [T02.4](#T02-4) · Chọn được cả hai cực đại.
- [ ] [T02.5](#T02-5) · H02 có bảng ε tại episode 1, 2 và mốc chạm sàn. MD05 mô tả trường hợp ε quá cao và quá thấp.
- [ ] [T02.6](#T02-6) · H02 có fixture history hợp lệ và trường hợp thiếu dòng.
- [ ] [T02.7](#T02-7) · N05 nhận đúng E − W + 1 điểm cho mỗi đường theo seed.

#### M03 · Viên

- [ ] [T03.1](#T03-1) · N06 giải thích policy tạo trải nghiệm và policy mục tiêu.
- [ ] [T03.2](#T03-2) · V03 cho target 0.72 độc lập với action khám phá.
- [ ] [T03.3](#T03-3) · δ = 0.52 với V03.
- [ ] [T03.4](#T03-4) · Chỉ ô đích đổi thành 0.46 với V03.
- [ ] [T03.5](#T03-5) · H03 có TrainingResult từ lượt ngắn kết thúc hợp lệ.
- [ ] [T03.6](#T03-6) · V05 ghi target thực tế cho cả bốn trường hợp.
- [ ] [T03.7](#T03-7) · N07 có bảng theo mốc và nhận xét trên từng seed.
- [ ] [T03.8](#T03-8) · MD07 gồm công thức, phép thay số và lý do off-policy.

#### M04 · Lạc

- [ ] [T04.1](#T04-1) · Xác định đúng action tạo target.
- [ ] [T04.2](#T04-2) · V04 cho hai Q mới 0.19 và 0.46.
- [ ] [T04.3](#T04-3) · N08 mô tả vai trò của từng phần tử S, A, R, S′, A′.
- [ ] [T04.4](#T04-4) · H04 chứng minh a′ và action ở bước sau trùng nhau.
- [ ] [T04.5](#T04-5) · N09 hiển thị Q cuối, history và diễn giải riêng.
- [ ] [T04.6](#T04-6) · Trace mô tả cả số action chọn và số step thật.
- [ ] [T04.7](#T04-7) · MD09 nêu hệ quả đối với chiến lược học và ví dụ số.

#### M05 · Thường

- [ ] [T05.1](#T05-1) · Chạy thử hai trainer trên H04 và đối chiếu D09.
- [ ] [T05.2](#T05-2) · F08 bảo toàn Q và phân loại ba kết cục.
- [ ] [T05.3](#T05-3) · D13 đủ 20 RunKey duy nhất.
- [ ] [T05.4](#T05-4) · N10 có đủ lượt greedy ở từng khóa.
- [ ] [T05.5](#T05-5) · Bảng ghi chiều trừ và chênh lệch từng cặp.
- [ ] [T05.6](#T05-6) · N11 đối chiếu ba điểm của hình 1 với D11.
- [ ] [T05.7](#T05-7) · N12 so hai decay cho từng thuật toán.
- [ ] [T05.8](#T05-8) · MD13 tách timeout khỏi rơi hố.
- [ ] [T05.9](#T05-9) · MD14 nêu bằng chứng và giới hạn của từng giả thuyết.
- [ ] [T05.10](#T05-10) · N15 và FINAL qua kiểm tra từ kernel mới.

### 18.2. Acceptance by Recipient

| Mốc | Người kiểm tra | Kiểm tra khi tiếp nhận | Dừng nếu |
|---|---|---|---|
| H01 | Minh | Khởi tạo env, kiểm tra S, A và một transition | Import cần module chưa có hoặc seed không tái lập |
| H02 | Viên | Chạy policy ở hai biên ε, đọc history mẫu | Hai Q-table dùng chung vùng nhớ hoặc sai lịch ε |
| H03 | Lạc | Tái hiện target V03 và kiểm tra D09 | Q bị đặt lại sau mỗi episode |
| H04 | Thường | Tái hiện V04 và đối chiếu schema hai trainer | SARSA chọn lại a′ hoặc dùng Q đã học của Viên |
| FINAL | Nhóm nghiệm thu | Kiểm tra mục 19 trên phiên bản của Thường | Thiếu bằng chứng, lỗi kernel hoặc sai RunKey |


[Trở về mục lục](#muc-luc)

<a id="sec-19"></a>

## 19. Final Acceptance & Handover

- [x] Chốt năm vai trò và trách nhiệm viết notebook.
- [ ] Review Master Plan, quyết định cấu hình và đường dẫn pre-process.
- [ ] Duyệt năm Plan Detail và các pre-process tương ứng.
- [ ] Xác minh H01–H04 và FINAL, V01–V09 bằng kết quả có thể chạy lại.
- [ ] Mỗi tác giả kiểm tra phần mình với output đã lưu. Thường đối chiếu mục 17, ghi giới hạn và trình nhóm duyệt.

Bàn giao cuối gồm source, cấu hình, test, notebook đã chạy, hai hình so sánh, dữ liệu theo seed và hướng dẫn tái lập. Nếu còn lỗi hay thiếu số liệu, ghi rõ người phụ trách và bước tiếp theo trước khi đề nghị nghiệm thu.

### 19.1. Phiếu review Master Plan

| Quyết định | Trạng thái | Người xác nhận |
|---|---|---|
| Effort dự kiến 4, 3.5, 4, 4, 5.5 | Đã chốt phân bổ | Thường |
| Từng thành viên tự viết test và section notebook | Đã chốt | Thường |
| Nhật phụ trách F02, Thường phụ trách F08 và tích hợp | Đã chốt | Thường |
| File ownership và D01–D13 | Chờ review | Thường sau góp ý nhóm |
| DEC01–DEC08 | Chờ review | Thường |
| Kết quả thực nghiệm | NOT_RUN | Chủ từng module |

### 19.2. Đề nghị bàn giao cuối

Trước khi nhóm xác nhận hoàn thành, ghi lại các mục sau bằng dữ liệu thực tế.

- Revision có thể tái lập và tình trạng working tree.
- Phiên bản Python, kernel, thư viện và lệnh chạy thực tế.
- Cấu hình đã khóa, lịch seed và danh sách RunKey đã nghiệm thu.
- Kết quả test, ngoại lệ còn mở và giới hạn diễn giải.
- Notebook đã lưu output, hai hình, bảng theo seed và đường dẫn nguồn.
- Bằng chứng từng phần đã kiểm tra tại bốn mốc và FINAL.

### 19.3. Truy vết trước khi nghiệm thu

Mỗi kết luận ở N15 dẫn về câu hỏi, khóa chạy, khoảng episode và bảng hoặc hình có thể tính lại. Ghi riêng mức đạt mục tiêu học thuật và trạng thái kiểm tra kỹ thuật.

### 19.4. Biên bản nghiệm thu theo mốc

| Mốc | Hồ sơ bắt buộc | Bên xác nhận | Trạng thái |
|---|---|---|---|
| Thiết kế | F01–F12, D01–D13, quyết định DEC01–08 và phạm vi task | Thường và chủ module | PENDING_REVIEW |
| Module | H01–H04, bằng chứng test theo bảng F, lỗi và cách tái hiện | Người nhận và reviewer | TC29 PASS LOCAL · chờ review |
| Thực nghiệm | Manifest có 20 khóa, 5 lịch seed, hai hình và dữ liệu từng seed | Thường | E01 VERIFIED LOCAL |
| Notebook | N00–N15, năm câu trả lời, TC31–32 và nguồn dữ liệu | Cả nhóm | VERIFIED LOCAL |
| Bàn giao | Revision, hướng dẫn tái lập, danh sách giới hạn, người nhận | Thường | PENDING |

**28/12/2026** · Codex kiểm tra local tại 5c81d4f cùng thay đổi chưa commit. [FINAL M05](../../../plan_before_process/lab/lab2/pre_process_thuong_m05.md#final) ghi số liệu, giới hạn, TC29 và điều kiện kiểm tra lại. Nhóm chưa ký nhận.

Một hồ sơ nghiệm thu ghi ngày, người kiểm tra, revision, link bằng chứng và kết luận. Trường hợp bị từ chối ghi mã TC hoặc yêu cầu chưa đạt, người sửa và mốc kiểm tra lại. Khi chưa có output, giữ NOT_RUN. Nếu kết quả không ủng hộ giả thuyết ban đầu nhưng dữ liệu và quy trình hợp lệ, báo cáo đúng quan sát.

### 19.5. Acceptance Evidence

Ở giai đoạn lập kế hoạch, nhóm chỉ có thể duyệt thiết kế. Việc xác nhận kết quả thực nghiệm cần bằng chứng từ các lượt chạy thực tế.

| Phạm vi | Bằng chứng cần mở khi review | Điều kiện chưa đạt | Người xử lý |
|---|---|---|---|
| Runtime | N01–N02 và lịch seed H01 | Không xác định được phiên bản hoặc cấu hình | Nhật |
| Policy | N03–N05 và fixture H02 | Sai phân phối hòa điểm hoặc lệch một episode | Minh |
| Q-learning | N06–N07 và V03 | Sai target hoặc cập nhật nhiều ô | Viên |
| SARSA | N08–N09 và V04 | Action trong target khác action thực thi khi tiếp tục | Lạc |
| Evaluation | D13 và N10 | Thiếu cặp, trùng khóa hoặc khác ngân sách | Thường |
| Hình và nhận xét | N11–N14 và history gốc | Không truy được điểm trên hình hoặc kết luận vượt dữ liệu | Tác giả cell và Thường |
| Notebook cuối | FINAL, N15 và TC32 | Phụ thuộc biến từ phiên trước hoặc thiếu output | Thường điều phối từng tác giả |

### 19.6. Reproduction & Sign-off

1. Từ phiên làm việc mới, đối chiếu runtime với N01 và đọc manifest của đúng cấu hình.
2. Chọn một seed và một decay. Mở cả hai RunKey, tính lại tỷ lệ về đích từ các episode và so với N10.
3. Chọn một điểm trên N11, xác định cửa sổ và tính lại từ history. Kiểm tra cùng quy ước trên N12.
4. Đối chiếu từng câu C01–C05 với công thức, ví dụ hoặc kết quả được dẫn. Phân biệt fixture số học với số liệu học thực tế.
5. Ghi phiên bản, người kiểm tra, bằng chứng, sai lệch còn mở và quyết định của nhóm vào biên bản ở mục 19.4.

Nếu bước 2 thất bại, tạm giữ kết luận so sánh và kiểm tra F08–F10. Nếu chỉ bước 3 thất bại, kiểm tra phép tổng hợp và hình trước khi quyết định có cần chạy lại training. Sau khi sửa, chạy lại các kiểm tra bị ảnh hưởng và xác minh notebook từ đầu.

<a id="refs"></a>

## Danh mục nguồn tham chiếu

Số trang tính từ 1 theo thứ tự trang PDF. S01 là bản đề do người học cung cấp. S02 là tài liệu bổ trợ theo danh mục của nhóm, cần kiểm tra lại trang khi có bản gốc.

| Mã | Nguồn tham chiếu | Nội dung sử dụng |
|---|---|---|
| S01 | Lab2.pdf · tr. 1–2 | Mục tiêu, FrozenLake, Bài 1, yêu cầu so sánh Bài 2 |
| S01 | Lab2.pdf · tr. 2–3 | Thứ tự chọn a′ trong SARSA và đánh giá greedy |
| S01 | Lab2.pdf · tr. 4 | C01–C05 |
| S02 | Chapter2.pdf · tr. 19–21 | TD Learning, Q-learning và quy trình cập nhật |
| S02 | Chapter2.pdf · tr. 22–23 | ε-greedy và điều kiện thảo luận hội tụ |
| S02 | Chapter2.pdf · tr. 24–25 | SARSA và đối chiếu on-policy với off-policy |
| E01 | [Gymnasium Frozen Lake](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) | Quan sát, action, reward, trượt và tham số môi trường |
| E02 | [Gymnasium Env](https://gymnasium.farama.org/api/env/) | Hợp đồng reset và step, terminated và truncated |
| E03 | [NumPy Generator](https://numpy.org/doc/stable/reference/random/generator.html) | RNG cho policy và ví dụ tái lập |
| E04 | [Matplotlib fill_between](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.fill_between.html) | Dải dao động giữa seed |
| R01 | [Workflow](../../../../../.agents/rules/AGENT_AI.md) | Quyền duyệt và bàn giao |
| R02 | [Quy tắc kiến trúc](../../../../rule_for_human%26AI/architecture_rule/architecture_rule.md) | Tài liệu ghi UAV_DATA_PIPELINE, cần xác nhận phạm vi trước khi áp dụng cho RL |
| R03 | [Quy chuẩn notebook](../../../../../.agents/rules/NOTEBOOK_HEADER_CONVENTION.md) | Header, liên kết và cách chạy |
| R04 | [Master Plan tham khảo](../lab1/plan_overview.md) | Cấu trúc điều phối nhóm |

Các đường dẫn E01–E04 là tài liệu tham khảo. M01 xác nhận phiên bản thư viện đã cài khi chuẩn bị H01.

[Trở về mục lục](#muc-luc)
