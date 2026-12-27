# Lab 2 · Plan Detail · Điều phối năm thành viên

- **Motivation/Background**: Nhóm phát triển một phiên bản tích lũy theo thứ tự M01–M05.
- **Purpose**: Chọn đúng hồ sơ theo mốc đang làm và kiểm tra điều kiện chuyển lượt.
- **Overview Pipeline**: Nhật → Minh → Viên → Lạc → Thường → nghiệm thu.
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.7.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-27T16:03:16+07:00

**Trạng thái** — DRAFT · PENDING_OWNER_REVIEW · NOT_RUN.

## Official assignment

| Lượt | Plan Detail | Requirement | Task | Notebook | Nhận → giao |
|---|---|---|---|---|---|
| M01 | [Nhật · Environment Foundation & Configuration](plan_detail_nhat_m01.md) | B01A | T01.1–T01.5 | N00–N02 | Thiết kế đã duyệt → H01 |
| M02 | [Minh · Q-table & Exploration](plan_detail_minh_m02.md) | B01B, C03 | T02.1–T02.7 | N03–N05 | H01 từ Nhật → H02 |
| M03 | [Viên · Q-learning](plan_detail_vien_m03.md) | B01C, C01 | T03.1–T03.8 | N06–N07 | H02 từ Minh → H03 |
| M04 | [Lạc · SARSA](plan_detail_lac_m04.md) | B02A, C02 | T04.1–T04.7 | N08–N09 | H03 từ Viên → H04 |
| M05 | [Thường · Evaluation, Comparison & Integration](plan_detail_thuong_m05.md) | B02B, B02C, C04, C05 | T05.1–T05.10 | N10–N15 | H04 từ Lạc → FINAL |

## Cách sử dụng

Năm hồ sơ ở trạng thái **DRAFT · NOT_RUN** để từng người review. Chỉ triển khai một lượt tại một thời điểm. Mỗi người nhận phiên bản tích lũy, tự viết source, test và phần notebook của mình rồi chuyển cho người kế tiếp.

1. Bắt đầu từ M01. Các lượt sau chỉ bắt đầu khi mốc liền trước được nghiệm thu.
2. Duyệt Plan Detail cá nhân, kiểm tra lại Git và lập pre-process theo trạng thái thực tế. Đường dẫn pre-process chờ DEC06.
3. Sau khi duyệt pre-process mới triển khai. Chạy test và notebook từ đầu tới hết khối của mình.
4. Ghi revision, file, lệnh, output, lỗi còn mở và bên nhận. Nếu thiếu bằng chứng, giữ nguyên mốc.

## Phân biệt kết quả cá nhân và kết quả nhóm

- Minh trả lời C03 bằng lịch ε. Viên và Lạc tự chạy trainer ở N07 và N09, mỗi người khởi tạo Q mới.
- Thường nhận H04, triển khai runner và đọc kết quả chính thức từ N10. Không cộng lượt minh họa vào 20 khóa so sánh.
- [Ma trận truy vết](../../../plan_overview/lab/lab2/plan_overview.md#sec-17) quản lý 37 task. [Kế hoạch kiểm chứng](../../../plan_overview/lab/lab2/plan_overview.md#sec-15) định nghĩa 33 ca, trong đó một số ca dùng chung giữa các module.

Khung hiện có tại [src/lab/lab_2](../../../../../src/lab/lab_2/README.md). Tên file Python và notebook trong các hồ sơ là thiết kế dự kiến.

## Đối chiếu trước khi nhận việc

Đọc [đề và mục tiêu](../../../plan_overview/lab/lab2/plan_overview.md#sec-01) → [hợp đồng dữ liệu](../../../plan_overview/lab/lab2/plan_overview.md#sec-04) → hồ sơ cá nhân → [kiểm chứng](../../../plan_overview/lab/lab2/plan_overview.md#sec-15) → [nghiệm thu](../../../plan_overview/lab/lab2/plan_overview.md#sec-19). Phân công giữ nguyên. Tham số, API, lệnh chạy và vị trí lưu chờ duyệt theo [DEC01–DEC08](../../../plan_overview/lab/lab2/plan_overview.md#sec-16).

| Bên nhận | Phép thử ngay khi nhận | Khi chưa khớp |
|---|---|---|
| Minh | Từ H01 tạo hai env độc lập, đọc D01, dựng lại D02 | Nhật kiểm tra config, wrapper và phiên bản RNG |
| Viên | Từ H02 thử phân phối hòa điểm, biên decay và history W = 2 | Minh kiểm tra F04–F05 trước training |
| Lạc | Từ H03 tính lại V03, kiểm tra mốc D08 cuối và D09 | Viên xử lý sai target hoặc alias mảng |
| Thường | Từ H04 so chuỗi action TC16, kiểm tra D09 hai trainer cùng schema | Giao lại chủ trainer sai, giữ riêng Q của từng lượt |
| Nhóm | Từ FINAL tính lại một cặp K08, một cặp K09 và một cửa sổ trên mỗi hình | Truy D13 → D09/D10 → D07/D08 trước khi kết luận |

Phiếu bàn giao ghi người giao và nhận, revision, cấu hình, lệnh, kết quả từng TC, output notebook, lỗi còn mở và quyết định nhận hay trả. Khi lỗi liên quan D01–D13, Nhật điều phối bên ghi và bên đọc kiểm tra lại ca phụ thuộc. Một mốc chỉ có tài liệu vẫn là NOT_RUN.

## Bằng chứng cần tìm khi đọc bài

- N02–N05 trình bày bản đồ, Q-table và hai lịch ε. N06–N09 minh họa sự khác nhau của hai target trên cùng dữ liệu và trả lời C01–C03.
- N10–N12 dùng phiên đủ 20 khóa, tách training với greedy. N13–N14 trả lời C04–C05. N15 kết luận theo [ba mục tiêu Bài 1](../../../plan_overview/lab/lab2/plan_overview.md#evidence-b1). Nếu thiếu chuẩn đối chiếu, ghi rõ giới hạn của kết luận tối ưu.
- Chỉ số trong PDF là yêu cầu học thuật. Năm seed, hai decay cụ thể, số episode, tie-break và cách bootstrap timeout thuộc thiết kế đề xuất của nhóm.
