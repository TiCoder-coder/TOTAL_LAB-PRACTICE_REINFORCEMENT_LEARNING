# Lab 2 · Plan Detail · Điều phối năm thành viên

- **Motivation/Background**: Nhóm phát triển một phiên bản tích lũy theo thứ tự M01–M05.
- **Purpose**: Chọn đúng hồ sơ theo mốc đang làm và kiểm tra điều kiện chuyển lượt.
- **Overview Pipeline**: Nhật → Minh → Viên → Lạc → Thường → nghiệm thu.
- **Detailed Plan**: Phạm vi, thứ tự thực hiện, kiểm chứng và bàn giao theo Master Plan v0.6.
- **References**: [Master Plan](../../../plan_overview/lab/lab2/plan_overview.md) · [Quy trình](../../../../../.agents/rules/AGENT_AI.md) · [Quy chuẩn Markdown](../../../../../.agents/rules/MD_CONVENTION.md)
- **Created**: 2026-12-22T16:46:55+07:00
- **Last Updated**: 2026-12-22T16:46:55+07:00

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
