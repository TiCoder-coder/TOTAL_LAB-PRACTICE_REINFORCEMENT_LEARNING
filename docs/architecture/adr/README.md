# Architecture Decision Records — Reinforcement Learning

- **Motivation/Background**: Ranh giới module, quyền sở hữu configuration và chiến lược phụ thuộc trong `REINFORCEMENT_LEARNING` cần nơi lưu giữ quyết định kiến trúc dạng dài để tránh rò rỉ quyết định chỉ tồn tại trong lịch sử chat hoặc báo cáo tạm.
- **Purpose**: Ghi lại các quyết định kiến trúc đã được Owner phê duyệt, kèm bối cảnh, lý do, hệ quả và bằng chứng nguồn, để implementer và reviewer có thể tra cứu độc lập.
- **Overview Pipeline**: Tổng hợp từ `architecture_rule.md` và trạng thái source thực tế tại thời điểm ghi nhận.
- **Detailed Plan**: §1 Phạm vi và quy ước; §2 Danh mục ADR; §3 Quy trình cập nhật; §4 Tài liệu tham khảo.
- **References**: [architecture_rule.md](../../rule_for_human&AI/architecture_rule/architecture_rule.md), [flow_to_code_architecture.md](../../rule_for_human&AI/architecture_rule/flow_to_code_architecture.md), [architecture README](../README.md).
- **Created**: 2026-12-10T16:22:15+07:00
- **Last Updated**: 2026-12-22T23:39:00+07:00

---

[STATUS: ACTIVE]

## 1. PHẠM VI VÀ QUY ƯỚC

Mỗi ADR ghi nhận một quyết định kiến trúc có tác động lâu dài đến cấu trúc source, hướng phụ thuộc hoặc trách nhiệm sở hữu.

| Quy ước | Nội dung |
|---|---|
| **Bắt buộc** | Mỗi ADR có đủ các trường: Context, Decision, Rationale, Consequences, Trade-offs, Source Evidence, Implementation Status. |
| **Số hiệu** | `ADR-NNN` liên tục, không tái sử dụng số đã dùng. |
| **Trạng thái** | `APPROVED`, `EVIDENCE_RESOLVED_PENDING_OWNER_CONFIRMATION`, `SUPERSEDED`. Không tự ghi `APPROVED` cho quyết định chưa có Owner approval. |
| **Lịch sử** | ADR bị thay thế được giữ lại và chuyển sang trạng thái `SUPERSEDED`, không bị xoá. |

## 2. DANH MỤC ADR

Chưa có ADR riêng nào được ban hành cho repository này. Baseline kiến trúc hiện hành nằm trong `architecture_rule.md` và được ghi nhận như quyết định nền:

| ADR | Tiêu đề | Trạng thái |
|---|---|---|
| ADR-001 (dự kiến) | Layered module boundaries cho Lab source | Chưa ban hành |
| ADR-002 (dự kiến) | Configuration ownership theo dataclass | Chưa ban hành |

Không tạo liên kết tới ADR chưa tồn tại.

## 3. QUY TRÌNH CẬP NHẬT

1. Đọc ADR hiện hành liên quan trước khi đề xuất thay đổi kiến trúc.
2. Ghi quyết định mới dưới số kế tiếp; không sửa nội dung ADR đã ban hành để phản ánh trạng thái mới.
3. Khi một quyết định bị thay thế, tạo ADR mới và đánh dấu ADR cũ là `SUPERSEDED` với liên kết trỏ tới ADR mới.
4. Mọi ADR phải có `Source Evidence` trỏ tới tài liệu hoặc source thực tế trong repository.

## 4. TÀI LIỆU THAM KHẢO

- [architecture_rule.md](../../rule_for_human&AI/architecture_rule/architecture_rule.md)
- [flow_to_code_architecture.md](../../rule_for_human&AI/architecture_rule/flow_to_code_architecture.md)
- [Architecture README](../README.md)
- [Lab 1 report](../../../src/lab/lab_1/README.md)
