# Architecture — Reinforcement Learning

- **Motivation/Background**: Repository `LAB&PARACTICE_REINFORCEMENT_LEARNING` chứa nhiều Lab RL; Lab 1 đã có source, config, notebook và tests. Cần một nơi tổng hợp kiến trúc as-built để reviewer và maintainer tra cứu độc lập, tách khỏi tài liệu kế hoạch mang tính lịch sử.
- **Purpose**: Mô tả kiến trúc đang thực sự tồn tại trong source, kèm quy tắc phụ thuộc và sơ đồ trực quan.
- **Overview Pipeline**: Đọc source thực tế, đối chiếu `architecture_rule.md`, sau đó mô tả trạng thái as-built.
- **Detailed Plan**: §1 Phạm vi; §2 Tài liệu trong thư mục này; §3 Tổng quan ranh giới; §4 Quy tắc phụ thuộc; §5 Tài liệu liên quan.
- **References**: [ADR index](adr/README.md), [architecture_rule.md](../rule_for_human%26AI/architecture_rule/architecture_rule.md), [flow_to_code_architecture.md](../rule_for_human%26AI/architecture_rule/flow_to_code_architecture.md).
- **Created**: 2026-12-10T16:22:15+07:00
- **Last Updated**: 2026-12-22T23:39:00+07:00

---

[STATUS: ACTIVE]

## 1. PHẠM VI

Tài liệu trong thư mục này mô tả **kiến trúc đang được xây dựng** của repository `REINFORCEMENT_LEARNING`. Đây là tài liệu động: được cập nhật khi source thay đổi.

Tài liệu lịch sử và thiết kế không nằm ở đây:

| Tài liệu | Vị trí | Vai trò |
|---|---|---|
| Kế hoạch Lab 1 | `docs/plan/plan_overview/lab/lab1/plan_overview.md` | Bản thiết kế, giữ nguyên lịch sử |
| Pre-process plan | `docs/plan/plan_before_process/` | Phạm vi nhiệm vụ đã được Owner duyệt |
| Quy tắc kiến trúc | `docs/rule_for_human&AI/architecture_rule/architecture_rule.md` | Governance bắt buộc |

## 2. TÀI LIỆU TRONG THƯ MỤC NÀY

| Tài liệu | Nội dung |
|---|---|
| [README.md](README.md) | Trang này — phạm vi, ranh giới, quy tắc phụ thuộc |
| [adr/](adr/README.md) | Architecture Decision Records |

## 3. TỔNG QUAN RANH GIỚI

Repository tổ chức theo Lab, mỗi Lab độc lập:

```text
src/lab/lab_1/     Lab 1 đã triển khai: config, src, notebook, tests
src/lab/lab_2/     Placeholder
src/lab/lab_3/     Placeholder
src/lab/lab_4/     Placeholder
src/coursework/    Khu vực coursework dự phòng
src/presentation/  Khu vực presentation dự phòng
libs/shared/       Thư viện dùng chung dự phòng
docs/              Plans, bugs, ADR, governance
tests/             Test cấp repository (placeholder)
```

Trong Lab 1, source được phân tầng:

```text
config/  ->  contracts.py  ->  environments/ agents/ mdp/ dynamic_programming/
                             ->  experiments/
                             ->  evaluation/ visualization/
                             ->  notebook/
```

Ranh giới giữa các tầng được quy định tại [architecture_rule.md](../rule_for_human%26AI/architecture_rule/architecture_rule.md).

## 4. QUY TẮC PHỤ THUỘC

Dependency direction chỉ hướng xuống:

```text
Configuration  <-  Contracts  <-  Core  <-  Experiments  <-  Evaluation/Visualization  <-  Notebook
```

Quy tắc chi tiết, kèm danh sách forbidden dependencies, nằm tại `architecture_rule.md` §2.2.

## 5. TÀI LIỆU LIÊN QUAN

- [architecture_rule.md](../rule_for_human%26AI/architecture_rule/architecture_rule.md)
- [flow_to_code_architecture.md](../rule_for_human%26AI/architecture_rule/flow_to_code_architecture.md)
- [Lab 1 report](../../src/lab/lab_1/README.md)
- [Root README](../../README.md)
