# Lab 2 · Configuration

- **Motivation/Background**: Các lượt sau cần cùng tham số và seed độc lập.
- **Purpose**: Mô tả cấu hình M01.
- **Overview Pipeline**: Validate config → derive seed streams → create environment.
- **Detailed Plan**: Mặc định, validation và consumer.
- **References**: [M01 Detail](../../../../docs/plan/plan_detail/lab/lab2/plan_detail_nhat_m01.md)
- **Created**: 2026-12-27T16:11:21+07:00
- **Last Updated**: 2026-12-27T16:11:21+07:00

[experiment_config.py](experiment_config.py) lưu lựa chọn 4×4, trượt bật, α, γ, ε, decay, ngân sách và seed. Hàm `build_seed_schedule` sinh bốn luồng độc lập theo seed-v1. Những giá trị này là cấu hình thí nghiệm đề xuất của nhóm.
