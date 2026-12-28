# Evaluation — Metrics và protocol

- **Motivation/Background**: Return trung bình đơn lẻ không đủ mô tả chất lượng policy.
- **Purpose**: Chuẩn hóa evaluation episodes, success rate, return và reproducibility.
- **Overview Pipeline**: Policy + environment → rollouts → episode records → aggregate metrics → comparison.
- **Detailed Plan**: Common seeds, mean/std, success, episode length, confidence interpretation và artifact metadata.
- **References**: [`../README.md`](../README.md), [`../../config/README.md`](../../config/README.md).
- **Created**: 2026-12-27
- **Last Updated**: 2026-12-28T20:26:56+07:00

[evaluate.py](evaluate.py) chạy greedy với ε = 0 và Q cố định. Khi hòa, chọn ngẫu nhiên với phân phối đều giữa các action cực đại. Xem [test](../../__tests__/test_evaluation.py) cho ba kết quả về đích, rơi hố và hết thời gian.
