"""Training history validation and rolling goal-rate aggregation."""

from __future__ import annotations

from collections.abc import Iterable

from ..contracts import CurveSeries, RunKey, TrainingRow


def validate_history(history: Iterable[TrainingRow], run_key: RunKey | None = None) -> tuple[TrainingRow, ...]:
    """Kiểm tra training history đúng RunKey và đánh số episode liên tục từ 1.

    Args:
        history: Iterable[TrainingRow] — các dòng kết quả episode theo thứ tự thời gian.
        run_key: RunKey | None = None — khóa bắt buộc nếu được cung cấp; mọi dòng
            phải khớp khóa này.

    Workflow:
        1. Chuyển history thành tuple để giữ nguyên thứ tự đầu vào khi báo lỗi.
        2. Nếu rỗng, trả tuple rỗng (được phép với history mẫu chưa chạy).
        3. Xác định khóa kỳ vọng từ run_key hoặc dòng đầu tiên; kiểm tra từng
           dòng là TrainingRow, có run_key đúng và result.episode bằng vị trí
           thứ tự 1..E, báo rõ vị trí và khóa sai thay vì nội suy.
        4. Kiểm tra epsilon_used hữu hạn trong [0, 1] trên từng dòng.
        5. Trả tuple các TrainingRow đã kiểm chứng.

    Returns:
        tuple[TrainingRow, ...] — history hợp lệ, giữ nguyên thứ tự.
    """
    rows = tuple(history)
    if not rows:
        return rows
    expected_key = run_key if run_key is not None else rows[0].run_key
    if not isinstance(expected_key, RunKey):
        raise ValueError("run_key must be a RunKey")
    for index, row in enumerate(rows, 1):
        if not isinstance(row, TrainingRow):
            raise ValueError(f"history position {index} is not a TrainingRow")
        if row.run_key != expected_key:
            raise ValueError(f"run_key mismatch at history position {index}: {row.run_key} != {expected_key}")
        if row.result.episode != index:
            raise ValueError(f"episode sequence broken at position {index}: got {row.result.episode}")
        if isinstance(row.epsilon_used, bool) or not isinstance(row.epsilon_used, (int, float)):
            raise ValueError(f"invalid epsilon_used at position {index}")
        if row.epsilon_used != row.epsilon_used or row.epsilon_used < 0 or row.epsilon_used > 1:
            raise ValueError(f"epsilon_used outside valid range at position {index}")
    return rows


def summarize(history: Iterable[TrainingRow], window: int) -> CurveSeries:
    """Tính tỉ lệ về đích trung bình trên cửa sổ trượt có độ dài window.

    Args:
        history: Iterable[TrainingRow] — training history đã hoàn thành của đúng
            một RunKey, episode liên tục từ 1 đến E.
        window: int — độ dài cửa sổ W, số nguyên dương không vượt E.

    Workflow:
        1. Gọi validate_history để từ chối dòng sai kiểu, sai RunKey, trùng hoặc
           thiếu episode, giữ nguyên thứ tự khi báo lỗi.
        2. Xác định E = len(rows), kiểm tra window là int dương (không phải bool)
           và window <= E; từ chối W > E.
        3. Chuyển outcome thành chỉ báo về đích 1 nếu "goal", ngược lại 0
           (hole và timeout đều không tính thắng).
        4. Cộng dồn W phần tử đầu để được điểm đầu tiên tại ending_episode = W,
           sau đó mỗi bước kế tiếp cộng phần tử mới và trừ phần tử rời cửa sổ,
           tạo đúng E - W + 1 điểm.
        5. Đóng gói cùng run_key của history và window thành CurveSeries; không
           nối hai seed khác nhau.

    Returns:
        CurveSeries — run_key, window, ending_episodes: tuple[int, ...] và
            win_rates: tuple[float, ...], mỗi chuỗi độ dài E - W + 1.
    """
    rows = validate_history(history)
    if type(window) is not int or window <= 0:
        raise ValueError("window must be a positive integer")
    episode_count = len(rows)
    if window > episode_count:
        raise ValueError("window exceeds history length")
    run_key = rows[0].run_key
    outcomes = [1.0 if row.result.outcome == "goal" else 0.0 for row in rows]
    total = sum(outcomes[:window])
    ending_episodes = [window]
    win_rates = [total / window]
    for episode in range(window + 1, episode_count + 1):
        total += outcomes[episode - 1] - outcomes[episode - 1 - window]
        ending_episodes.append(episode)
        win_rates.append(total / window)
    return CurveSeries(
        run_key=run_key,
        window=window,
        ending_episodes=tuple(ending_episodes),
        win_rates=tuple(win_rates),
    )
