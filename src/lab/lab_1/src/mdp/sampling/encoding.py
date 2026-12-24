"""Conversion of raw environment transitions into discretized records."""

from __future__ import annotations

from ...contracts import RawTransition, TransitionRecord
from ..discretization import StateDiscretizer


def encode_transitions(
    raw: list[RawTransition],
    discretizer: StateDiscretizer,
) -> tuple[TransitionRecord, ...]:
    """Chuyển transition thô từ environment sang bản ghi rời rạc (s, a, r, s').

    Args:
        raw: list[RawTransition] — các transition thô do transition sink gom được
            trong lúc chạy episode, còn chứa observation liên tục.
        discretizer: StateDiscretizer — bộ rời rạc hóa canonical của H03,
            cung cấp encode() và terminal_index = N.

    Workflow:
        1. Lấy terminal_index = N từ discretizer làm sentinel hấp thụ.
        2. Duyệt raw theo thứ tự thời gian với sample_id tăng dần từ 0:
           - Mã hóa observation bằng discretizer.encode() → state_index ∈ [0, N).
           - Nếu terminated = True thì gán next_state_index = N và không encode
             next_observation nữa, phản ánh đúng terminal không có continuation.
           - Nếu chỉ truncated = True (terminated = False) thì vẫn encode
             next_observation thành ordinary state để bootstrap ở bước planning.
           - Giữ nguyên reward, action, terminated, truncated, episode_index,
             step_index từ RawTransition; sampler không sửa reward của env.
        3. Gom từng bản ghi thành TransitionRecord và trả về tuple theo đúng
           thứ tự thu để coverage và checkpoint tính trên tiền tố được nhất quán.

    Returns:
        tuple[TransitionRecord, ...] — chuỗi transition đã rời rạc hóa, sẵn sàng
            cho compute_coverage và estimate_empirical_mdp.
    """
    terminal_index = discretizer.terminal_index
    records = []
    for sample_id, transition in enumerate(raw):
        state_index = discretizer.encode(transition.observation)
        if transition.terminated:
            next_state_index = terminal_index
        else:
            next_state_index = discretizer.encode(transition.next_observation)
        records.append(
            TransitionRecord(
                state_index=state_index,
                action_index=transition.action,
                reward=transition.reward,
                next_state_index=next_state_index,
                terminated=transition.terminated,
                truncated=transition.truncated,
                episode_index=transition.episode_index,
                step_index=transition.step_index,
                sample_id=sample_id,
            )
        )
    return tuple(records)
