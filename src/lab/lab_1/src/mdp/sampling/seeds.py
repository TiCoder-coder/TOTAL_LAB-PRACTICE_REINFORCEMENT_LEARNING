"""Deterministic seed scheduling for transition sampling."""

from __future__ import annotations

import hashlib

import numpy as np

from ....config.dynamic_programming_config import DPConfig
from ....config.environment_config import EnvironmentConfig
from ...contracts import EpisodeSeeds, SeedSchedule


def stable_identifier(value: str) -> int:
    """Ánh xạ tên stream/env thành số nguyên 32-bit ổn định để tạo seed.

    Args:
        value: str — tên seed stream hoặc env_id cần băm.

    Workflow:
        1. Mã hóa value sang UTF-8 rồi băm bằng hashlib.sha256.
        2. Lấy 4 byte đầu của digest, đọc theo thứ tự big-endian không dấu để
           được số nguyên 32-bit; không dùng hash() của Python vì thứ tự băm
           ngẫu nhiên giữa các lần chạy, bảo đảm seed tái lập được.

    Returns:
        int — số nguyên không âm trong [0, 2**32), tất định theo value.
    """
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def build_seed_schedule(
    environment_config: EnvironmentConfig,
    config: DPConfig,
    env_id: str,
    episode_count: int,
) -> SeedSchedule:
    """Sinh cặp (reset_seed, action_seed) tất định cho random-policy sampling.

    Args:
        environment_config: EnvironmentConfig — chứa master_seed chung của nhóm.
        config: DPConfig — lấy sampling_seed_stream_name để tách stream.
        env_id: str — tên môi trường đích, góp phần phân biệt seed giữa env.
        episode_count: int — số episode cần cấp seed.

    Workflow:
        1. Tạo np.random.SeedSequence từ bộ ba [master_seed,
           stable_identifier(stream_name), stable_identifier(env_id)] để mỗi
           stream/env có nhánh seed độc lập nhưng vẫn tái lập từ master seed.
        2. Sinh 2 * episode_count số uint32: phần đứng chẵn dùng cho reset env,
           phần đứng lẻ dùng cho RNG chọn action của policy.
        3. Ghép từng cặp kế tiếp thành EpisodeSeeds(reset_seed, action_seed),
           đảm bảo reset RNG và action RNG không trùng nhau.
        4. Đóng gói thành SeedSchedule với policy_id="random" và
           stream_name lấy từ config để run_episodes kiểm tra tính nhất quán.

    Returns:
        SeedSchedule — lịch trình seed có environment_id, policy_id,
            stream_name và episode_seeds: tuple[EpisodeSeeds, ...].
    """
    seed_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            stable_identifier(config.sampling_seed_stream_name),
            stable_identifier(env_id),
        ]
    )
    generated = seed_sequence.generate_state(2 * episode_count, dtype=np.uint32)
    episode_seeds = tuple(
        EpisodeSeeds(reset_seed=int(generated[index]), action_seed=int(generated[index + 1]))
        for index in range(0, len(generated), 2)
    )
    return SeedSchedule(
        environment_id=env_id,
        policy_id="random",
        stream_name=config.sampling_seed_stream_name,
        episode_seeds=episode_seeds,
    )


def episode_budget(episodes_per_environment: int, cap: int) -> int:
    """Tính số episode đủ lớn để collection chạm đến sampling_hard_cap.

    Args:
        episodes_per_environment: int — số episode tối thiểu muốn chạy.
        cap: int — giới hạn số transition sampling_hard_cap.

    Workflow:
        1. Từ chối episodes_per_environment <= 0 bằng ValueError.
        2. Chọn max(episodes_per_environment, cap): mỗi episode CartPole tối đa
           500 bước nên cần ít nhất cap/500 episode để có cơ hội đạt đủ mẫu;
           lấy max giúp không bị dừng sớm trước khi chạm cap.

    Returns:
        int — số episode sẽ truyền vào build_seed_schedule.
    """
    if episodes_per_environment <= 0:
        raise ValueError("episodes_per_environment must be positive")
    return max(episodes_per_environment, cap)
