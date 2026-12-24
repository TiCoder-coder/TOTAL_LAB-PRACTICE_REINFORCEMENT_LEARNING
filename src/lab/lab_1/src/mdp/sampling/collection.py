"""Transition collection from environments under a hard sample cap."""

from __future__ import annotations

from datetime import datetime, timezone

from ....config.dynamic_programming_config import DPConfig
from ....config.environment_config import EnvironmentConfig
from ...agents.random_agent import make_random_policy
from ...contracts import RawTransition, RunMetadata, SamplingResult
from ...environments.inspection import get_runtime_report
from ...experiments.episode_runner import run_episodes
from ..discretization import StateDiscretizer
from .coverage import compute_coverage
from .encoding import encode_transitions
from .seeds import build_seed_schedule, episode_budget


class _SampleCapReached(Exception):
    """Raised by the transition sink to stop collection at the hard cap."""


def _run_metadata(
    target_env: str,
    discretizer: StateDiscretizer,
    config: DPConfig,
    schedule,
    cutoff: bool,
) -> RunMetadata:
    runtime_report = get_runtime_report()
    return RunMetadata(
        run_id=f"sampling-{discretizer.fingerprint[:16]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        python_version=runtime_report.python_version,
        library_versions=runtime_report.observed_versions,
        configuration={
            "gamma": config.gamma,
            "sampling_hard_cap": config.sampling_hard_cap,
            "sampling_checkpoints": config.sampling_checkpoints,
            "seed_stream_name": config.sampling_seed_stream_name,
        },
        configuration_fingerprint=config.fingerprint(),
        seed_streams={
            config.sampling_seed_stream_name: tuple(
                seed for seeds in schedule.episode_seeds for seed in (seeds.reset_seed, seeds.action_seed)
            )
        },
        environment_ids=(target_env,),
        execution_status="completed_with_cutoff" if cutoff else "completed",
        stop_reason="sample_cap_reached" if cutoff else "episode_budget_exhausted",
        source_revision=None,
    )


def collect_transitions(
    environment_config: EnvironmentConfig,
    discretizer: StateDiscretizer,
    config: DPConfig,
    env_id: str | None = None,
    episodes_per_environment: int = 100,
) -> SamplingResult:
    """Pipeline hoàn chỉnh xây dựng tập transition mẫu từ môi trường cho Q04C.

    Args:
        environment_config: EnvironmentConfig — env_ids và master_seed dùng chung.
        discretizer: StateDiscretizer — bộ rời rạc hóa đã build từ H03, mang
            num_states, terminal_index và spec_fingerprint.
        config: DPConfig — sampling_hard_cap, sampling_checkpoints,
            sampling_seed_stream_name; các tham số planning không dùng ở bước này.
        env_id: str | None = None — env đích; mặc định environment_config.env_ids[0].
        episodes_per_environment: int = 100 — số episode tối thiểu trước khi xét cap.

    Workflow:
        1. Chọn target_env và tính episode_budget(episodes_per_environment,
           sampling_hard_cap); dựng SeedSchedule tất định bằng build_seed_schedule
           để tách luồng seed `sampling` khỏi baseline và validation.
        2. Khởi tạo Random Policy qua make_random_policy(2 nếu CartPole-v1,
           ngược lại 3) — đúng policy_id="random" mà SeedSchedule kỳ vọng.
        3. Định nghĩa sink nhận từng RawTransition do runner phát ra: append vào
           danh sách raw; nếu len(raw) đã đạt sampling_hard_cap thì raise
           _SampleCapReached để dừng ngay giữa episode, không tạo transition
           giả và không nối trạng thái sau reset của episode kế tiếp.
        4. Gọi run_episodes(target_env, policy, environment_config, schedule,
           transition_sink=sink). Bên trong, run_episodes tạo env qua factory,
           lặp từng EpisodeSeeds, reset bằng reset_seed, cấp action RNG riêng,
           gọi env.step(), phát RawTransition cho sink ngay trong cùng bước,
           và luôn env.close() trong finally; ngoài ra bắt _SampleCapReached để
           chuyển collection_cutoff = True thay vì để exception thoát ra.
        5. Gọi encode_transitions(raw, discretizer) → tuple[TransitionRecord, ...]:
           observation/next_observation thành state_index/next_state_index C-order,
           terminated → sentinel N, truncated-only → ordinary state, gán sample_id.
        6. Gọi compute_coverage(records, discretizer, policy.action_count, config)
           để có unique states/pairs/edges, visits stats, termination/truncation,
           clipping và checkpoint_coverage; đồng thời _run_metadata ghi runtime
           report, configuration fingerprint, seed streams và execution_status
           ("completed_with_cutoff" nếu cắt cap, ngược lại "completed").
        7. Đóng gói toàn bộ thành SamplingResult, giữ spec_fingerprint từ
           discretizer để bước estimate_empirical_mdp kiểm tra khớp spec.

    Returns:
        SamplingResult — chứa transitions: tuple[TransitionRecord, ...],
            coverage: CoverageDiagnostics, spec_fingerprint: str,
            environment_id: str, sample_cap: int, collection_cutoff: bool,
            run_metadata: RunMetadata; đầu vào trực tiếp của N07.
    """
    target_env = env_id if env_id is not None else environment_config.env_ids[0]
    episode_count = episode_budget(episodes_per_environment, config.sampling_hard_cap)
    schedule = build_seed_schedule(environment_config, config, target_env, episode_count)
    policy = make_random_policy(2 if target_env == "CartPole-v1" else 3)

    raw: list[RawTransition] = []

    def sink(transition: RawTransition) -> None:
        if len(raw) >= config.sampling_hard_cap:
            raise _SampleCapReached
        raw.append(transition)

    cutoff = False
    try:
        run_episodes(target_env, policy, environment_config, schedule, transition_sink=sink)
    except _SampleCapReached:
        cutoff = True

    records = encode_transitions(raw, discretizer)
    coverage = compute_coverage(records, discretizer, policy.action_count, config)
    metadata = _run_metadata(target_env, discretizer, config, schedule, cutoff)
    return SamplingResult(
        transitions=records,
        coverage=coverage,
        spec_fingerprint=discretizer.fingerprint,
        environment_id=target_env,
        sample_cap=config.sampling_hard_cap,
        collection_cutoff=cutoff,
        run_metadata=metadata,
    )
