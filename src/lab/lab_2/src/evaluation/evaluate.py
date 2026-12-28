"""Evaluate a frozen policy with independent environment and tie-breaking seeds."""

import numpy as np

from ..contracts import EpisodeResult, SeedSchedule
from ..policies.epsilon_greedy import choose_action


def evaluate_greedy(env, q: np.ndarray, seeds: SeedSchedule, *, on_episode=None):
    """Return D06 in seed order. The caller owns and closes env."""
    table = np.array(q, dtype=float, copy=True)
    if table.shape != (env.observation_space.n, env.action_space.n) or not np.isfinite(table).all():
        raise ValueError("Q must be finite and match the environment")
    table.setflags(write=False)
    results = []
    pairs = zip(seeds.eval_env_seeds, seeds.eval_policy_seeds, strict=True)
    for index, (env_seed, policy_seed) in enumerate(pairs, 1):
        state, _ = env.reset(seed=env_seed)
        rng = np.random.RandomState(policy_seed)
        steps = 0
        total = 0.0
        while True:
            action = choose_action(table, int(state), 0.0, rng)
            state, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            total += float(reward)
            if terminated or truncated:
                break
        outcome = ("goal" if total == 1 else "hole") if terminated else "timeout"
        row = EpisodeResult(index, total, steps, bool(terminated), bool(truncated), outcome)
        results.append(row)
        if on_episode is not None:
            on_episode(row)
    return tuple(results)
