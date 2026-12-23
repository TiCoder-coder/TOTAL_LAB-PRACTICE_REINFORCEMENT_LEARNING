import matplotlib

matplotlib.use("Agg")

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.dynamic_programming_config import DPConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.config.evaluation_config import EvaluationConfig
from src.lab.lab_1.src.dynamic_programming.policy_iteration import policy_iteration
from src.lab.lab_1.src.dynamic_programming.value_iteration import value_iteration
from src.lab.lab_1.src.evaluation.evaluate_rollouts import compare_policies
from src.lab.lab_1.src.mdp.discretization import build_discretizer
from src.lab.lab_1.src.mdp.empirical_model import (
    estimate_empirical_mdp,
    validate_empirical_mdp,
)
from src.lab.lab_1.src.mdp.sampling import collect_transitions


def test_sampling_to_planning_to_evaluation_pipeline() -> None:
    environment_config = EnvironmentConfig(env_ids=("CartPole-v1",))
    discretizer = build_discretizer(DiscretizationConfig(bins=(3, 3, 3, 3)))
    dp_config = DPConfig(
        gamma=0.99,
        sampling_checkpoints=(50, 100),
        sampling_hard_cap=300,
        vi_tolerance=1e-6,
        pi_max_outer_iterations=5,
        pi_evaluation_tolerance=1e-8,
    )

    samples = collect_transitions(
        environment_config,
        discretizer,
        dp_config,
        episodes_per_environment=2,
    )
    assert samples.environment_id == "CartPole-v1"
    assert samples.spec_fingerprint == discretizer.fingerprint

    model = estimate_empirical_mdp(samples, discretizer)
    report = validate_empirical_mdp(model)
    assert report.is_valid, report.issues

    vi_result = value_iteration(model, dp_config)
    pi_result = policy_iteration(model, dp_config)
    assert vi_result.values.shape == pi_result.values.shape
    assert vi_result.policy.shape[0] == model.num_states + 1

    evaluation_config = EvaluationConfig(
        episodes_per_policy=2,
        rolling_window=2,
        policy_ids=("baseline_rnd", "solver_vi", "solver_pi"),
    )
    comparison = compare_policies(
        model,
        vi_result,
        pi_result,
        discretizer,
        environment_config,
        dp_config,
        evaluation_config,
    )
    assert {evaluation.policy_id for evaluation in comparison.evaluations} == {
        "baseline_rnd",
        "solver_vi",
        "solver_pi",
    }
    for evaluation in comparison.evaluations:
        assert len(evaluation.episodes) == 2
        assert evaluation.summary.episode_count == 2
        assert evaluation.summary.mean_return >= 0.0
    assert comparison.comparison_summary
