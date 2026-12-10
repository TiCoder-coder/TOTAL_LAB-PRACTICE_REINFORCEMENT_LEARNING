# DETAIL PLAN - M05 EVALUATION, COMPARISON AND ANALYSIS

DOCUMENT_ID: RL-LAB1-M05-DETAIL
VERSION: 1.0
OWNER: Nhat (M05)
REQUIREMENT_IDS: Q04E, Q05
OVERVIEW_REFERENCE: docs/plan/plan_overview/lab/lab1/plan_overview.md, Section 10
GOVERNANCE_REFERENCES: rule_code.md, architecture_rule.md, working_rule.md

## CURRENT_INSPECTED_BASELINE

- Environment: CartPole-v1, 4 continuous observations, 2 discrete actions, reward +1 per step, TimeLimit 500.
- Discretization: 10 bins per dimension, 10000 ordinary states, terminal sentinel 10000, C-order.
- Empirical model: 200000 transitions, 648 ordinary states, 1103 known state-action pairs, 4214 successor edges, 93.52% unsupported states.
- VI: converged, 1376 sweeps, residual 9.863e-07.
- PI: converged, 8 outer iterations, 14672 inner sweeps, residual 9.884e-09.

## PREREQUISITES

H01-H05 source handoffs; runtime-verified in this session.

## TARGET_FILES

- config/evaluation_config.py: EvaluationConfig (episode budget, seed stream names, policy identities, fallback strategy, rolling window, comparison tolerance, fingerprint).
- src/evaluation/policy_adapter.py: make_dp_policy, DiscretePolicyAdapter, policy_fingerprint.
- src/evaluation/evaluate_rollouts.py: compare_policies with fair seed protocol.
- src/evaluation/metrics.py: summarize_evaluation, build_comparison_table, comparison_summary, assemble_comparison, format_metric.
- src/visualization/comparison_plots.py: plot_mean_return_comparison, plot_return_distribution, plot_return_traces, plot_policy_comparison.

## API_SIGNATURES

- make_dp_policy(result: DPResult, model: EmpiricalMDP, discretizer: object, policy_id: str, action_count: int, fallback_strategy: str = "uniform_random") -> DiscretePolicyAdapter
- compare_policies(model, vi_result, pi_result, discretizer, environment_config, dp_config, evaluation_config) -> ComparisonResult
- plot_policy_comparison(result: ComparisonResult) -> tuple[Figure, Figure, Figure]

## CONFIGURATION_KEYS

- evaluation_policies: random, value_iteration, policy_iteration
- evaluation_episodes: 100 per policy
- fallback_strategy: uniform_random
- seed streams: evaluation (reset seeds shared), evaluation-action (per-policy action seeds)
- gamma and discretization reused from DPConfig and DiscretizationConfig (not redefined).

## THEORETICAL_BASIS

- Fair comparison: identical environment, reward, wrappers, horizon, episode budget and ordered reset seeds; independent action streams.
- Fallback frequency = fallback decisions / total decisions.
- Sample SD uses ddof=1; K=1 would be NOT_APPLICABLE.
- Planning convergence is distinct from fixed-policy episode performance.

## ALGORITHM_STEPS

1. Validate fingerprints (DPResult, model, discretizer) and gamma consistency.
2. Build Random, VI and PI policies.
3. Generate shared ordered reset seeds and per-policy action seeds.
4. Run 100 episodes per policy via the existing run_episodes.
5. Summarize episodes and fallback instrumentation.
6. Aggregate comparison table and summary deltas.
7. Plot mean comparison, distribution and traces.

## COMPLEXITY

O(K * T) environment stepping for K episodes with horizon T, plus O(N) per DP decision for discretization lookup.

## NOTEBOOK_CELL_CALLS

N11: EvaluationConfig, compare_policies, metrics table, three figures, planning diagnostics, Q04E answers.
N12: Q05-a to Q05-e.
N13: conclusion, limitations, reproducibility, references.

## FAILURE_CASES

- Fingerprint mismatch: hard error, no reshaping.
- Policy selects unsupported action: hard error at adapter construction.
- Different environment across policies: hard error.
- Nonconverged solver: recorded convergence flag, no relabeling as optimal.

## FUTURE_VERIFICATION

FV20-FV23: fingerprint compatibility, matched reset seeds, fallback accounting, clean-kernel notebook execution.

## ACCEPTANCE_CRITERIA

Three policies evaluated under one protocol, actual metrics recorded, no fabricated results, notebook executed end to end with zero errors.

## HANDOFF

H06 to the whole group.

## STATUS

IMPLEMENTED_AND_EXECUTED
