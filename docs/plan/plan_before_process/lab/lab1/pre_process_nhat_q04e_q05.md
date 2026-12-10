# PRE-PROCESS PLAN - M05 FINAL INTEGRATION (LAB 1)

SESSION_ID: 2026-12-10-m05-lab1-final
DATE: 2026-12-10
TASK_ID: LAB1_M05_FINAL_IMPLEMENTATION_AND_COMPLETE_LAB_ACCEPTANCE
OWNER: Nhat (M05)
REQUIREMENT_IDS: Q04E, Q05
MEMBER_ID: M05

## ACTUAL_REPOSITORY_ROOT

/Users/voanhnhat-ticoder-coder/Documents/REINFORCEMENT_LEARNING/LAB&PARACTICE_REINFORCEMENT_LEARNING

## ACTUAL_BRANCH

lab1.v4 (working tree had a modified notebook before this session)

## OBSERVED_WORKING_TREE

All Lab 1 source modules from M01-M04 present. Notebook contained N00-N10 with stale Windows-produced outputs (Python 3.12.10, Windows interpreter path) and no N11-N13.

## GOVERNANCE_REFERENCES

- docs/rule_for_human&AI/rule_code/rule_code.md
- docs/rule_for_human&AI/architecture_rule/architecture_rule.md
- docs/rule_for_human&AI/architecture_rule/flow_to_code_architecture.md
- docs/rule_for_human&AI/working_rule_between_human&Agent/working_rule.md
- docs/rule_for_human&AI/rule_for_agent_write_test_case/workflow&rule_to_write&run_test_case.md
- docs/agent-signatures/CURSOR_AGENT_ACKNOWLEDGEMENT.md
- MASTER_PLAN_REFERENCE: docs/plan/plan_overview/lab/lab1/plan_overview.md

## UPSTREAM_HANDOFF_STATUS

- H01 environment: source present and runtime-verified in this session.
- H02 random agent and episode runner: source present and runtime-verified.
- H03 discretization: source present and runtime-verified (10000 states, terminal sentinel 10000).
- H04 sampling and empirical model: source present and runtime-verified (200000 transitions, 1103 known rows).
- H05 VI and PI: source present and runtime-verified (both converged).

## CURRENT_ENVIRONMENT

- Initial: venv/ with Python 3.10.11 (incompatible with numpy==2.5.5, which requires Python >= 3.12).
- Available interpreters on machine: 3.10.11, 3.11.17, 3.14.8 (Homebrew). Python 3.12 was not installed.
- Selected: /opt/homebrew/bin/python3.14 (Python 3.14.8), architecture arm64.

## ENVIRONMENT_RECOVERY_PLAN

1. Preserve the existing venv/ (Python 3.10) untouched.
2. Create .venv/ with Python 3.14 (gitignored by the existing .venv/ rule).
3. Install src/lab/lab_1/requirements.txt unchanged.
4. Install notebook execution tooling (ipykernel, nbclient, nbformat) in .venv.
5. Verify pip check, imports, and canonical environment factory.
6. Register an isolated Lab 1 kernel pointing at .venv interpreter.

## EXACT_AUTHORIZED_WRITE_SET

- src/lab/lab_1/config/evaluation_config.py (new)
- src/lab/lab_1/src/evaluation/policy_adapter.py (new)
- src/lab/lab_1/src/evaluation/evaluate_rollouts.py (new)
- src/lab/lab_1/src/evaluation/metrics.py (additive only)
- src/lab/lab_1/src/visualization/comparison_plots.py (new)
- src/lab/lab_1/src/contracts.py (additive: EvaluationResult, ComparisonResult)
- src/lab/lab_1/src/mdp/discretization.py (additive: encode_readonly)
- src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb
- docs/plan/plan_before_process/lab/lab1/pre_process_nhat_q04e_q05.md (this file)
- docs/plan/plan_detail/lab/lab1/plan_detail_nhat_q04e_q05.md
- docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md
- docs/plan/plan_overview/lab/lab1/plan_overview.md (appended M05 update only)

## PROTECTED_FILES

All M01-M04 source modules and their algorithms, environment IDs, reward mode, horizon, discretization ranges/bins/indexing, sampling strategy and budgets, transition estimation, terminal/unknown semantics, Bellman equations, gamma and solver tolerances. No upstream algorithm was rewritten.

## ORDERED_OPERATIONS

1-6: read governance, plan, source, notebook.
7-11: environment audit, root cause, recovery, installation, kernel.
12-17: M05 source implementation and validation.
18-22: notebook N11-N13 integration and clean-kernel execution.
23-26: output inspection and evidence-based answers.
27-31: persistence, traceability, documentation, handoff.

## ALLOWED_VERIFICATION

Import checks, runtime smoke checks, full clean-kernel notebook execution. No formal test suite execution (not authorized).

## STOP_CONDITIONS

Rule conflict, upstream regression, dependency resolution failure, notebook error not explained by M05 code, need for scope expansion.

## RECOVERY_PLAN

Preserve exact traceback, classify failure, minimal fix inside authorized scope, re-run full notebook from clean kernel.

## APPROVAL_REFERENCE

Owner directive in this session: MASTER PROMPT for LAB1_M05_FINAL_IMPLEMENTATION_AND_COMPLETE_LAB_ACCEPTANCE, explicitly instructing to proceed with P00-P31.

## STATUS

APPROVED_BY_OWNER_DIRECTIVE - EXECUTED
