# Lab 1 — Foundations of Reinforcement Learning

- **Motivation/Background**: Lab 1 moves from agent–environment interaction and random baselines to finite MDP approximation and model-based planning. This document records the implementation and saved notebook evidence without changing experiment code or outputs.
- **Purpose**: Provide the canonical scientific report, architecture reference, onboarding guide, reproducibility instructions, evidence-backed results and documentation map for Lab 1.
- **Overview Pipeline**: Inspect environments → establish Random baseline → discretize CartPole → estimate an empirical MDP → solve with Value/Policy Iteration → compare policies in held-reset-seed rollouts → analyze limitations.
- **Detailed Plan**: Project identity; problem/objectives; architecture/theory; installation/execution/config/API; methodology/results/Q&A; tests/reproducibility/limitations; extensions/documentation map/references.
- **References**: [`Lab 1 master plan`](../../../docs/plan/plan_overview/lab/lab1/plan_overview.md), [`official notebook`](./notebook/lab1_reinforcement_learning_baseline.ipynb), Gymnasium, NumPy, Matplotlib, Jupyter and Sutton–Barto references in §27.
- **Created**: 2026-12-10T15:34:29+07:00
- **Last Updated**: 2026-12-10T15:49:15+07:00

---

## 00 Hero header and project identity

The project identifier is `REINFORCEMENT_LEARNING`; this directory is `src/lab/lab_1` within the repository named `LAB&PARACTICE_REINFORCEMENT_LEARNING`. These spellings and the `&` are intentional identifiers.

<div align="center">
  <img src="./assets/lab1_banner.svg" alt="Lab 1 banner: Foundations of Reinforcement Learning, agent–environment loop, states, actions, rewards and dynamic programming" width="100%">
  <p><strong>SCIENTIFIC COMPUTING · MODEL-BASED REINFORCEMENT LEARNING · TABULAR DYNAMIC PROGRAMMING</strong></p>
</div>

<div align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12 or newer recommended">
  <img src="https://img.shields.io/badge/Gymnasium-1.4.0-4B8BBE?style=for-the-badge" alt="Gymnasium 1.4.0 pinned">
  <img src="https://img.shields.io/badge/NumPy-2.5.5-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy 2.5.5 pinned">
  <img src="https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=for-the-badge" alt="Matplotlib 3.11.2 pinned">
  <img src="https://img.shields.io/badge/Methods-Value%20%26%20Policy%20Iteration-F5B942?style=for-the-badge" alt="Methods: Value Iteration and Policy Iteration">
</div>

> Python is not pinned in the Lab requirements file. Python ≥3.12 is recommended because the bug record documents that NumPy 2.5.5 is unavailable to Python 3.10; the saved N01 runtime output and notebook kernel metadata report Python 3.14.8. The notebook’s nearby prose also says Python 3.12.15, so runtime evidence is kept distinct in [§6](#06-technology-stack) and [§17](#17-experimental-results).

## Quick navigation

| Sections | Topics |
|---|---|
| [00](#00-hero-header-and-project-identity) | Project/repository identity and Lab series |
| [01–05](#01-project-overview) | Overview, problem, traceability, team and features |
| [06–10](#06-technology-stack) | Stack, RL theory, architecture, execution and repository tree |
| [11–15](#11-installation-and-environment-setup) | Setup, run, configuration, APIs and examples |
| [16–20](#16-experimental-methodology) | Methodology, results, academic answers, tests and reproducibility |
| [21–24](#21-troubleshooting) | Troubleshooting, limitations, future work and extension |
| [25–28](#25-documentation-map) | Documentation map, conclusion, references and footer |

## 01 Project overview

Lab 1 is an introductory single-agent Reinforcement Learning study using Gymnasium’s `CartPole-v1` and `MountainCar-v0`. It begins with the Agent–Environment interaction model and a uniform Random Agent, then applies finite-state, model-based Dynamic Programming to CartPole.

The work connects six ideas: (1) observe a state and choose an action, (2) measure a reward and next observation, (3) describe the process as an MDP, (4) approximate continuous CartPole observations with bins, (5) estimate a sparse transition/reward model from samples, and (6) plan with Value Iteration (VI) and Policy Iteration (PI), then evaluate fixed policies in the environment.

The implementation provides reusable configuration dataclasses, environment inspection/factory functions, seeded episode execution, sparse model diagnostics, solver convergence metadata, rollout metrics and Matplotlib figures. The [official notebook](./notebook/lab1_reinforcement_learning_baseline.ipynb) is the experiment narrative and orchestration entry point. Its outputs include the measured results reported below; outputs were not regenerated for this documentation work.

**Audience:** students reviewing the lab, lecturers assessing the questions, and developers learning the module boundaries or reproducing the saved notebook.

## 02 Problem statement

### Sequential decision-making

At time `t`, an agent receives observation `S_t`, selects action `A_t`, and the environment returns reward `R_(t+1)`, next observation `S_(t+1)`, and episode-ending flags. The objective is to choose actions that produce strong long-term return. The episode runner preserves `terminated` (task termination) and `truncated` (external time limit) as separate signals.

### Environments and baseline

CartPole balances a pole by pushing a cart left or right. MountainCar applies left/right acceleration or no acceleration to build momentum toward a hilltop. A Random Agent provides a simple reference policy that selects uniformly from the discrete action space and ignores observations. Its fixed action distribution does not learn across episodes; a rolling sample mean is a statistic, not policy convergence.

### Why approximate CartPole for tabular planning?

CartPole’s observation has four continuous dimensions. A tabular value/policy table needs a finite index set, so this lab bins each dimension into 10 intervals, giving `10^4 = 10,000` ordinary states. A simulator step returns observations, not the transition table for these chosen bins. The lab therefore gathers transitions and estimates an empirical sparse MDP before running expected Bellman backups. The resulting policy is planned for that approximation; convergence does not establish optimality on the original continuous environment.

MountainCar is inspected and used for Random baseline results. The source does not build its discretizer or run VI/PI evaluation for MountainCar.

## 03 Lab objectives and requirement traceability

The matrix maps the current implementation and notebook evidence to the lab question IDs. `SOURCE_INSPECTED` and `NOTEBOOK_OUTPUT_INSPECTED` describe evidence type; they do not mean tests ran in this task.

| Requirement | Objective / question | Implementation and notebook evidence | Evidence status |
|---|---|---|---|
| Q01 | Check required libraries/runtime | [`inspection.py`](./src/environments/inspection.py), N01 | Notebook output inspected; runtime discrepancy recorded |
| Q02-0 | Create and inspect both environments | `make_environment`, `collect_environment_infos`, N02 | Saved environment table inspected |
| Q02-a | Observation dimensions and components, both envs | `EnvironmentInfo`, N02 | Saved output inspected |
| Q02-b | Continuous/discrete state spaces | Observation spaces, N02/Q02 answer | Saved output and explanation inspected |
| Q02-c | Action-space types/counts | `EnvironmentInfo`, N02 | Saved output inspected |
| Q02-d | Reward semantics | `inspection.py`, N02 | Saved output inspected; Gymnasium version is pinned |
| Q02-e | Termination, truncation and limits | `EnvironmentInfo`, N02 | Saved output inspected |
| Q03-0a | Uniform Random Agent | [`random_agent.py`](./src/agents/random_agent.py), N03 | Source inspected |
| Q03-0b | ≥100 episodes per environment | [`random_baseline.py`](./src/experiments/random_baseline.py), N03 | Saved output reports 100 per environment |
| Q03-0c | Performance curves | [`baseline_plots.py`](./src/visualization/baseline_plots.py), N03 | Two saved figures inspected |
| Q03-a | Mean return | N03 summary | Saved output inspected |
| Q03-b | Trend over episodes | N03 figures and answer | Interpretation inspected; no learning update in random policy |
| Q03-c | Does Random Agent converge? | `RandomPolicy`, N03 answer | Source and explanation inspected |
| Q03-d | Why use a state-aware policy? | N03 answer; N11 comparison | Theory and saved comparison inspected |
| Q04A-0 | Formulate CartPole MDP | [`specification.py`](./src/mdp/specification.py), N04 | Source and saved output inspected |
| Q04A-a/b | Why continuous state is not finite; why direct tabular DP needs approximation/model | N04 answer | Theory and implementation inspected |
| Q04B-0 | Bins, state index and terminal sentinel | [`discretization.py`](./src/mdp/discretization.py), N05 | Source and saved output inspected |
| Q04B-a/b | Cardinality growth and accuracy/cost trade-off | N05 answer/figure | Saved output and analysis inspected |
| Q04C-0a | Collect transitions and coverage | [`sampling.py`](./src/mdp/sampling.py), N06 | Saved output inspected |
| Q04C-0b/c | Estimate transition probabilities and expected rewards | [`empirical_model.py`](./src/mdp/empirical_model.py), N07 | Source and model output inspected |
| Q04C-a/b | Sample budget and model diagnostics | N06–N07 | Coverage and validation outputs inspected |
| Q04D-0a | Value Iteration | [`value_iteration.py`](./src/dynamic_programming/value_iteration.py), N08 | Source and saved output inspected |
| Q04D-0b | Policy Iteration | [`policy_iteration.py`](./src/dynamic_programming/policy_iteration.py), N09 | Source and saved output inspected |
| Q04D-a/b | Solver speed and resource cost | [`metrics.py`](./src/evaluation/metrics.py), N10 | Saved table inspected; narrative timing discrepancy disclosed |
| Q04E-0 | Compare planned policies with Random | [`evaluate_rollouts.py`](./src/evaluation/evaluate_rollouts.py), N11 | Protocol and output inspected |
| Q04E-a | Mean reward comparison | N11 table | Saved output inspected |
| Q04E-b | Planning convergence vs rollout performance | N10–N11 | Saved outputs and notebook explanation inspected |
| Q04E-c | Return stability/dispersion | N11 figures and table | Saved output inspected; one evaluation run only |
| Q05-a/b | Need for model; why estimate transitions | N12.1–N12.2 | Theory and source/output inspected |
| Q05-c | Feasibility with 100,000 states | N12.3 | Theoretical estimate distinguished from measured runtime |
| Q05-d | Continuous state limitation | N12.4 | Theory and discretizer inspected |
| Q05-e | Model-based DP advantages/limitations | N12.5 | Source, model coverage and rollouts inspected |

The notebook’s section names are N00–N13; exact cell map is in the [notebook guide](./notebook/README.md). Test assertions are catalogued in the [Lab testing guide](./__tests__/README.md); no tests were run for this documentation task.

## 04 Team organization and responsibilities

| Member | Responsibility | Handoff in the implementation flow |
|---|---|---|
| Thường | Environment setup and environment exploration | Environment config/factory/inspection and Q01–Q02 supply metadata and runtime foundation |
| Viên | Random Agent and baseline experiments | Policy, episode runner and baseline outputs feed baseline comparison and later sampling |
| Lạc | CartPole MDP formulation and state discretization | MDP specification and frozen discrete state mapping supply indices to model estimation |
| Minh | Empirical MDP, Value Iteration and Policy Iteration | Samples/model/solvers supply planning results to evaluation |
| Nhật | Policy evaluation, comparative analysis and final notebook integration | Applies policies to rollouts, aggregates metrics and integrates final Q&A |

Names are kept as supplied; no full names or personal identifiers are inferred. The handoff summary reflects the [Lab plan](../../../docs/plan/plan_overview/lab/lab1/plan_overview.md) and current source map.

## 05 Main features

- **Environment management:** configured IDs/horizons/options, headless metadata inspection, reward rules, action/observation spaces and separate termination/truncation descriptions.
- **Random baseline:** uniform action policy using NumPy RNG, per-episode reset/action seeds, episode records, summaries and rolling means.
- **MDP specification/discretization:** CartPole’s four state components; configurable finite bins; C-order flatten/unflatten; finite out-of-range clipping diagnostics; separate terminal sentinel.
- **Model-based learning/planning support:** transition sampling, coverage checkpoints, sparse `P_hat`/`R_hat`, structural validation and independent-seed predictive diagnostics.
- **Dynamic Programming:** common sparse Bellman utilities, bounded VI, bounded iterative policy evaluation/improvement in PI, convergence/residual/cost metadata.
- **Policy evaluation:** Random/VI/PI CartPole rollout comparison on common ordered reset seeds, independent action RNG streams, sample statistics, fallback counters and plots.
- **Scientific visualization:** baseline traces, discretization grid/cardinality, solver residual/cost comparison, policy return mean/distribution/traces.

Implemented features are described in detail in [Source Layer documentation](./src/README.md). No Q-Learning, SARSA, function approximation or deep RL implementation is part of this Lab 1 source.

## 06 Technology stack

| Technology | Required/pinned version | Observed version | Responsibility / evidence |
|---|---|---|---|
| Python | Not pinned in `requirements.txt`; use ≥3.12 for NumPy 2.5.5 compatibility | N01 saved output and kernelspec: 3.14.8. Nearby Q03 prose says 3.12.15; unresolved | Runtime language; exact saved runtime is reported separately |
| Gymnasium | `1.4.0` | N01: `1.4.0` | Environments, reset/step API, wrappers |
| NumPy | `2.5.5` | N01: `2.5.5` | Arrays, `Generator`, sampling, sparse model computations and statistics |
| Matplotlib | `3.11.2` | N01: `3.11.2` | Static figures returned by plotting functions |
| Jupyter / IPython | Not pinned in Lab requirements | Notebook metadata identifies Python kernel; separate Jupyter version not recorded | Notebook interface and saved display outputs |
| pytest | Not pinned in Lab requirements | Test files import it; test execution not performed here | Test framework |

The three exact Python package pins are in [`requirements.txt`](./requirements.txt). The saved N01 output reports these pins matching. The course plan references Python 3.12 for an earlier run, while a later plan update and current notebook runtime report Python 3.14.8; do not merge those as one execution. The Python 3.10 incompatibility with NumPy 2.5.5 is documented in the [bug record](../../../docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md).

## 07 Theoretical foundation

### 7.1 RL concepts and return

An **agent** chooses actions; an **environment** produces observations and rewards. A **policy** `π(a|s)` maps a state/observation to an action distribution or choice. An **episode** runs from reset until task termination or an external time limit. The discounted return is

$$G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots=\sum_{k=0}^{T-t-1}\gamma^kR_{t+k+1},\quad 0\le\gamma<1.$$

In this implementation, planning uses discounted expected returns with `γ=0.99`; final rollouts report undiscounted episode return. These are different objectives, which the source MDP description records explicitly.

### 7.2 Agent–Environment interaction

```mermaid
sequenceDiagram
  participant A as Agent / Policy
  participant E as Gymnasium Environment
  A->>E: action A_t
  E-->>A: observation S_(t+1), reward R_(t+1), terminated, truncated
  Note over A,E: Reset provides S_0; interaction ends when terminated OR truncated
```

The step output distinguishes a task ending from an outside time limit. For model sampling, a natural termination maps the next state to the terminal sentinel; a truncation keeps the discretized next observation as an ordinary state.

### 7.3 Markov Decision Process

$$MDP=(S,A,P,R,\gamma)$$

`S` is state space, `A` action space, `P(s'|s,a)` transition law, `R(s,a)` expected immediate reward in the simplified notation used here, and `γ` discount factor. The Gymnasium simulator exposes continuous CartPole observations and transition interaction; it does not expose the finite table corresponding to the lab’s bin definitions. The empirical model approximates that finite process.

CartPole state components are cart position, cart velocity, pole angle and pole angular velocity. Its actions push left/right. The source’s discrete model uses only observed state-action rows and records unknown rows explicitly.

### 7.4 State discretization

Each of the four continuous dimensions is partitioned into 10 bins. With bin tuple `(b0,b1,b2,b3)` and sizes `(n0,n1,n2,n3)`, C-order flattening is

$$i=(((b_0n_1+b_1)n_2+b_2)n_3+b_3),\qquad N=\prod_{j=0}^{3}n_j=10{,}000.$$

The terminal sentinel index is `N`, separate from ordinary indices `0…N−1`; value storage therefore has 10,001 entries. The reported example maps `(4,2,7,1)` to `4271`. Finite observations outside selected ranges are clipped and counted; non-finite values and wrong shapes are rejected. Binning is state aggregation: finer grids reduce quantization but increase states and data sparsity. With `k` bins in each of four dimensions, `N=k⁴` (625, 10,000, 160,000 for `k=5,10,20`).

### 7.5 Empirical environment model

For observed pair `(s,a)` with `N(s,a)>0`, empirical estimates are

$$\hat P(s'|s,a)=\frac{N(s,a,s')}{N(s,a)},\qquad \hat R(s,a)=\frac{\sum_{i=1}^{N(s,a)}r_i}{N(s,a)}.$$

The sparse model stores observed successors/probabilities per row. Unobserved pairs have a false known-action mask and `NaN` reward, rather than a fabricated zero-reward transition. Unknown states use a fixed zero planning boundary in the current implementation; that boundary is a modeling choice and limitation, not an estimate of their true value.

### 7.6 Bellman equations

For a policy, the Bellman expectation equation is

$$V^\pi(s)=\sum_a\pi(a|s)\left[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V^\pi(s')\right].$$

The Bellman optimality equation is

$$V^*(s)=\max_a\left[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V^*(s')\right].$$

The implemented empirical backups restrict the maximum to actions supported by the model at that state. The terminal sentinel and unsupported states receive zero boundary values. A terminal transition includes its immediate reward in the sampled row; continuation value is zero at the sentinel. Truncation is not converted to terminal sentinel.

### 7.7 Value Iteration

VI repeatedly applies an optimality backup `V_(k+1)=T*V_k`, records maximum update residual, and stops on configured tolerance, sweep budget or wall-time cap. It extracts a greedy policy and computes a final optimality residual separately. Sparse sweep cost is approximately `O(NA+E)` for `N` ordinary states, `A` actions and `E` stored successor edges; `K` sweeps cost approximately `O(K(NA+E))` under the current vectorized implementation.

### 7.8 Policy Iteration

PI initializes each supported state with its first supported action. It iteratively evaluates that fixed policy, improves actions greedily, preserves the current action when it is within the tie tolerance, and stops when the policy is stable with residual satisfying the configured criterion or when a bounded loop stops for another reason. Its work depends on outer improvements and total inner evaluation sweeps; outer iteration count alone is not comparable with VI sweep count.

### 7.9 Policy evaluation and statistical summaries

Final policy evaluation runs fixed policies in the environment; this is not learning convergence. The lab reports mean, sample standard deviation (`ddof=1`), median, minimum, maximum, mean episode length, termination/truncation counts and fallback frequency. A low standard deviation alone does not imply a better policy. VI/PI planning time is measured separately from data sampling, model estimation and rollouts.

## 08 System architecture

### 8.1 Actual component map

The configuration layer provides immutable inputs. Source modules implement environment creation/inspection, policy/episode mechanics, MDP representation, solvers, evaluation and plotting. The notebook orchestrates those APIs and presents the scientific interpretation. Centralized tests contain current tests; nested config/source test directories are placeholders.

```mermaid
flowchart TB
  CFG["config dataclasses"] --> ENV["environment factory + inspection"]
  CONTRACT["shared contracts"] --> RUN["RandomPolicy + Episode Runner"]
  ENV --> RUN
  RUN --> BASE["Random baseline + metrics"]
  RUN --> SAMPLE["transition sampling"]
  DISC["CartPole discretizer"] --> SAMPLE
  SAMPLE --> MODEL["sparse EmpiricalMDP"]
  MODEL --> BELL["shared Bellman functions"]
  BELL --> VI["Value Iteration"]
  BELL --> PI["Policy Iteration"]
  VI --> ADAPT["discrete policy adapter"]
  PI --> ADAPT
  ENV --> EVAL["seeded rollout evaluation"]
  ADAPT --> EVAL
  BASE --> PLOT["visualization functions"]
  DISC --> PLOT
  VI --> PLOT
  PI --> PLOT
  EVAL --> PLOT
  NB["Notebook orchestration"] --> CFG
  NB --> ENV
  NB --> RUN
  NB --> DISC
  NB --> MODEL
  NB --> VI
  NB --> PI
  NB --> EVAL
  NB --> PLOT
```

### 8.2 Responsibilities, inputs and outputs

| Component | Inputs | Outputs | Main consumers |
|---|---|---|---|
| Config | IDs, seeds, bin/solver/evaluation parameters | Config dataclasses and fingerprints | Factory, experiments, MDP, DP, evaluation |
| Environment | Environment ID/config | Gymnasium `Env`; `EnvironmentInfo`; `RuntimeReport` | Episode runner, notebook |
| Experiment | Env, policy, seeds | `EpisodeResult`/`RawTransition`; `BaselineResult` | Baseline, sampler, evaluation |
| MDP | Environment metadata, observations/transitions | `MDPSpecification`, discretizer, `SamplingResult`, `EmpiricalMDP` | Solvers, adapter, notebook |
| Dynamic Programming | Empirical model + `DPConfig` | `DPResult`, `PlanningComparison` | Evaluation, plots, notebook |
| Evaluation | Model, solver policies, common reset seeds | `ComparisonResult` and metrics | Plots, report |
| Visualization | Result/report objects | Matplotlib figures | Notebook outputs |

### 8.3 Dependency direction and contracts

`contracts.py` provides shared result/data structures; specific modules consume those contracts. Environment and config APIs are imported by experiment modules. MDP sampling reuses Random Agent and episode runner. VI and PI share Bellman functions. Evaluation checks model/spec fingerprints before applying policies. The notebook imports these APIs from the repository package path; no runtime algorithm is defined there.

This separation keeps configuration values, computations, orchestration and tests independently readable. This is a description of current code boundaries, not a claim that the repository implements a separate formal Clean Architecture framework.

### 8.4 Data contracts

Key types include `EnvironmentInfo`, `RuntimeReport`, `EpisodeSeeds`, `SeedSchedule`, `EpisodeResult`, `BaselineResult`, `TransitionRecord`, `CoverageDiagnostics`, `SamplingResult`, `EmpiricalMDP`, `ModelValidationReport`, `ModelPredictionReport`, `DPResult`, `PlanningComparison`, `EvaluationResult` and `ComparisonResult`. See the [`contracts.py` reference](./src/contracts.py) and [Source README](./src/README.md) for fields and relationships.

## 09 End-to-end execution flow

```mermaid
flowchart TD
  A["Select kernel / N01 runtime report"] --> B["Create and inspect CartPole + MountainCar"]
  B --> C["Random baseline episodes for both environments"]
  B --> D["Describe CartPole MDP"]
  D --> E["Build 4D discretizer and cardinality report"]
  E --> F["Collect Random Agent transitions"]
  F --> G["Estimate sparse P-hat / R-hat"]
  G --> H["Structural and independent-seed predictive diagnostics"]
  H --> I["Value Iteration"]
  H --> J["Policy Iteration"]
  I --> K["Compare solver residuals / work / time"]
  J --> K
  I --> L["Common-reset-seed policy rollouts"]
  J --> L
  G --> L
  L --> M["Metrics and figures"]
  M --> N["Q01-Q05 interpretation and limitations"]
```

N01 gates later cells on dependency agreement. N02 and N03 operate on both environments. MDP discretization, empirical model and VI/PI are CartPole-specific. Predictive validation uses a second `validation` seed stream in the notebook. The final Q04E comparison uses common ordered reset seeds for the three policies and distinct action seed streams.

## 10 Folder structure

Current documentation/implementation tree (cache and virtual environment contents omitted):

```text
src/lab/lab_1/
├── README.md
├── requirements.txt
├── assets/
│   └── lab1_banner.svg
├── config/
│   ├── README.md
│   ├── baseline_config.py
│   ├── discretization_config.py
│   ├── dynamic_programming_config.py
│   ├── environment_config.py
│   ├── evaluation_config.py
│   └── __tests__/
│       ├── .gitkeep
│       └── README.md
├── notebook/
│   ├── README.md
│   ├── lab1_reinforcement_learning_baseline.ipynb
│   └── __tests__/.gitkeep
├── __tests__/
│   ├── README.md
│   ├── test_discretization.py
│   └── test_dynamic_programming.py
└── src/
    ├── README.md
    ├── contracts.py
    ├── agents/random_agent.py
    ├── environments/{factory,inspection}.py
    ├── experiments/{episode_runner,random_baseline}.py
    ├── mdp/{specification,discretization,sampling,empirical_model}.py
    ├── dynamic_programming/{bellman,value_iteration,policy_iteration}.py
    ├── evaluation/{metrics,policy_adapter,evaluate_rollouts}.py
    ├── visualization/{baseline_plots,discretization_plots,dp_plots,comparison_plots}.py
    └── __tests__/
        ├── .gitkeep
        └── README.md
```

The brace notation groups actual modules in the named directories. `notebook/__tests__/` contains a placeholder but no README; it is not an approved documentation write target. Directory-specific responsibilities live in [Source](./src/README.md), [Config](./config/README.md), [Notebook](./notebook/README.md) and [Tests](./__tests__/README.md).

## 11 Installation and environment setup

### System/runtime requirements

- Python **≥3.12 recommended** for NumPy 2.5.5; saved notebook evidence is Python 3.14.8. Do not infer that the prose value Python 3.12.15 is the same saved run.
- Install the exact packages from [`requirements.txt`](./requirements.txt): `gymnasium==1.4.0`, `numpy==2.5.5`, `matplotlib==3.11.2`.
- A Jupyter installation and `ipykernel` are needed to use the notebook interface, but are not pinned in the Lab runtime requirements.
- Commands below show macOS/Linux shell syntax. Windows has not been verified for this lab.

### Create an isolated environment (macOS/Linux)

From repository root, first check whether the target folder already exists. Do not recreate an environment over existing work; choose another new folder name if needed.

```sh
python3.14 --version
python3.14 -m venv .venv-lab1
source .venv-lab1/bin/activate
python --version
python -m pip install -r src/lab/lab_1/requirements.txt
```

If Python 3.14 is unavailable, select another installed Python ≥3.12 and use that executable consistently. The saved notebook documents kernel setup using `ipykernel`, which is separate from the runtime pins:

```sh
python -m pip install ipykernel
python -m ipykernel install --user --name rl-lab1 --display-name "RL Lab 1"
```

To verify package versions without running a lab experiment:

```sh
python -m pip show gymnasium numpy matplotlib
```

The package-version check does not validate experiment outputs; N01 additionally reports the interpreter and compares installed packages with exact requirement pins.

## 12 How to run the Lab

1. Open the repository checkout and activate the compatible environment.
2. Install the runtime dependencies from `src/lab/lab_1/requirements.txt` and make sure the Jupyter kernel uses that interpreter.
3. Start Jupyter from the repository root; open [`notebook/lab1_reinforcement_learning_baseline.ipynb`](./notebook/lab1_reinforcement_learning_baseline.ipynb).
4. If the kernel working directory is the notebook folder, change to repository root (`%cd ../../../..` from that folder); otherwise leave it at root.
5. Select the Lab kernel, restart it, then **Run All** from top to bottom.
6. Resolve any N01 version mismatch before proceeding. Review N02–N13 outputs and compare cells to the evidence notes in the [Notebook README](./notebook/README.md).

The task does not run this notebook, run experiments, or invoke its code. No standalone CLI entry point is present in the Lab source. The command to launch Jupyter depends on the Jupyter installation managed by the user/workspace.

## 13 Configuration guide

There is no separate config file parser; source consumes immutable Python dataclasses. Full field tables and validation are in the [Configuration README](./config/README.md).

| Configuration | Current defaults worth knowing | Consumer |
|---|---|---|
| `EnvironmentConfig` | IDs CartPole-v1/MountainCar-v0; master seed 42; limits 500/200; MountainCar `goal_velocity=0.0`; headless | factory, inspection, experiments |
| `BaselineConfig` | 100 episodes/env; rolling window 10; `baseline` stream; `random` policy | random baseline |
| `DiscretizationConfig` | four dimensions × 10 bins; selected finite ranges; C-order; clip/report | CartPole discretizer |
| `DPConfig` | γ=.99; VI/PI tolerances and budgets; 200,000 sample cap; separate sampling/validation stream names | sampler, solvers |
| `EvaluationConfig` | CartPole; 100 episodes/policy; common reset stream; policy-specific action seed namespace; uniform fallback | policy comparison |

Changing bin ranges/cardinality/index semantics invalidates the spec fingerprint and all derived model/solver/policy artifacts. Changing samples or sampling seed changes the empirical model. Changing `gamma`/solver tolerance changes planning outputs; changing evaluation seeds/count changes the comparison protocol. Preserve defaults to compare against saved outputs.

## 14 Module and public API guide

| API | Purpose | Key result / constraints |
|---|---|---|
| `make_environment(env_id, config)` | Build configured Gymnasium environment | Rejects unconfigured IDs, missing horizon and duplicate managed options |
| `get_runtime_report()` | Read package pins and observed versions | Returns `RuntimeReport`; does not execute experiments |
| `inspect_environment(env_id, config)` / `collect_environment_infos(config)` | Read environment metadata | Supports metadata for CartPole-v1 and MountainCar-v0 |
| `make_random_policy(action_count, policy_id="random")` | Uniform action policy | Callable receives observation and explicit NumPy RNG |
| `run_episode(env, policy, seeds, episode_index, transition_sink=None)` | Run one episode | Returns `EpisodeResult`; validates action/reward and preserves both stop flags |
| `run_episodes(env_id, policy, environment_config, seeds, transition_sink=None)` | Run seed schedule | Returns tuple of episode records; closes environment |
| `run_random_baseline(environment_config, config)` | Baseline over configured envs | Returns `BaselineResult` with metadata and summaries |
| `describe_cartpole_mdp(info, gamma)` | Describe CartPole MDP | Requires four-dimensional observation and `0≤gamma<1` |
| `build_discretizer(config)`, `describe_discretization(discretizer)` | Build finite CartPole mapping | 10,000 ordinary indices + terminal sentinel at default |
| `collect_transitions(environment_config, discretizer, config, env_id=None, episodes_per_environment=100)` | Sample transition records | Returns `SamplingResult`; cap and seed metadata are explicit |
| `estimate_empirical_mdp(samples, discretizer)`, `validate_empirical_mdp(model)`, `assess_model_predictions(model, heldout_samples)` | Build/check sparse MDP | Unknown rows remain unsupported; diagnostics do not prove true dynamics |
| `action_value`, `optimality_backup`, `policy_backup`, `optimality_residual` | Sparse Bellman computations | Require matching model/value/policy semantics |
| `value_iteration(model, config)`, `policy_iteration(model, config)` | Plan in empirical MDP | Return `DPResult`, bounded by solver config |
| `make_dp_policy(...)`, `compare_policies(...)` | Adapt and evaluate planned policies | Current comparison only permits CartPole-v1; fallback uniform random |
| `summarize_episodes`, `rolling_mean`, `compare_planning_results` | Summaries/comparison metrics | Sample SD uses `ddof=1`; compare planners only on matching fingerprints/gamma |
| `plot_random_baseline`, `plot_discretization`, `plot_planning_convergence`, `plot_policy_comparison` | Return static Matplotlib figures | Plotting consumes result objects; it does not run experiments |

Actual imports, parameters, exceptions and module consumers are detailed in the [Source README](./src/README.md). The examples below use import paths that exist in notebook/source.

## 15 Example input and output

The following table separates saved measurements from type/API contracts.

| Example | Category | Value |
|---|---|---|
| `CartPole-v1` observation shape `(4,)`, action space `Discrete(2)` | `NOTEBOOK_OUTPUT_INSPECTED` | N02 saved output |
| `MountainCar-v0` observation shape `(2,)`, action space `Discrete(3)` | `NOTEBOOK_OUTPUT_INSPECTED` | N02 saved output |
| 10,000 ordinary states; `(4,2,7,1) → 4271` | `NOTEBOOK_OUTPUT_INSPECTED` | N05 saved output |
| `EpisodeResult(env_id, policy_id, episode_index, reset_seed, action_seed, episode_return, episode_length, terminated, truncated, fallback_steps)` | `DOCUMENTED_CONTRACT` | Field list from `contracts.py`; not a newly measured episode |
| Bellman unit-test fixture: one state, actions reward 2→terminal and reward 1→self-loop, `gamma=.9`, optimal value 10/action 1 | `TEST_FIXTURE_INSPECTED` | Deterministic test fixture, not an environment experiment |
| Q04E mean return Random 20.79, VI 210.57, PI 181.13 | `NOTEBOOK_OUTPUT_INSPECTED` | N11 saved comparison output; details in §17 |

Example invocation, consistent with the actual source API:

```python
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.environments.inspection import collect_environment_infos

infos = collect_environment_infos(EnvironmentConfig())
for info in infos:
    print(info.env_id, info.observation_shape, info.action_count)
```

This is a usage example, not a claim that the command was run during documentation. No fabricated transition table or synthetic experiment reward is presented as observed output.

## 16 Experimental methodology

1. **Environment setup/inspection:** use configured IDs, limits and options; N01 checks exact package pins; environment inspection is headless.
2. **Random baseline:** 100 episodes per environment in saved N03 output, master seed 42, separate `baseline` seed stream by env, separate reset/action seeds; rolling window 10.
3. **Finite CartPole representation:** four configured ranges, 10 bins per dimension, C-order, 10,000 ordinary states plus terminal sentinel.
4. **Model sampling:** uniform Random policy collects up to 200,000 CartPole transitions; coverage is summarized at configured checkpoints. Termination and truncation use distinct next-state semantics.
5. **Model estimation/diagnostics:** estimate sparse transition probabilities and average rewards; validate shape/normalization/count invariants; collect validation transitions using a separate `validation` seed stream for predictive support/reward diagnostics.
6. **Planning:** VI and PI share the same empirical model fingerprint, discount `gamma=.99`, unknown-action mask and terminal/unknown boundaries. Timing is reported separately from sampling/model construction/evaluation.
7. **Rollout comparison:** Random, VI and PI evaluated for 100 CartPole episodes each with the same ordered reset seeds; action RNG seeds differ per policy. Model/discretizer/policies remain fixed during evaluation.
8. **Metrics:** mean and sample SD, median/range, mean length, termination/truncation counts, fallback frequency; figures show distributions/traces. One saved evaluation run per policy is insufficient for significance claims.

The notebook source and outputs establish this protocol. No new experiment was executed for documentation.

## 17 Experimental results

### 17.1 Environment inspection (N02)

| Environment | Observation / type | Actions | Reward | Termination | Truncation |
|---|---|---|---|---|---|
| CartPole-v1 | 4 continuous components: position, velocity, pole angle, angular velocity | 2 discrete: push left/right | +1 each step, including terminal step | `|cart position| > 2.4 m` or `|pole angle| > 12°` | TimeLimit at 500 steps |
| MountainCar-v0 | 2 continuous components: car position and velocity | 3 discrete: left, no acceleration, right | −1 each step, including terminal step | position ≥0.5 and velocity ≥0.0 | TimeLimit at 200 steps |

These are the saved N02 outputs from the pinned Gymnasium run and the implementation’s environment metadata.

### 17.2 Random Agent baseline (N03)

| Environment | Episodes | Mean return | Sample SD | Median | Min–max | Mean episode length | Observed endings in saved narrative |
|---|---:|---:|---:|---:|---:|---:|---|
| CartPole-v1 | 100 | 21.20 | 9.3041 | 19 | 8–70 | 21.20 | Narrative reports all 100 terminated |
| MountainCar-v0 | 100 | −200.00 | 0.0000 | −200 | −200–−200 | 200.00 | Narrative reports all 100 truncated |

The summary object is saved in N03 output. The per-ending counts appear in N03 Markdown narrative rather than the displayed `EpisodeSummary`, so the table labels their provenance. The policy is state-independent; a flat MountainCar return of −200 means episodes hit the horizon in that saved run, not that the policy learned.

### 17.3 State discretization (N05)

Default bins are `(10,10,10,10)`, producing `N=10,000` ordinary states and terminal sentinel `10,000`. The notebook verifies flatten/unflatten example `4271 ↔ (4,2,7,1)`. Cardinalities shown are 625 (`5⁴`), 10,000 (`10⁴`) and 160,000 (`20⁴`). At the 200,000-sample coverage read, clipping counts per dimension are `(0,6,0,0)`; this is a sampling diagnostic, not a bound on every possible observation.

### 17.4 Empirical MDP results (N06–N07)

| Metric | Saved value |
|---|---:|
| Collected transitions | 200,000 (sample cap reached) |
| Unique ordinary states | 648 / 10,000 |
| Known state-action pairs / successor edges | 1,103 / 4,214 |
| Unsupported ordinary states | 93.52% |
| Visits per known pair, median / max | 5 / 4,697 |
| Natural terminations / truncations | 8,973 / 0 |
| Model structural validation | `is_valid=True`; 1,103 known rows, 18,897 unknown rows |
| Maximum transition-row sum error | `2.220446049250313e-16`; count conservation error 0 |
| Validation transitions / covered pairs | 200,000 / 199,734 (rate 0.99867) |
| Successor support hits / rate | 198,879 / 0.995719 |
| Mean assigned probability / reward absolute error | 0.359025 / 0.0 |

The predictive sample collection uses a different `validation` seed stream in the saved N07 code. These metrics are finite-sample diagnostics under that distribution; they do not establish exact transition dynamics or broad coverage of the 10,000-state grid.

### 17.5 Value Iteration (N08/N10)

Saved output: `converged=True`, stop reason `TOLERANCE_REACHED`, 1,376 sweeps, final optimality residual `9.8634256e-7`, planning wall time `0.3253 s`. Comparison counters report 1,517,728 backup computations and 5,798,464 successor edge evaluations.

### 17.6 Policy Iteration (N09/N10)

Saved output: `converged=True`, stop reason `POLICY_STABLE`, 8 outer iterations, 14,672 total inner evaluation sweeps, final residual `9.8843316e-9`, planning wall time `1.5595 s`. Comparison counters report 9,507,456 backup computations and 61,827,808 successor edge evaluations.

### 17.7 Final policy comparison (N11)

All policies have 100 episodes; Random is rerun on final evaluation seeds rather than reusing the Q03 baseline sample.

| Metric | Random Agent | Value Iteration | Policy Iteration |
|---|---:|---:|---:|
| Mean return | 20.79 | **210.57** | 181.13 |
| Sample SD (`ddof=1`) | 9.3887 | 72.4412 | 67.6337 |
| Median return | 20 | 200 | 163 |
| Min / max return | 8 / 52 | 101 / 500 | 101 / 500 |
| Mean episode length | 20.79 | 210.57 | 181.13 |
| Termination count | 100 | 98 | 98 |
| Truncation count | 0 | 2 | 2 |
| Fallback frequency | N/A | 0.0000 | 0.0000 |
| Planning time | N/A | 0.3253 s | 1.5595 s |
| Planning convergence | N/A | True | True |

The saved N10 output also reports max value difference `9.7645822e-5`, 15 action differences and `agreed_within_tolerance=False` at tolerance `1e-6`. Do not describe VI and PI as agreeing within that tolerance. Both solver `converged` flags use their own stop/residual conditions.

### 17.8 Scientific interpretation and provenance limits

In this one saved comparison, both state-dependent DP policies have higher mean return than Random. VI exceeds PI by 29.44 mean return; this difference is descriptive, not a significance result. DP return dispersion is larger, and both policies hit the 500-step truncation twice. Random has lower dispersion at a much lower return. The supported model covered 648 of 10,000 ordinary states, yet no fallback occurred in these specific DP evaluation rollouts.

Planning time must be treated cautiously: N08/N09 saved code outputs and N10’s emitted comparison table report **0.3253 s / 1.5595 s**, while a later Q04D Markdown interpretation reports **0.357 s / 1.668 s**. The README uses the paired saved code output values and records the conflicting prose values here; the notebook was not rerun. The Q04D narrative also claims a tighter-tolerance VI rerun produced a smaller value difference, but no matching saved code output is present, so that claim remains **UNVERIFIED** in this report.

Saved plots include baseline curves, discretization visualization, solver diagnostics, and policy mean/distribution/traces embedded in notebook outputs. They are not extracted into extra assets; consult the [official notebook](./notebook/lab1_reinforcement_learning_baseline.ipynb).

## 18 Academic questions and answers

- **Q03a–d:** The saved baseline means are 21.2 for CartPole and −200 for MountainCar. A Random policy has fixed action probabilities; a trend in its sample mean is not learning convergence. State-aware policies can condition decisions on observations, but their benefit must be tested in matched rollouts.
- **Q04A-a/b:** CartPole’s four observation variables are continuous, so tabular DP cannot enumerate the original state space directly. This lab creates a finite approximation and an empirical model for expected backups.
- **Q04B-a/b:** More bins grow cardinality multiplicatively (`k⁴`); finer representation can reduce aggregation but raises compute/data requirements and sparse-coverage risk.
- **Q04C-a/b:** There is no universal sample count. Here 200,000 transitions support only 648 ordinary states and 1,103 state-action pairs. Structural validity and high validation support rates do not prove exact dynamics or complete state coverage.
- **Q04D-a/b:** On the saved code outputs, VI is faster in wall time and uses fewer recorded backups/edge evaluations than PI for this run. A VI sweep and PI outer iteration are different units. PI reaches a smaller final residual; the two results fail the specified value-agreement tolerance in the saved comparison.
- **Q04E-a/b/c:** Both DP policies beat Random in mean return in this single comparison. Random is least variable but lowest-performing; PI has slightly lower sample SD than VI. Planning convergence is distinct from fixed-policy rollout performance. No statistical significance or multi-run stability claim is supported.
- **Q05-a:** These VI/PI expected backups need an environment model or equivalent expectation oracle; this lab uses `EmpiricalMDP`.
- **Q05-b:** The simulator does not provide the finite transition table for the selected discretization, so the lab estimates `P_hat`/`R_hat` from transitions. If an exact suitable model were already known, sample estimation would not be necessary.
- **Q05-c:** 100,000 states are not categorically impossible. A dense float64 probability tensor with 2 actions requires `N×A×N×8 = 160,000,000,000` bytes (160 GB, about 149 GiB), before overhead; sparse feasibility depends on edge count, action coverage, sweeps and hardware. This is a theoretical estimate, not measured memory.
- **Q05-d:** Tabular methods need enumerable states and model rows; a continuous space is not directly represented by a finite table. Discretization is an approximation and suffers state aggregation and dimensionality growth.
- **Q05-e:** Model-based DP supports systematic reusable planning without a new environment interaction at each Bellman backup. Its policy quality depends on model coverage/accuracy and state representation; convergence on the approximate model does not prove optimality on continuous CartPole.

## 19 Testing and quality assurance

The Lab has two current test modules under [`__tests__/`](./__tests__/README.md): `test_discretization.py` (3 functions) and `test_dynamic_programming.py` (5 functions). They exercise config validation/fingerprints, MDP metadata, discretization/indexing/clipping, Bellman fixture arithmetic, VI/PI fixture results, planning comparison/plot, and sampled empirical-model invariants. [`config/__tests__/`](./config/__tests__/README.md) and [`src/__tests__/`](./src/__tests__/README.md) contain placeholders only.

To run the current suite from repository root in an environment with pytest installed:

```sh
python -m pytest src/lab/lab_1/__tests__/ -v
```

`pytest` is not pinned in Lab runtime requirements. This documentation task did not execute tests: **`NOT_RUN_IN_CURRENT_TASK`**. No pass/fail or coverage percentage is claimed.

## 20 Reproducibility

- Use the exact package pins and a Python version compatible with NumPy 2.5.5; saved runtime output is Python 3.14.8.
- Keep working directory at repository root and select matching Jupyter interpreter.
- Preserve master seed 42 and separate named streams for `baseline`, `sampling`, `validation` and `evaluation`.
- Restart the kernel and run cells sequentially; inspect N01 before environment or experiment cells.
- Keep environment, discretization, solver and evaluation defaults unchanged when comparing against saved outputs.
- Interpret configuration/model fingerprints as identity checks. `source_revision` is `None` in saved metadata, and exact bitwise results across platforms are not guaranteed by these records.

## 21 Troubleshooting

| Problem | Observed symptom | Possible cause | Resolution | Evidence status |
|---|---|---|---|---|
| Python 3.10 with NumPy 2.5.5 | pip cannot find a compatible NumPy distribution | Interpreter below package compatibility requirement | Use Python ≥3.12; see [bug record](../../../docs/bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md) | Historical issue recorded RESOLVED |
| Wrong activation command/path | Interpreter differs from intended venv | Shell/platform activation syntax mismatch | Activate the environment’s platform-specific script and confirm `python --version` | Potential troubleshooting guidance |
| Notebook imports fail | `ModuleNotFoundError: src...` | Kernel cwd is not repository root | Change cwd to checkout root, restart and run all | Notebook setup guidance |
| N01 reports a mismatch | “Thiếu”/“Lệch” package output or raised `RuntimeError` | Wrong kernel or pins not installed in selected interpreter | Select correct kernel/install exact pins, rerun N01 | Behavior from source/notebook |
| N01 contains stale repo name | Fallback path names `TOTAL_LAB-PRACTICE_REINFORCEMENT_LEARNING` | Notebook Markdown path does not match actual repo identifier | Use the actual checkout root; notebook itself is protected | Source discrepancy observed |
| Solver prose and output time differ | Q04D text and N08–N10 numbers conflict | Notebook content appears to contain different measurements | Use cell-specific saved outputs and preserve discrepancy; do not rerun for docs | Discrepancy observed |

## 22 Limitations

- **Finite sampling:** 93.52% of the configured ordinary grid has no supported action row in the saved model.
- **Model approximation:** transition/reward estimates depend on finite Random Agent samples and validation distribution.
- **State aggregation/clipping:** continuous observations are merged into bins; configured velocity ranges are finite although Gymnasium observation bounds are unbounded for velocity components.
- **Unknown-state boundary:** zero planning values for unsupported states are an explicit simplification.
- **Planning/evaluation objective mismatch:** solvers optimize discounted returns on an approximate model; rollouts report undiscounted environment returns.
- **Single comparison run:** no confidence interval, paired significance test or repeated independent evaluation run is reported.
- **Solver comparison:** saved results have 15 policy differences and value disagreement above `1e-6`; narrative describes an additional tighter run without saved code evidence.
- **Runtime provenance:** kernel metadata/N01 show Python 3.14.8 while nearby Q03 prose says Python 3.12.15; saved environment and solver metrics are not silently combined across runs.
- **Platform/revision:** saved metadata does not record `source_revision`; cross-platform bitwise reproduction is not established.

These are approximation/evidence limits, not assertions that the implementation is defective.

## 23 Future improvements (proposed only)

Possible next research work—**not implemented in Lab 1**—includes multi-seed evaluation with uncertainty intervals, broader/adaptive coverage strategies, model calibration and uncertainty analysis, systematic tolerance-sensitivity comparisons, sparse-planning optimization, adaptive discretization or value-function approximation, and a separately scoped comparison with model-free methods such as Q-Learning/SARSA or deep RL. Future work should define evaluation protocols and approval scope before changing the implementation.

## 24 Project extension guide

- Put environment/baseline/discretization/DP/evaluation settings in the corresponding dataclasses under [`config/`](./config/README.md).
- Put reusable data/result contracts in [`src/contracts.py`](./src/contracts.py), with consumers importing shared types rather than inventing notebook-local schemas.
- Add algorithm implementation to the relevant package under [`src/`](./src/README.md); preserve environment/experiment/MDP/evaluation responsibility boundaries.
- Add metrics to [`src/evaluation/`](./src/evaluation/) and plots to [`src/visualization/`](./src/visualization/).
- Place future tests only where repository testing governance and an approved plan permit.
- Use notebook cells for orchestration, explanations, plots and interpretation; do not place canonical algorithm loops in notebook code.
- Update the narrow README for the changed responsibility, then update this report when cross-cutting behavior or evidence changes.

## 25 Documentation map

| Documentation | Purpose | Audience | Link |
|---|---|---|---|
| Lab 1 main report | Project, science, architecture, results and onboarding | Students, lecturers, developers | This document |
| Source layer | Module/API/dependency responsibilities | Developers | [src/README.md](./src/README.md) |
| Configuration | Config classes, defaults, validation/invalidation | Experiment authors | [config/README.md](./config/README.md) |
| Notebook | Kernel, N00–N13 map, evidence and run guide | Notebook users/reviewers | [notebook/README.md](./notebook/README.md) |
| Lab-level tests | Test inventory and commands | Contributors/reviewers | [__tests__/README.md](./__tests__/README.md) |
| Configuration test directory | Current placeholder state | Contributors | [config/__tests__/README.md](./config/__tests__/README.md) |
| Source test directory | Current placeholder state and centralized test pointer | Contributors | [src/__tests__/README.md](./src/__tests__/README.md) |
| Official notebook | Saved explanations, code calls, outputs and figures | Students/reviewers | [lab1_reinforcement_learning_baseline.ipynb](./notebook/lab1_reinforcement_learning_baseline.ipynb) |
| Lab master plan | Requirement/ownership and implementation history | Project reviewers | [plan_overview.md](../../../docs/plan/plan_overview/lab/lab1/plan_overview.md) |

## 26 Conclusion

Lab 1 implements an end-to-end model-based planning exercise: a seeded Random baseline, finite CartPole state representation, sparse empirical model, Bellman-based VI/PI and common-reset-seed rollout evaluation. In the saved evaluation, both DP policies exceed Random mean return; VI has the highest mean in that run. Sparse coverage, continuous-state approximation, a single evaluation run and a solver comparison that misses its value-agreement tolerance constrain the scientific conclusions.

The code and notebook establish the learning workflow while keeping implementation, config, experiment orchestration, evaluation and visualization in distinct modules. The documented outputs are the saved notebook evidence; this documentation work did not run source, tests or experiments.

## 27 References and acknowledgements

### Course and theory

- `Lab1.pdf`, `Chapter1.pdf`, `Chapter2.pdf`, and `Chapter3 (1).pdf` are named as course materials in project planning/notebook references, but those PDFs were not found in this checkout (`NOT_AVAILABLE` locally).
- Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018, especially finite MDPs and Dynamic Programming. [MIT Press edition page](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2).

### Software documentation

- [Gymnasium CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/) and [MountainCar](https://gymnasium.farama.org/environments/classic_control/mountain_car/) environment references.
- [Gymnasium environment API](https://gymnasium.farama.org/api/env/) for reset/step interface and episode flags.
- [NumPy `Generator`](https://numpy.org/doc/stable/reference/random/generator.html) for explicit random-number streams.
- [Matplotlib Figure API](https://matplotlib.org/stable/api/figure_api.html) for plot return objects.
- [Jupyter Notebook user guide](https://jupyter-notebook.readthedocs.io/en/stable/notebook.html) for notebook execution interface.

### Acknowledgements

Thanks to Thường, Viên, Lạc, Minh and Nhật for the assigned workstreams recorded in the Lab plan and notebook. Names are preserved as provided. No license, copyright owner or external contributor details are inferred here.

## 28 Documentation footer

**REINFORCEMENT_LEARNING · LAB 1 · FOUNDATIONS OF REINFORCEMENT LEARNING**

[Back to top](#lab-1--foundations-of-reinforcement-learning) · [Lab documentation map](#25-documentation-map) · [Official notebook](./notebook/lab1_reinforcement_learning_baseline.ipynb)
