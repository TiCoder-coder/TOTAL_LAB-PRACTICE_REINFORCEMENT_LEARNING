# Pre-process Plan — Repository Root Master README

- **Motivation/Background**: The repository root [`README.md`](../../../README.md) is currently empty, while the repository contains one implemented Lab and several scaffold-only areas. A repository-level guide must distinguish verified implementation from placeholders, historical evidence and proposed work.
- **Purpose**: Define the exact authorized scope, evidence register, implementation sequence and acceptance checks for task `RL_ROOT_MASTER_README_DOCUMENTATION`.
- **Overview Pipeline**: Read-only repository and governance audit → inventory/evidence reconciliation → owner review → root README implementation → static validation and protected-scope audit.
- **Detailed Plan**: §1 identity/baseline; §2 governance; §3 repository and implementation inventory; §4 evidence and discrepancies; §5 README design and write set; §6 protected scope; §7 execution/validation; §8 approval gate.
- **References**: Owner-supplied Master Prompt (conversation attachment); [Rule Code](../../rule_for_human%26AI/rule_code/rule_code.md); [Working Rule](../../rule_for_human%26AI/working_rule_between_human%26Agent/working_rule.md); [Markdown Convention](../../../.agents/rules/MD_CONVENTION.md); Lab 1 and repository documentation linked below.
- **Created**: 2026-12-10T16:11:18+07:00
- **Last Updated**: 2026-12-10T16:43:44+07:00

---

[STATUS: APPROVED — IMPLEMENTATION AUTHORIZED]

## 1. Task identity and current baseline

| Field | Value |
|---|---|
| Project | `REINFORCEMENT_LEARNING` |
| Repository | `LAB&PARACTICE_REINFORCEMENT_LEARNING` |
| Task ID | `RL_ROOT_MASTER_README_DOCUMENTATION` |
| Actual repository root | Current checkout supplied by the owner; no machine-local absolute path will be written into the public README. |
| Branch / HEAD | `lab1.v4` / `6ed4285870eff2a4984f1447009a4aee7041e24ffd5c0d271228a903728da7a5` |
| HEAD subject | `feat(lab1): add Minh Q04C/D sampling, empirical MDP, VI and PI` |
| Root README baseline | [`README.md`](../../../README.md) exists and is 0 bytes. |
| Pre-existing worktree state | Dirty before this task; the exact paths are enumerated in §6 and must be preserved. |
| Plan location rationale | The Rule Code names `COURSE_WORK/docs/plan-doc/plan_before_process/`, which is absent. The existing repository-level plan root [`docs/plan/plan_before_process/`](./) exists and contains the established Lab-specific plan hierarchy. This task uses that existing root without creating a new planning hierarchy; the mismatch is disclosed rather than silently treated as compliance with the absent path. |

## 2. Governance findings

- [Rule Code](../../rule_for_human%26AI/rule_code/rule_code.md) states repository-wide scope, requires a pre-process plan before implementation (Rules 011–014), and requires a separate verification/approval wait (Rules 015–016). The request to write the README is not treated as approval of a plan that has not yet been reviewed.
- [Working Rule](../../rule_for_human%26AI/working_rule_between_human%26Agent/working_rule.md) reinforces plan-before-change, protection of owner work, sequential execution and evidence-backed reporting.
- [Markdown Convention](../../../.agents/rules/MD_CONVENTION.md) requires a seven-field metadata header, ISO 8601 timestamps, correct heading hierarchy and working cross-reference links for paths.
- [Agent behavior guidance](../../../.agents/rules/AGENT_AI.md) and [codebase audit procedure](../../../.agents/rules/CODEBASE_AUDIT.md) were inspected. Their general read-first/evidence principles apply; project-specific examples about model training and `agents/` paths do not describe this repository's current RL implementation.
- [`docs/rule_for_human&AI/architecture_rule/architecture_rule.md`](../../rule_for_human%26AI/architecture_rule/architecture_rule.md), [`flow_to_code_architecture.md`](../../rule_for_human%26AI/architecture_rule/flow_to_code_architecture.md), [`docs/architecture/README.md`](../../architecture/README.md), and [`docs/architecture/adr/README.md`](../../architecture/adr/README.md) identify `UAV_DATA_PIPELINE` / `MEGAXIS_UAV_MONITORING`, not this RL repository. They are not used as RL architecture authority. The ADR index references records that are not present in the current tree; root navigation must not link to missing ADR targets.
- [`docs/agent-signatures/CURSOR_AGENT_ACKNOWLEDGEMENT.md`](../../agent-signatures/CURSOR_AGENT_ACKNOWLEDGEMENT.md) also names an external SAM-V2 workspace and contains historical signatures, so it is not presented as an RL contributor or implementation record.
- This task remains documentation-only. No tests, notebook, experiments, package installation, commit, push, reset, clean or other destructive Git operation is authorized.

## 3. Repository inventory and verified statuses

### 3.1 Top-level organization

Filesystem discovery confirms the following repository areas:

| Actual path | Observed contents / status | README treatment proposed |
|---|---|---|
| [`src/lab/`](../../../src/lab/README.md) | Lab 1 implementation plus Lab 2–4 directories. | Catalog each Lab by current evidence, not directory name. |
| [`src/lab/lab_1/`](../../../src/lab/lab_1/README.md) | Source, config, one notebook, two test modules, pinned requirements, and detailed documentation. | Implemented; direct readers to the canonical Lab report. |
| [`src/lab/lab_2/`](../../../src/lab/lab_2/README.md) | README placeholders only; no Python implementation, config, notebook file, test source, or dependency manifest found. | Scaffold / implementation not verified; do not claim completion or a subject title. |
| [`src/lab/lab_3/`](../../../src/lab/lab_3/README.md) | README placeholders only; no Python implementation, config, notebook file, test source, or dependency manifest found. | Scaffold / implementation not verified; do not claim completion or a subject title. |
| [`src/lab/lab_4/`](../../../src/lab/lab_4/README.md) | README placeholders only; no Python implementation, config, notebook file, test source, or dependency manifest found. | Scaffold / implementation not verified; do not claim completion or a subject title. |
| [`src/coursework/`](../../../src/coursework/README.md) | Empty README placeholders under root, commons and notebook folders; no coursework source/notebook/test implementation found. | Coursework implementation not found in the current checkout. |
| [`src/presentation/`](../../../src/presentation/README.md) | Empty README placeholders under root/commons/tests; no implementation found. | Presentation layer scaffold only; no claim of a user interface. |
| [`libs/`](../../../libs/README.md) and [`libs/shared/`](../../../libs/shared/README.md) | Empty README placeholders and `.gitkeep` test directories; no library implementation found. | Shared library implementation not found. |
| [`tests/`](../../../tests/README.md) and [`src/tests/`](../../../src/tests/README.md) | Empty README placeholders; no root-level test source found. | Explain the distinction from Lab 1's actual test suite. |
| [`docs/`](../../) | Plans and Lab 1 bug record exist. Architecture docs currently concern an unrelated UAV project; numerous README placeholders are empty. | Link only to existing, relevant and correctly scoped material. |

No `Practice` directory or separately identifiable Practice implementation was found. `src/coursework/` is a coursework placeholder and is not renamed or represented as a completed Practice catalog. No additional `.ipynb` file was found outside Lab 1.

### 3.2 Lab register

| Lab | Filesystem and evidence | Status for the root README |
|---|---|---|
| Lab 1 — Foundations of Reinforcement Learning | [`README`](../../../src/lab/lab_1/README.md), source, five config modules, one notebook, two test modules and [`requirements.txt`](../../../src/lab/lab_1/requirements.txt). Notebook contains saved outputs and figures. | `IMPLEMENTED — SOURCE_INSPECTED; NOTEBOOK_OUTPUT_INSPECTED`. This does not mean tests or experiments were run for this root README task. |
| Lab 2 | Directory and empty README placeholders only; no source/config/notebook/test implementation discovered. | `SCAFFOLD_ONLY — IMPLEMENTATION_NOT_FOUND`. |
| Lab 3 | Directory and empty README placeholders only; no source/config/notebook/test implementation discovered. | `SCAFFOLD_ONLY — IMPLEMENTATION_NOT_FOUND`. |
| Lab 4 | Directory and empty README placeholders only; no source/config/notebook/test implementation discovered. | `SCAFFOLD_ONLY — IMPLEMENTATION_NOT_FOUND`. |

No Lab 2–4 academic objective/title was verified. Do not infer one from folder numbering or empty documentation directories.

### 3.3 Algorithm register

| Classification | Algorithms / methods | Evidence basis |
|---|---|---|
| Implemented in Lab 1 source | Uniform random discrete-action policy/baseline; CartPole state discretization; empirical transition/reward estimation; sparse Bellman backups; Value Iteration; Policy Iteration; fixed-policy rollout comparison and statistical summaries. | Source modules in [`src/lab/lab_1/src/`](../../../src/lab/lab_1/src/README.md), configs and tests; notebook calls these APIs. |
| Saved notebook demonstration | Baseline, finite-state/model construction, VI/PI and rollout comparison as orchestrated in the single Lab 1 notebook. | [`Lab 1 notebook guide`](../../../src/lab/lab_1/notebook/README.md) and actual notebook's saved outputs. |
| Theory / proposed only | Q-Learning, SARSA, function approximation and deep RL are named only as possible future comparisons in Lab 1 documentation; no implementation was found. | [`Lab 1 future-work section`](../../../src/lab/lab_1/README.md). Present only as `PROPOSED`, never as implemented. |
| Other Labs / Practices | No algorithm source found outside Lab 1. | Complete source-file inventory under `src/` and `libs/`; no Practice implementation directory found. |

### 3.4 Source, configuration, notebook and tests

- The current non-virtualenv Python source/test inventory is confined to Lab 1: 27 source/config/test `.py` files were found at the inspected baseline; no Python implementation was found in Lab 2–4, coursework, presentation, shared libraries, or root test directories.
- Lab 1 has five configuration modules, [`requirements.txt`](../../../src/lab/lab_1/requirements.txt) and no root-level dependency manifest. Declared pins are Gymnasium 1.4.0, NumPy 2.5.5 and Matplotlib 3.11.2. Python, Jupyter and pytest are not pinned there.
- The one notebook is [`lab1_reinforcement_learning_baseline.ipynb`](../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb). Existing documentation records 44 cells and 15 saved code outputs; its outputs were not regenerated for this task.
- The only test source files found are [`test_discretization.py`](../../../src/lab/lab_1/__tests__/test_discretization.py) and [`test_dynamic_programming.py`](../../../src/lab/lab_1/__tests__/test_dynamic_programming.py), with 3 and 5 test functions respectively according to the Lab test inventory. Test execution is not authorized and will be `NOT_RUN` for this task.
- No root `LICENSE` file, root package/project manifest, root dependency file, or root CLI entry point exists in the inspected filesystem. Do not invent licensing terms, package-install commands or a global runtime matrix.

### 3.5 Existing README and document inventory

- The root README is empty. Lab 1 has seven populated README files; they provide the detailed implementation, config, notebook, testing, evidence and limitations reference.
- README files for Labs 2–4, coursework, presentation, shared libraries and repository test directories are empty placeholders. Do not interpret their existence as implemented modules.
- The only nonempty general architecture READMEs found are UAV-scoped and out of scope for this RL repository. [`docs/architecture/adr/README.md`](../../architecture/adr/README.md) links to ADR files absent from the checkout; do not reproduce those links as valid RL documentation navigation.
- Academic PDFs named by the Lab 1 notebook/plans were not found in the checkout. The saved Lab 1 README cites Sutton & Barto and official Gymnasium/NumPy/Matplotlib/Jupyter documentation; use those established references and do not add unsupported papers or local course-file links.

## 4. Experimental evidence and discrepancies

Use saved Lab 1 notebook outputs, cross-checked against the source-level Lab report, and label them as historical notebook output rather than results generated for the root README task.

| Evidence item | Recorded output | Limit / reconciliation |
|---|---|---|
| N03 Random baseline | 100 episodes per environment; CartPole mean return 21.2, sample SD 9.3041, median 19, min 8, max 70; MountainCar mean −200, SD 0, episode length 200. | One saved output block; runtime narrative around it conflicts on Python version/time. |
| N05 discretization | 10,000 ordinary states, terminal sentinel 10,000; C-order `(4,2,7,1) → 4271`. | Finite bin approximation, not an exact continuous-state model. |
| N06–N07 empirical model | 200,000 transitions; 648 ordinary states, 1,103 supported state-action pairs, 4,214 successor edges, 93.52% ordinary states unsupported; model row/count checks pass within recorded floating precision. | Data-driven approximation; independent validation is distribution-specific and does not prove true transition-law recovery. |
| N08–N10 planning | VI: 1,376 sweeps, residual `9.8634e-7`, 0.3253 s. PI: 8 outer iterations, 14,672 inner sweeps, residual `9.8843e-9`, 1.5595 s. | Saved N10 shows max value difference `9.7646e-5`, 15 policy differences, false agreement at `1e-6`; notebook prose reports differing timings and an unsaved tighter rerun. Keep discrepancies explicit. |
| N11 rollout comparison | 100 episodes/policy, common ordered reset seeds; mean return Random 20.79, VI 210.57, PI 181.13; sample SD 9.3887, 72.4412, 67.6337. | One comparison run, no statistical significance test; do not generalize to all seeds/platforms. |
| Runtime | Notebook kernel metadata and saved N01/N03 metadata report Python 3.14.8; package pins match the recorded output. | Nearby prose says Python 3.12/3.12.15. Python is not pinned by Lab requirements; present source discrepancy, do not collapse claims. |

These metrics may be summarized in root README with a direct link to Lab 1 detail. Avoid overloading the root document with full Q&A or implementation details.

## 5. Proposed README design, sections and write set

### 5.1 Single-source responsibilities

The root page will own repository identity, evidence-scoped high-level architecture, current Lab/Practice status, algorithm catalog, Lab 1 result highlights, onboarding/install navigation, governance/document map, progress, limitations and proposed roadmap. Detailed Lab 1 equations, API/config inventories, full metrics and cell map remain in its existing documentation and notebook.

### 5.2 Proposed section map

Implement the owner-requested sections 00–35 using compact top-level sections and grouped subsections where needed: hero/identity; project overview/problem/objectives; RL knowledge map; features/stack; actual architecture and tree; Lab/Practice/algorithm catalogs; theory; installation/run/config/input-output; experimentation/results; QA; documentation and development governance; reproducibility/troubleshooting/progress/limitations; roadmap and extension; contributors; navigation/references/license; conclusion/footer. Preserve a single H1 and a linked table of contents. Distinguish conceptual RL diagrams from the actual repository and Lab 1 implementation.

### 5.3 Proposed visual design

- Use GitHub-compatible Markdown/HTML, accessible alt text, meaningful badges with supported versions, and Mermaid source diagrams with textual explanations.
- Match Lab 1's blue/gold scientific identity without implying that repository-wide dependencies or modules exist when only Lab 1 uses them.
- Reuse no existing Lab 1 banner as the root hero because its specific title/methods would misrepresent the whole repository. The owner explicitly approved one self-contained static SVG at `assets/rl_repository_banner.svg`; it was created with no scripts, external resources or embedded CSS.
- Do not use dynamic GitHub counts, build/test/coverage/license badges, or unverified version badges.

### 5.4 Proposed write set

1. [`README.md`](../../../README.md) — root documentation hub; implementation only after this plan receives separate owner approval.
2. `assets/rl_repository_banner.svg` — optional single static banner, only if the owner approves this exact path and the new `assets/` directory. Otherwise omit it.
3. This plan file is the already-authorized governance deliverable. No other file is in the proposed implementation write set.

## 6. Protected files and pre-existing worktree

Protected: every existing Lab README (especially [`src/lab/lab_1/README.md`](../../../src/lab/lab_1/README.md) and its six sibling guides), all source/config/test/notebook/dependency files, all current docs/plans/ADRs/rules, all existing assets and artifacts, all files outside the exact approved write set, and every pre-existing uncommitted change.

The worktree was already dirty before this task. Preserve these exact tracked modifications and untracked paths without editing/staging/removing them:

- Modified: [`docs/plan/plan_overview/lab/lab1/plan_overview.md`](../../plan/plan_overview/lab/lab1/plan_overview.md); Lab 1 main/source/config/notebook/test READMEs; Lab 1 notebook; `contracts.py`, `evaluation/metrics.py`, `mdp/discretization.py`.
- Untracked: [`docs/bugs/lab/`](../../bugs/lab/); the prior Lab 1 pre-process plan; [`pre_process_nhat_q04e_q05.md`](../../plan/plan_before_process/lab/lab1/pre_process_nhat_q04e_q05.md); [`plan_detail_nhat_q04e_q05.md`](../../plan/plan_detail/lab/lab1/plan_detail_nhat_q04e_q05.md); Lab 1 banner directory; `evaluation_config.py`, `evaluate_rollouts.py`, `policy_adapter.py`, and `comparison_plots.py`.

The output of `git status --short` at the start of this task is the baseline. Root README, the proposed new root asset, and this plan file were not present as dirty/untracked paths before this task; the root README was tracked and empty.

## 7. Execution and validation after approval

### 7.1 Sequential phases (execution record)

1. Wait for explicit owner approval of this plan and the proposed write set; record any asset decision.
2. Re-read the approved plan and confirm the source evidence, exact current Git status, and paths have not drifted. If the owner declines the SVG, omit it.
3. Create the approved SVG (if approved) as a single local, static, self-contained file; parse XML and inspect for scripts, external references and unsafe elements.
4. Write only the root README with the approved hierarchy and seven-field metadata header. Do not modify Lab 1 documentation or any source/notebook/config/test/dependency/governance file.
5. Read back the complete README and check factual claims against repository inventory, source/config, existing Lab 1 documentation and saved notebook outputs.
6. Validate local links/anchors and image targets, heading structure, Markdown/HTML/Mermaid source shape, math formatting, consistency and whitespace. Use static checks only.
7. Inspect `git status`/diff and verify only the approved README/optional asset plus this plan changed due to this task; compare protected-file hashes or exact diffs against the pre-implementation baseline where feasible.
8. Report test, notebook and experiment execution as `NOT_RUN`; report GitHub rendering as `NOT_VERIFIED` unless actual hosted rendering becomes available without exceeding scope.

### 7.2 Acceptance mapping

| Gate | Planned evidence |
|---|---|
| G01 repository coverage | Inventory in §3; every Lab classified by physical evidence; no Practice implementation invented. |
| G02 documentation structure | Root README includes all required topics and navigates to existing detail. |
| G03 scientific accuracy | Theory and Lab 1 values reconciled with saved outputs; limitations and runtime/timing discrepancies remain explicit. |
| G04 visual quality | Approved blue/gold banner created; accessible text alternatives present; badges scoped to Lab 1 pins; Mermaid source inspected. Pixel-level/local/GitHub rendering remains unverified. |
| G05 navigation | Static check of each local path and section anchor; no links to absent ADRs or placeholder code as completed resources. |
| G06 developer usability | Commands scoped to Lab 1's actual dependency file/notebook/tests; no root install or CLI is invented. |
| G07 governance | `PASS` — owner explicitly approved the plan, README, banner, QA and Rule 011 path exception in the approval message on 2026-12-10. |
| G08 protected integrity | Source, configs, notebooks, tests, dependencies, existing Lab READMEs/assets and pre-existing worktree remain unchanged. |
| G09 final evidence | Complete readback, static checks, authorized-file diff; renderer/runtime boundaries disclosed. |

### 7.3 Explicitly not run / verification boundary

`NOT RUN`: tests, notebook execution, experiments, environment creation, package installation, `pip check`, source imports, commit, push and destructive Git commands. Mermaid was source-inspected, not rendered by a Mermaid engine. Actual GitHub rendering was not available for verification.

## 8. Known limitations, risks and approval gate

- Lab 2–4 names/objectives are unknown; their directories contain only empty README placeholders. No Lab titles or curriculum order beyond Lab 1 can be responsibly written.
- There is no separately verifiable Practice inventory, root dependency manifest, root installable package/CLI, root LICENSE, or actual RL-wide architecture document.
- Documentation under `docs/architecture/` belongs to UAV Data Pipeline and has broken/missing referenced architecture targets in this checkout. It must not be represented as an RL architecture standard.
- The public Master README must not include machine-local absolute paths, private environment values, or details from empty `.env` files.
- The approved SVG introduced the root `assets/` directory and is the single new visual asset for this task.
- The pre-existing dirty Lab 1 work makes path/diff checks essential; do not revert or rewrite the existing changes.
- Static validation cannot prove actual GitHub HTML/Mermaid rendering or experimental reproducibility.

**Approval status: `APPROVED_ALL — IMPLEMENTATION AUTHORIZED`.** The owner approval attachment received on 2026-12-10 explicitly approves this exact plan, Rule 015–016 gate, root [`README.md`](../../../README.md), the single SVG at `assets/rl_repository_banner.svg`, GitHub-compatible HTML, badges/icons/Mermaid, static QA, and completion update. It also approves resolving Rule 011's absent historical path to the actual existing repository plan root for this task only. No change to governance rules is authorized. The plan approval is not runtime or experiment evidence.

## 9. Completion and handoff

[STATUS: COMPLETED — STATICALLY VALIDATED; RENDER VERIFICATION PENDING]

- **Owner approval:** `APPROVED_ALL`; Rule 015–016 gate passed. The Rule 011 path resolution was approved for this task only.
- **Files written by this task:** root [`README.md`](../../../README.md), [`assets/rl_repository_banner.svg`](../../../assets/rl_repository_banner.svg), and this plan's approval/completion record. No other paths were added to the write set.
- **Root README:** Vietnamese-first with English technical terms; one H1; 36 numbered sections (00–35); required metadata; seven Mermaid diagrams; actual Lab/Practice/algorithm status; setup/run/test guidance; saved Lab 1 outputs and unresolved discrepancies; governance, limitations, references and roadmap.
- **Static verification:** local Markdown/HTML links, anchors and image paths resolve; metadata order and section sequence pass; code fences balance; seven Mermaid blocks were source-inspected; SVG parses as XML (5,236 bytes) with no script, external reference or `foreignObject`; no machine-local paths or trailing whitespace; `git diff --check -- README.md` passed. Selected SVG text colors against `#020617` have computed contrast ratios above 7.8:1.
- **Visual verification boundary:** SVG has `<title>`/`<desc>` and README image alt text. Source layout/palette were inspected, but local raster preview and actual GitHub rendering are `NOT_VERIFIED` because the available preview paths were blocked/unsupported. External badge image responses and all external documentation URLs were not fetched; Shields.io static-badge syntax was checked against its docs.
- **Evidence boundary:** results are historical Lab 1 notebook outputs. Python runtime and VI/PI timing discrepancies remain disclosed. Source and notebook were not run to settle them.
- **Protected scope:** the worktree contains only the root README, root SVG/directory and this plan as this task's changes; previously dirty Lab 1 files remain present and untouched. No tests, experiments or notebook cells were executed; no commit/push was made.
- **Final status:** `RL_ROOT_README_DOCUMENTATION_COMPLETED_RENDER_VERIFICATION_PENDING`.
