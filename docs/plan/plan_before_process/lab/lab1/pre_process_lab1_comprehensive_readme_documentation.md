# LAB 1 — PRE-PROCESS PLAN FOR COMPREHENSIVE README DOCUMENTATION

- **Motivation/Background**: Lab 1 implementation and the official notebook contain completed environment, baseline, empirical MDP, Dynamic Programming and policy evaluation work, while all discovered Lab 1 README files are empty. This plan sets the evidence, scope and validation gates for documenting that implementation without changing it.
- **Purpose**: Define the sequential implementation and review procedure for the seven existing Lab 1 README files and any explicitly approved README-only visual asset.
- **Overview Pipeline**: Repository and governance inspection → source/config/test/notebook evidence recovery → README responsibility mapping → subordinate README updates → main technical report → static cross-document validation and protected-scope audit.
- **Detailed Plan**: §1 approval and scope; §2 baseline and evidence; §3 requirements mapping; §4 authorized write set; §5 ordered implementation; §6 validation and stop conditions; §7 approval gate.
- **References**: [Lab 1 master plan](../../../plan_overview/lab/lab1/plan_overview.md), owner-supplied Master Prompt (conversation attachment), [Markdown convention](../../../../../.agents/rules/MD_CONVENTION.md), source modules and saved notebook outputs listed below.
- **Created**: 2026-12-10T15:23:03+07:00
- **Last Updated**: 2026-12-10T15:49:15+07:00

[STATUS: COMPLETED — DOCUMENTATION AND STATIC VALIDATION]

---

## 1. Approval and task identity

| Field | Value |
|---|---|
| Project | `REINFORCEMENT_LEARNING` |
| Repository | `LAB&PARACTICE_REINFORCEMENT_LEARNING` |
| Task | `LAB1_COMPREHENSIVE_README_DOCUMENTATION` |
| Task source | Owner-supplied Master Prompt, phases P00–P29 |
| Scope expansion | Owner approved creation of this pre-process plan in `docs/plan/plan_before_process/lab/lab1/` on 2026-12-10. |
| Implementation approval | `APPROVED_ALL` by the owner on 2026-12-10 in the explicit approval message referencing this exact plan; Rule 015 gate passed. |
| Completion | Seven README files and one static SVG completed; static link, heading, metadata, SVG and protected-file checks passed. Tests/notebook execution were not run, as authorized. |

The task prompt authorizes documentation edits inside `src/lab/lab_1`; it protects Python implementation, configuration, tests, notebook contents and artifacts. No experiment, notebook, test suite or dependency installation is authorized. This plan preserves those boundaries.

## 2. Inspected baseline and evidence

### 2.1 Repository and working tree

- Repository root is the supplied `LAB&PARACTICE_REINFORCEMENT_LEARNING` checkout.
- Recursive discovery found **seven** existing README files in Lab 1. All seven currently have zero bytes.
- The worktree contains pre-existing modifications and untracked files, including implementation and notebook files in Lab 1 and planning/bug documents. These are owner work and must remain byte-for-byte untouched by this task.
- The two files under `docs/rule_for_human&AI/architecture_rule/` describe `UAV_DATA_PIPELINE`, not this RL repository. The agent-signature record says they were empty at an earlier date; their current contents differ from that historical note. Treat them as unrelated architecture references and do not import their architecture into Lab 1.
- [`.agents/rules/MD_CONVENTION.md`](../../../../../.agents/rules/MD_CONVENTION.md) requires the seven-field Markdown metadata header, ISO 8601 timestamps, working links, and a single H1 hierarchy. README authoring must meet those conventions while retaining the requested visual hero below the metadata block.

### 2.2 Existing README inventory

| Path | Responsibility to document | Initial state |
|---|---|---|
| [`src/lab/lab_1/README.md`](../../../../../src/lab/lab_1/README.md) | Canonical scientific and technical report, onboarding, results and navigation | Empty |
| [`src/lab/lab_1/src/README.md`](../../../../../src/lab/lab_1/src/README.md) | Implementation architecture, actual APIs and execution responsibilities | Empty |
| [`src/lab/lab_1/config/README.md`](../../../../../src/lab/lab_1/config/README.md) | Configuration classes, values, constraints and invalidation impacts | Empty |
| [`src/lab/lab_1/notebook/README.md`](../../../../../src/lab/lab_1/notebook/README.md) | Official notebook workflow, cell map, outputs and reproducibility | Empty |
| [`src/lab/lab_1/__tests__/README.md`](../../../../../src/lab/lab_1/__tests__/README.md) | Centralized Lab-level test modules and intended commands | Empty |
| [`src/lab/lab_1/config/__tests__/README.md`](../../../../../src/lab/lab_1/config/__tests__/README.md) | Configuration test directory; currently contains only `.gitkeep` and README | Empty |
| [`src/lab/lab_1/src/__tests__/README.md`](../../../../../src/lab/lab_1/src/__tests__/README.md) | Source-level test directory; currently contains only `.gitkeep` and README | Empty |

The recursive inventory also found `notebook/__tests__/.gitkeep`, with no README and no request to expand the README hierarchy. No new README will be created.

### 2.3 Evidence and known inconsistencies requiring explicit treatment

- Dependency pins are `gymnasium==1.4.0`, `numpy==2.5.5`, and `matplotlib==3.11.2` in [`src/lab/lab_1/requirements.txt`](../../../../../src/lab/lab_1/requirements.txt). [The bug record](../../../../bugs/lab/lab1/bug_lab1_001_python_310_numpy_incompatibility.md) documents Python 3.10 incompatibility and a Python ≥3.12 workaround.
- Notebook metadata records kernel `rl-lab1-py314`, display name Python 3.14, and version `3.14.8`. N01's saved output also shows Python 3.14.8 and all three pinned libraries matching. A nearby N03 narrative attributes its evidence to Python 3.12.15. These records must remain distinguished; do not state one unified runtime for all cells without stronger evidence.
- Saved N03 output reports 100 episodes per environment: CartPole mean return 21.2 (sample SD 9.3041, median 19, min 8, max 70); MountainCar mean return −200 (SD 0, all episodes length 200). The notebook's narrative describes a separate run, so identify the output instance/cell when documenting.
- Saved model output reports 200,000 transitions, 648 ordinary states, 1,103 known state-action pairs, 4,214 successor edges, 93.52% unsupported ordinary states, 1,103 known rows, 18,897 unknown rows, and a maximum row sum error of approximately `2.22e-16`. The prediction report is an empirical diagnostic, not proof that the simulator's true transition law has been recovered.
- Saved solver code output in N08–N10 shows VI converged in 1,376 sweeps (residual `9.8634e-7`, 0.3253 s) and PI converged after 8 outer iterations / 14,672 inner sweeps (residual `9.8843e-9`, 1.5595 s). A later markdown answer in the same notebook reports different timings (0.357 s and 1.668 s); prefer the paired saved code output and document the stale narrative discrepancy if those values are included.
- Saved Q04E output reports 100 episodes per policy, mean returns Random 20.79, VI 210.57, PI 181.13; sample SD 9.3887, 72.4412, 67.6337; fallback frequency 0 for both DP policies. The notebook explicitly notes one evaluation run and no statistical significance test.
- The notebook embeds figures in outputs. Reuse or link only if extraction preserves the saved image bytes and does not alter notebook data; otherwise use actual output tables and link to the notebook.
- Existing tests are in two centralized files: `test_discretization.py` and `test_dynamic_programming.py`. The config/source nested test directories contain placeholders only. Test results are **NOT RUN** in this documentation task.

### 2.4 Scope and governance findings

- [The repository execution governance](../../../../../docs/rule_for_human%26AI/rule_code/rule_code.md), Rules 011–016, requires a pre-process plan and a separate owner review and wait. Rule 011 names `COURSE_WORK/docs/plan-doc/plan_before_process/`, which does not exist in this checkout; the repository's current Lab 1 plans are under `docs/plan/plan_before_process/lab/lab1/`. With the owner's scope-expansion approval, this plan follows that existing repository location. The path discrepancy remains documented; this plan is **not** implementation approval.
- The Master Prompt itself supplies the task phases and acceptance baseline. The existing member implementation detail plans cover Q03, Q04A/B, Q04C/D, and Q04E/Q05; these are historical implementation plans, not authority to alter source or notebook in this documentation task.
- Governance documents were inspected. The repository architecture-rule documents currently describe a different UAV repository; their prescriptions are not applicable to this Lab 1 implementation.

## 3. Requirements-to-work mapping

| Requirement group | Planned work | Evidence / acceptance |
|---|---|---|
| P00–P02: identity, governance, plan | Preserve identifiers, document applicable Markdown rules and read-only state | Repository paths and governance findings above; owner approval gate below |
| P03–P07: source/config/test/notebook/evidence inspection | Complete source-first inventory and distinguish saved output from narrative/history | Actual files, signatures, config defaults, test cases, notebook cells/outputs and metadata |
| P08–P11: README discovery, responsibilities, design, write set | Maintain the seven-file inventory; give each README a distinct audience and responsibility | Table in §2.2; no new README hierarchy |
| P12: visual assets | Use a compact local blue/gold static hero asset only if GitHub-safe and necessary; otherwise use Markdown/HTML already supported | Asset path and validation reported; no external tracking, scripts or CSS framework |
| P13–P19: subordinate README implementation | Update source, config, notebook, and three test README files sequentially; handle any additional discovered README only if already present | Actual signatures/config/test inventory, links to sibling/parent docs, accurate placeholder status |
| P20: main README | Write the comprehensive report after subordinate docs | Required topics from the owner prompt; saved notebook output-backed metrics and explicit limitations |
| P21–P28: integration and QA | Check consistency, theory, evidence, paths, HTML/Mermaid, scope and readback | Static validation only; no claim of local preview or live GitHub rendering |
| P29: handoff | Report inventory, evidence, validation, protected scope and limitations | Final status reflects actual static checks and render-verification boundary |

## 4. Proposed write set after separate plan approval

### Required files

1. `src/lab/lab_1/src/README.md`
2. `src/lab/lab_1/config/README.md`
3. `src/lab/lab_1/notebook/README.md`
4. `src/lab/lab_1/__tests__/README.md`
5. `src/lab/lab_1/config/__tests__/README.md`
6. `src/lab/lab_1/src/__tests__/README.md`
7. `src/lab/lab_1/README.md` (last, as canonical aggregation)

### Conditional visual asset

If needed for the requested hero, create one static, self-contained SVG under `src/lab/lab_1/assets/`. It will use safe SVG elements only, no scripts, external resources or embedded CSS. No other assets or new README files are planned. If repository naming/folder governance or static inspection shows a conflict, omit the asset and use a compatible text/HTML banner.

### Protected paths

All Python files, all configuration `.py` files, tests, `requirements.txt`, the official `.ipynb` (including every cell and output), generated experiment artifacts, other Labs, root README, and governance/implementation planning documents are protected. This task will not install packages, create environments, run code from the Lab, run tests, run experiments, commit, push or invoke destructive Git operations.

## 5. Sequential implementation order (completed)

1. Complete the remaining read-only inspections and lock the evidence register before authoring any README.
2. Draft the shared navigation and evidence language; retain the seven-field Markdown metadata convention on every edited README.
3. Implement `src/README.md` with actual module/API responsibilities and architecture flow.
4. Implement `config/README.md` from the five actual config modules and pinned dependency manifest.
5. Implement `notebook/README.md` from the 44-cell notebook structure, outputs and runtime metadata; distinguish inconsistencies noted in §2.3.
6. Implement `__tests__/README.md`, `config/__tests__/README.md`, and `src/__tests__/README.md` from actual test files/placeholders; report no test execution.
7. Add the conditional static hero asset only if required and allowed by the reviewed plan.
8. Write the main `lab_1/README.md` last, linking to the completed subordinate documents and including the requested technical report, installation/run instructions, methods, actual results, limitations, future work and references.
9. Read back every edited file and perform static checks for README coverage, headings, local link targets, image paths, Mermaid syntax shape, unsafe HTML patterns, cross-document terminology/results consistency and path correctness.
10. Compare the final Git diff with this approved write set and confirm pre-existing dirty files remain untouched. Do not run tests or the notebook as part of validation.

## 6. Validation strategy, risks and stop conditions

### Validation permitted by this plan

- Recursive README inventory and exact-file readback.
- Static Markdown/HTML/Mermaid source inspection.
- Relative-link and image-target existence checks.
- Git diff/status review limited to determining scope; no staging or mutation outside the approved write set.
- Hash comparison for protected Lab 1 files if a stable pre-edit baseline can be recorded without exposing local secrets.

### Explicitly not run

- Unit tests or test suites.
- Notebook execution, kernel execution or experiment reruns.
- Dependency installation, `pip check`, package upgrades or virtual environment creation.
- Visual preview or actual GitHub rendering unless later separately authorized and available; report these as `NOT VERIFIED`.

### Risks and response

| Risk | Response |
|---|---|
| Saved outputs and accompanying prose disagree on Python version and solver timings | Attribute figures to the exact saved output block; preserve the discrepancy and avoid merging run records |
| Prior planning detail contains proposed defaults/statuses that no longer match implementation | Use current source/config/notebook as evidence; use plans only as context and requirement traceability |
| Python code or notebook has pre-existing uncommitted edits | Preserve all; restrict diff to the seven README paths and any approved SVG |
| Markdown convention's metadata header competes with hero design | Keep required metadata at the document start; place the hero beneath it |
| GitHub renderer differs from static source inspection | Report static compatibility checks only; do not claim actual GitHub rendering |
| Any README claim cannot be tied to source/config/test/notebook evidence | Mark `NOT_AVAILABLE`, `NOT_MEASURED`, `UNVERIFIED` or omit the claim |

Stop and report if a requested detail requires changing protected files, a local link cannot be resolved without creating out-of-scope files, the visual asset requires unsupported/unsafe markup, the evidence source cannot be read, or the approved write set must expand.

## 7. Approval and completion gate

**Current status: `APPROVED_ALL — IMPLEMENTATION AUTHORIZED`.**

Owner explicitly approved all contents of this plan on 2026-12-10 and granted execution authorization. Approval applies only to the listed README files and the conditional single SVG asset. It does not authorize source, config, test, notebook, dependency, experiment or Git publication changes.

**Completion status: `COMPLETED — DOCUMENTATION AND STATIC VALIDATION`.** The seven README files and one approved static SVG are complete. Static checks passed: all README links/anchors resolve, each README has one H1 and required metadata, the main report has sections 00–28, SVG XML parses, `git diff --check` is clean, and all 33 protected Lab 1 baseline files match their pre-edit SHA-256 hashes. Mermaid blocks were inspected as source; actual GitHub rendering remains `NOT_VERIFIED`. Tests and notebook execution are `NOT_RUN_IN_CURRENT_TASK`, as required.
