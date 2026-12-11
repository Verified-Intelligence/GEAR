# GEAR
Repo for GEAR: A GPU-Accelerated Global Solver for Bounded Continuous Nonlinear Programs via Linear Bound Propagation

NeurIPS 2026 · [Paper (PDF)](https://arxiv.org/pdf/2611.10487) · [arXiv:2611.10487](https://arxiv.org/abs/2611.10487) · [Tutorial & API](https://verified-intelligence.github.io/GEAR/tutorial.html) · [Poster](https://verified-intelligence.github.io/GEAR/#poster)

Project page: https://verified-intelligence.github.io/GEAR/ (results, analysis and how to reproduce every number), with the gap atlas at
https://verified-intelligence.github.io/GEAR/atlas.html (all 505 instances for GEAR and the 12 AMPL solvers, any subset selectable:
certification under the paper's scoring, gap-vs-time curves, formulations, commands and logs). Source of both in `site/`.

## Contents

| Path | Content |
|---|---|
| `solver/` | the GEAR solver: command line (`complete_verifier/nlp_example.py`) and Python API (`complete_verifier/gear/`); BSD 3-Clause, see `solver/NOTICE` |
| `benchmarks/` | the 505 benchmark instances in the format GEAR reads, with manifest and checksums; see `benchmarks/README.md` |
| `logs/` | solver logs and per-instance results behind the paper's tables |
| `baselines/` | the 12 AMPL baseline solvers: models, configurations, harness and results |
| `.agents/skills/gear/` | built-in workflow: formulation, semantic checks, solver selection and original-model verification |
| `examples/frontieror/` | six-family research baselines, original-checker integration and a GEAR binary encoding comparison |
| `run_gear.py` | start that workflow with a problem description through Codex CLI |
| `site/` | source of the project page |

Installation, a quick start, the Python API and how to reproduce the paper's run are in the
[Tutorial & API](https://verified-intelligence.github.io/GEAR/tutorial.html), the
[wiki](https://github.com/Verified-Intelligence/GEAR/wiki) and `solver/README.md`.

## Solve a problem with an agent

The `gear` skill is built into this checkout at `.agents/skills/gear/`; Codex discovers it automatically.
Describe your problem or supply its sources, and the agent completes:

**Understand -> formulate -> validate semantics -> choose a solver representation -> solve and check the original model.**

With Codex CLI installed and signed in, start a run from the repository root:

```bash
python3 run_gear.py "Minimize (x0-1)^2+(x1-0.5)^2 with x0+x1<=1 and both variables in [-2,2]. Use CPU and a 30-second budget."
```

The run first creates `formulation.md`, source-linked `model.json`, an independent original-model evaluator,
known feasible/objective and rejection cases, and `model-checks.json`. It preserves integer domains,
structural constraints and scenario coupling before selecting a backend. In `auto` mode it chooses sparse LP/MILP,
routing or GEAR by structure. It checks decoded candidates against the original model and recomputes a gap
only when a usable bound is available. Native support, equivalent encodings and performance are reported separately.
It reuses an existing compatible environment when available and follows the solver's dependency instructions otherwise.
`python3 run_gear.py` starts the small example above; `--print-prompt` shows the task without starting an agent.
The launcher preserves your Codex model and permission settings.
Use `--backend gear`, `--backend highs` or `--backend routing` to set an explicit preference.

To concentrate on understanding and modeling without compiling or solving:

```bash
python3 run_gear.py --model-only "Formulate the problem described in <source or local file>, including its discrete decisions and output contract."
```

The [formulation guide](.agents/skills/gear/references/formulation.md) documents the executable check tool
and includes an exact-cover example that rejects a fractional solution even when every coverage equation holds.
The [FrontierOR examples](examples/frontieror/README.md) provide repeatable six-family probes and an
SPP comparison between native MILP and GEAR's equivalent binary equalities, with original-checker receipts.

In an existing agent session, ask `$gear` to solve your problem directly. The
[project page](https://verified-intelligence.github.io/GEAR/#agents) also opens a prefilled problem-to-solve task in
Codex desktop; send it there to begin execution.

## Logs

`logs/` holds the solver output behind the reported results: one archive per solver, one log per instance (505 each).

| Path | Content |
|---|---|
| `logs/<solver>.tar.xz` | final 180 s runs of the 12 AMPL baselines in `baselines/results/` (SCIP: `final_scip_pow1`) |
| `logs/gear.tar.xz` | GEAR, the final version evaluated in the paper, 180 s, one NVIDIA RTX 5090 |
| `logs/gear_results.tsv` | GEAR per instance: certified, status, P and D in the model's sense, relative gap, time |
| `logs/configs/int3p_crownmerge.yaml` | the GEAR configuration of these runs |
| `logs/MANIFEST.tsv` | solver, family, instance, bytes and sha256 of every log |
| `logs/SHA256SUMS` | checksums of the archives, the configuration, `gear_results.tsv` and the manifest |

- Archives unpack to `<solver>/<family>/<instance>.log`.
- Local paths are shortened: `benchmarks/` is the benchmark root, `runs/` the baseline run directory, `<gear>/` the GEAR source tree, `<env>/` the Python environment, `<root>` the working directory, `~` the home directory, `<host>` the machine name.
- The `Configurations:` block at the top of a GEAR log lists the argument defaults, not the settings in effect; those are in `logs/configs/int3p_crownmerge.yaml`.

## Scoring

A run is solved when its returned point satisfies every constraint and bound of the original model to absolute tolerance 1e-6 and its
primal value P and certified lower bound D satisfy (P - D) / max(1, |P|, |D|) <= 1e-4. The AMPL baselines are scored by
`baselines/harness/report.py` (see `baselines/README.md`); GEAR's points are replayed on the original model before they are returned.

```bash
# Table 1 of the paper from the scored results
awk -F'\t' 'NR>1 && (($2=="global") ? $6 : $10)==1 {n[$1]++} END {for (s in n) print s, n[s]}' baselines/results/per_instance_long.tsv
awk -F'\t' 'NR>1 && $4==1 {n++} END {print "gear", n}' logs/gear_results.tsv
```
