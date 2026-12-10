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
| `skills/gear/` | agent skill for modeling, running GEAR, and interpreting certified results through either Python API |
| `site/` | source of the project page |

Installation, a quick start, the Python API and how to reproduce the paper's run are in the
[Tutorial & API](https://verified-intelligence.github.io/GEAR/tutorial.html), the
[wiki](https://github.com/Verified-Intelligence/GEAR/wiki) and `solver/README.md`.

## Agent skill

[skills/gear/SKILL.md](skills/gear/SKILL.md) teaches a coding agent to formulate bounded continuous nonlinear programs,
choose the standalone GEAR API or the alpha-beta-CROWN `GEARSolver`, run a solve, and check the original model's
feasibility and global gap. It includes a runnable smoke example for each API.

For Codex, copy the skill from this repository root into your skills directory:

```bash
mkdir -p "${CODEX_HOME:-$HOME/.codex}/skills"
cp -R skills/gear "${CODEX_HOME:-$HOME/.codex}/skills/"
```

Invoke it with `$gear`, for example: “Use $gear to solve my bounded nonlinear program with the alpha-beta-CROWN
integration and report the feasible point, certified bound and gap.” Other agents can read `SKILL.md` and its linked
references directly. The [website](https://verified-intelligence.github.io/GEAR/#agents) provides the same skill as a
[ZIP download](https://verified-intelligence.github.io/GEAR/skills/gear.zip) and [readable instructions](https://verified-intelligence.github.io/GEAR/skills/gear/SKILL.md).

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
