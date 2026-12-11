# FrontierOR modeling and solver probes

These are research baselines for the six [practice problem contracts](https://frontieror-challenge.com/problems), with separate original-checker evidence. They exercise the built-in skill's solver selection and decoding workflow. Their small-instance results do not establish private-instance performance or a competition-ready deployment.

| Slug | Default implementation | Additional route |
| --- | --- | --- |
| `hoffman1993` | HiGHS sparse binary exact cover, including optional base rows | GEAR with exact binary polynomial equalities |
| `barnhart2000` | HiGHS unsplittable arc-flow MILP; original arc IDs retained | All-rejected feasible fallback |
| `fischetti1998` | HiGHS degree/budget MILP with connectivity cuts | Feasible depot-triangle fallback |
| `bodur2017` | HiGHS sparse extensive-form stochastic MILP | All-open feasible transportation fallback |
| `cordeau2006` | CP-SAT paired arc model; original floating-point schedule reconstructed by LP | Search time rounding is explicitly recorded |
| `nagy2015` | Dedicated delivery/pickup routes with feasible savings merges | Individual requests remain indivisible |

## Environment and public data

The HiGHS routes require NumPy and SciPy with `scipy.optimize.milp`. DARP additionally requires OR-Tools. VRPDDP construction uses the Python standard library. Use an existing compatible environment; for a separate research environment, install `numpy scipy ortools` there.

The GEAR route uses the standalone solver's compatible environment and documented `PYTHONPATH`; see [`solver/README.md`](../../solver/README.md). Do not install a PyPI package named `gear`. A separate interpreter may be appropriate for the routing and frozen GEAR environments.

Fetch only public tiny data, schemas, descriptions, formulations, checkers and the dataset license:

```bash
python3 examples/frontieror/fetch_public.py --output-dir outputs/frontieror-data
```

The downloader pins [FrontierOR on Hugging Face](https://huggingface.co/datasets/frontieror/FrontierOR/tree/ef42a2eac13595453f986d9df0b62e86e75ab596) at revision `ef42a2eac13595453f986d9df0b62e86e75ab596` and records URLs, sizes and SHA-256 hashes. This is an audited derivative of `SmartOR/FrontierOR`. Use `--problem slug` to fetch a subset. Problem materials are CC BY 4.0; retain `LICENSE.md` and attribute the upstream FrontierOR authors, derivative dataset and problem authors identified in the downloaded materials. No gold solutions, private instances or complete dataset clone are downloaded. A competition-provided instance/checker can instead be supplied directly.

## Run and retain evidence

For example, run SPP with the public original checker:

```bash
python3 examples/frontieror/solve.py \
  --problem hoffman1993 \
  --instance outputs/frontieror-data/hoffman1993/instance/tiny_instance.json \
  --checker outputs/frontieror-data/hoffman1993/feasibility_check.py \
  --output outputs/frontieror-spp/solution.json --time-limit 30
```

Change the slug and paths for another family. `auto` uses the table above. `--backend highs`, `--backend routing` and `--backend gear` are explicit choices; unsupported combinations fail instead of silently switching. The GEAR adapter currently implements SPP only:

```bash
PYTHONPATH="$PWD/solver:$PWD/solver/complete_verifier" python3 examples/frontieror/solve.py \
  --problem hoffman1993 --backend gear --device cpu \
  --instance outputs/frontieror-data/hoffman1993/instance/tiny_instance.json \
  --checker outputs/frontieror-data/hoffman1993/feasibility_check.py \
  --output outputs/frontieror-spp-gear/solution.json --time-limit 60
```

Alongside `solution.json`, `solution-artifacts/` retains the checker result/log, input/checker hashes, interpreter/dependency versions, status, original objective and bound comparison. GEAR also retains the raw result, log and exported graph. A candidate without `--checker` is explicitly unverified: no original-model gap/optimality claim is made. Checker rejection or no candidate returns a nonzero exit status. Never infer success solely from an existing solution file.

Time budgets are soft research budgets. Python imports, model construction, compilation, serialization and checking consume time too; a hard competition sandbox can kill a run that exceeds its limit. Validate packaging, memory and deadline behavior separately before using a submission entry point. These tools perform no competition registration or submission.

## Interpret the GEAR binary route

Original binary variables remain binary in the formulation. The solver represents each with a box `[0,1]` and an equality `x-x*x=0`. Its positive numerical feasibility tolerance enlarges that region. The adapter saves the raw point, rounds a candidate, runs the original checker, and recomputes the original-objective gap against the bound. Checker failure prevents an optimality claim. Read [the encoding guide](../../.agents/skills/gear/references/binary-encoding.md) for the equivalence and bound conditions.

DARP search rounds time conservatively at scale `10^6` and rounds arc costs. A separate LP reconstructs the schedule using original distances; the original checker then checks pairing, load, timing, ride duration and objective. Its scaled-search `OPTIMAL` status is retained as `search_status`, while no original global bound is claimed.

## Observed public tiny smoke checks

The 2026-12-11 run accepted all six default candidates with the pinned upstream checkers. The separate GEAR SPP run was accepted too. These are CPU correctness probes in separate compatible environments, with numerical stopping/feasibility tolerances; their process timings are not a controlled performance comparison. Exact inputs, checker hashes, statuses, versions and commands are retained in [results.json](results.json).

| Problem / backend | Checked objective | Original-model gap evidence |
| --- | ---: | --- |
| SPP / HiGHS | 16 | Closed |
| ODIMCF / HiGHS | 64 | Closed |
| OP / HiGHS with cuts | 287 | Closed |
| SCFLP / sparse HiGHS | 74954.3773 | About 0.34%, open |
| DARP / CP-SAT plus original schedule LP | 313.1849 | Feasible; no original global bound |
| VRPDDP / route construction | 948 | Feasible; no global bound |
| SPP / GEAR binary equalities | 16 | Decoded gap approximately `1.6e-8` |

Run the commands on other instances before making scale or family-wide support claims. The additional synthetic SPP base-row regression was also checked with both backends; it forces a different selection and guards against dropped side constraints.
