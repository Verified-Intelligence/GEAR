(function () {
  'use strict';
  const form = document.getElementById('gear-agent-form');
  if (!form) return;
  const problem = form.elements.problem;
  const modelOnly = form.elements.modelOnly;
  const backend = form.elements.backend;
  const launch = document.getElementById('gear-agent-launch');
  const repository = 'https://github.com/Verified-Intelligence/GEAR.git';

  function update() {
    const text = problem.value.trim();
    problem.setCustomValidity(text ? '' : 'Describe your optimization problem or provide its source.');
    const prompt = [
      'Use the built-in $gear skill at .agents/skills/gear/SKILL.md in the GEAR repository: ' + repository,
      'Work in the existing GEAR checkout; if it is unavailable, check out that repository in an appropriate empty working directory.',
      'First read the sources, schemas, checker and small instance when available. Preserve units, index sets, continuous/integer/binary domains, all constraints, shared scenario decisions and output semantics.',
      'Save formulation.md and model.json with source-linked requirements and bound provenance. Build an independent original-model evaluator, hand-checked feasible/objective and rejection cases, then run the skill\'s scripts/check_model.py and retain model-checks.json.',
      'Backend preference: ' + backend.value + '. Respect this preference and explicit problem requirements. In auto mode, choose sparse LP/MILP, routing or GEAR from the validated structure. Distinguish native support, equivalent encodings and practical performance.',
      modelOnly.checked
        ? 'Model-only task: deliver the formulation, executable semantic checks, unresolved questions and a representation/size plan. Do not compile, solve or install solver dependencies.'
        : 'Read references/solver-selection.md in the skill. Build sparse constraints, a route model or a GEAR graph as appropriate. For GEAR, compare the float64 graph with the original evaluator using --graph-evaluator; consider equivalent binary equalities for a tractable explicit GEAR request. Solve with the selected backend, decode and check the original model using scripts/verify_candidate.py. If unsupported, deliver the complete model and concrete gaps without silently solving a relaxation.',
      'For GEAR, use the standalone solver in this checkout unless I explicitly request the alpha-beta-CROWN integration. Reuse a compatible environment when available.',
      'Keep the variable/output mapping, solver representation, effective settings, raw result and log together. Report the original objective, tolerance and violations; include bounds and a recomputed gap only when available. Retain a checked feasible fallback when possible.',
      'Do not silently relax the problem or invent information. Ask only for genuinely missing information that changes the problem.',
      '',
      "User's problem:",
      text
    ].join('\n');
    const query = new URLSearchParams({ originUrl: repository, prompt: prompt });
    launch.href = 'codex://new?' + query.toString();
  }

  problem.addEventListener('input', update);
  modelOnly.addEventListener('change', update);
  backend.addEventListener('change', update);
  launch.addEventListener('click', function (event) {
    update();
    if (!problem.reportValidity()) event.preventDefault();
  });
  form.addEventListener('submit', function (event) {
    event.preventDefault();
    launch.click();
  });
  update();
})();
