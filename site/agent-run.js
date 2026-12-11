(function () {
  'use strict';
  const form = document.getElementById('gear-agent-form');
  if (!form) return;
  const problem = form.elements.problem;
  const modelOnly = form.elements.modelOnly;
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
      modelOnly.checked
        ? 'Model-only task: deliver the formulation, executable semantic checks, unresolved questions and a representation/size plan. Do not compile, solve or install solver dependencies.'
        : 'After validating the original model, inspect actual checkout capabilities and model size. For a supported model, build a float64 PyTorch graph, compare it with the original evaluator using --graph-evaluator, then compile, solve with GEAR and check the decoded solution. If unsupported, deliver the complete model and concrete gaps without silently solving a relaxation.',
      'Use the standalone solver in this checkout unless I explicitly request the alpha-beta-CROWN integration. Reuse a compatible environment when available.',
      'Keep task artifacts together. For an observed solve, also save the variable/output mapping, model/run script, readable graph, effective settings, result JSON and solver log. Report the point, primal and certified dual bounds, gap, tolerance and original-model violations.',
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
