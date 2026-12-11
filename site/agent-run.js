(function () {
  'use strict';
  const form = document.getElementById('gear-agent-form');
  if (!form) return;
  const problem = form.elements.problem;
  const launch = document.getElementById('gear-agent-launch');
  const repository = 'https://github.com/Verified-Intelligence/GEAR.git';

  function update() {
    const text = problem.value.trim();
    problem.setCustomValidity(text ? '' : 'Describe your objective, finite variable bounds and constraints.');
    const prompt = [
      'Use the built-in $gear skill at .agents/skills/gear/SKILL.md in the GEAR repository: ' + repository,
      'Work in the existing GEAR checkout; if it is unavailable, check out that repository in an appropriate empty working directory.',
      'Complete the workflow: formulate the mathematical problem, build its float64 PyTorch computation graph, compile and solve it with GEAR, and check the original model.',
      'Use the standalone solver in this checkout unless I explicitly request the alpha-beta-CROWN integration. Reuse a compatible environment when available.',
      'Save the formulation and output-index mapping, model/run script, readable graph, result JSON and solver log. Report the point, primal and certified dual bounds, gap, tolerance and constraint violations.',
      'Ask for genuinely missing bounds or constraints rather than inventing them.',
      '',
      "User's problem:",
      text
    ].join('\n');
    const query = new URLSearchParams({ originUrl: repository, prompt: prompt });
    launch.href = 'codex://new?' + query.toString();
  }

  problem.addEventListener('input', update);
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
