# PyRUA-Lean Coder v0.1-4B

[:simple-huggingface: DAGroup-PKU/PyRUA-Lean-Coder-v0.1-4B](https://huggingface.co/DAGroup-PKU/PyRUA-Lean-Coder-v0.1-4B){ .md-button .md-button--primary }

**PyRUA-Lean Coder v0.1-4B** is Qwen3.5-4B trained with GRPO in the PyRUA-Lean framework, on 45 LIBERO-PRO task
instances, as its planner: it writes the cells, the primitives do the rest. On 655 task instances it never saw in
training it goes from **18.8% to 44.1%**, above the Qwen3.5-27B base model (29.2%).

These are upstream Python-cell evaluation results. They are retained for
research provenance, not reported as native-PTC results for this fork.

## Results

Success rate (%), PyRUA-Lean framework:

| Planner | Trained on (45) | LIBERO-PRO other (155) | RoboTwin 2.0 (250) | RC365 atomic (90) | RC365 composite (160) | All unseen (655) |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 37.8 | 13.5 | 14.0 | 52.2 | 12.5 | 18.8 |
| Qwen3.5-27B | 64.4 | **38.1** | 20.8 | 65.6 | 13.1 | 29.2 |
| **PyRUA-Lean Coder v0.1-4B** | **71.1** | 37.4 | **52.4** | **76.7** | **19.4** | **44.1** |

RoboTwin 2.0 and both RoboCasa365 sets are benchmarks it was not trained on at all; the LIBERO-PRO column of the
unseen part holds that benchmark's other tasks.

## Using the model with the native branch

This checkpoint was trained to write the upstream Python cells. The `next`
branch instead exposes native TypeScript PTC programs through the official
DeepSeek Harness. Its deterministic integration checks do not establish this
checkpoint's quality or compatibility with that changed planning interface.
Do not carry the table's success rates across the execution change.

If evaluating an open model, serve it through its documented inference
stack and configure a compatible image-capable provider route through the
official Harness provider interface. Select that registered route with
`--provider` and `--model`, and use supported provider overlays for endpoint,
sampling and model-specific settings. There is no in-process
`--runtime openai` path or `--openai-*` flag family on native `play`.

Follow [Agent Configuration](../guide/agents.md) and the
[native Quick Start](../getting-started/quickstart.md) for the current
interface. Record the model route, program language, task/seed, primitive
set, generation budget, provider usage and authoritative robot verdict
for any new evaluation.

For the original paper's Python-cell serving and evaluation recipe, use
the corresponding upstream release and its documentation. That historical
recipe is not an alternate runtime maintained by this native branch.
