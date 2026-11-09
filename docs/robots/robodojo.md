# RoboDojo

[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) is a bimanual manipulation benchmark in Isaac Sim with a
public [leaderboard](https://robodojo-benchmark.com/LeaderBoard). PyRUA-Lean runs on it as an
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) policy: RoboDojo's own evaluation client runs the simulator
and judges every episode. The native branch uses a persistent Python Robot
Runtime with the official DeepSeek Harness native PTC executor. No VLA policy
or privileged benchmark progress is exposed to the planner.

## Overview

| | |
|---|---|
| **Robot** | Two ARX-X5 arms with one gripper each; joint actions (`env_cfg_type` `arx_x5`, `action_type` `joint`) |
| **Agent runtime on `next`** | Official DeepSeek Harness AgentLoop and native PTC/Node executor; provider and model selected explicitly |
| **Models on the policy side** | SAM3 (segmentation); no VLA |
| **Tasks** | 42 simulation tasks in five dimensions: Generalization, Precision, Long-Horizon, Memory, Open |
| **Hardware** | Linux, NVIDIA GPU; SAM3 takes about 8 GB on the policy side, Isaac Sim needs its own share |

### Observation and Action

| Item | Description |
|---|---|
| Observation | RoboDojo's default observation: three colour images (`cam_head`, `cam_left_wrist`, `cam_right_wrist`), the joint and end-effector state of both arms, and the instruction. No depth image, no camera matrices, no object poses. |
| Action | Native PTC programs invoke Robot primitives through the generated MCP bindings; motions are solved to native joint targets in the Python runtime. |
| Success | RoboDojo's own check of the scene. The agent never sees it; when a program finishes before the task is solved, RoboDojo judges the scene as it stands. |
| Task prompt | The task's instruction, and one knowledge text for every task: how the tools behave and how RoboDojo judges an episode (for most tasks: both arms back at their start pose with the grippers open). No task recipes. |

## Installation and Resources

1. Install RoboDojo with its XPolicyLab submodule and the simulator's environment, as
   [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) describes.
2. Put the adapter into XPolicyLab: copy `integrations/xpolicylab/PyRUA_Lean` of this repository to
   `XPolicyLab/policy/PyRUA_Lean` (or link it from a PyRUA-Lean checkout).
3. In the policy environment, a conda environment (XPolicyLab's scripts `conda activate` it by name) with a CUDA
   build of `torch` and the `torchvision` built for it:

```bash
cd XPolicyLab/policy/PyRUA_Lean
bash install.sh              # XPolicyLab's server, PyRUA-Lean, the sam3 package
hf auth login                # facebook/sam3 is gated: accept its licence on Hugging Face first
bash download_assets.sh      # SAM3's checkpoint (3.4 GB) into ./checkpoints/sam3.pt
```

`install.sh` installs PyRUA-Lean from the checkout the directory is linked from, or from the public repository when
the directory was copied; it keeps the environment's `torch` and `torchvision` as they are.
`download_assets.sh modelscope` fetches the checkpoint from the ModelScope mirror, and `SAM3_CHECKPOINT_PATH` names a
checkpoint kept elsewhere. The simulator's environment needs nothing beyond RoboDojo's own installation.

Those scripts provide the existing benchmark/adapter environment. For native
execution, also install this fork's `runtime` extra in that environment and
build the [native Harness package](../guide/native-package.md).
Do not let a copied upstream installer replace the intended fork checkout.

## Model Configuration

Configure an image-capable provider through the official Harness interface,
then pass `--provider` and `--model` explicitly to native `play`.
`--reasoning` defaults to `high` and must suit that route. The common
generation and policy-time limits are `--max-turns` and `--budget-s`.

Historical XPolicyLab `deploy.yml` settings such as `openai_options`, Python
cell feedback and old runtime selectors are not the native Harness profile.
See [Agent Configuration](../guide/agents.md) and [CLI Reference](../guide/cli.md).

## Task Selection

| Native option | Meaning |
|---|---|
| `--task` | Task name, for example `stack_blocks`. |
| `--seed` | The layout selected within the host's evaluation set; pass it explicitly. |
| `--eval-seed` after `--` | Host evaluation set: `0`, `1` or `2`. |
| `--source-root` after `--` | RoboDojo checkout; defaults from `ROBODOJO_SOURCE_ROOT` or the installed runtime. |
| `--xpolicylab-root` after `--` | Optional XPolicyLab checkout override. |

Native `play` supervises one episode. Historical `--eval-num` and adapter
checkpoint arguments belong to the benchmark's upstream batch workflow,
not to the common native Harness parser.

## Run a Native Episode

Use an environment compatible with both this Robot host and RoboDojo's
evaluation client. Install the native launcher, configure its provider,
and set `ROBODOJO_SOURCE_ROOT` to the benchmark checkout:

```bash
pyrualean play --robot robodojo_xpl_rgb --task stack_blocks --seed 0 --provider deepseek-official --model deepseek-flash --primitives no-vla --out runs/robodojo-native -- --source-root "${ROBODOJO_SOURCE_ROOT:?Set ROBODOJO_SOURCE_ROOT to the benchmark checkout}" --eval-seed 0
```

The host starts the benchmark-side client for its episode. The provider
route is an example, not a reproduction of the paper's GPT-6 Astra setup.
Real simulator validation is separate from deterministic MCP integration.

The upstream `robodojo.sh eval` and adapter `eval.sh` workflows describe
the historical policy integration. They do not select a Python-cell
compatibility mode in native `play`. XPolicyLab's debug client remains a
bridge/action-shape check, not proof that the native executor or a real
simulator task succeeds.

## View Results

- RoboDojo records every episode under `eval_result/` of its checkout; `bash scripts/robodojo.sh summarize` writes the
  leaderboard's table (SR and Score per dimension) to `eval_result/RoboDojo/_summary.md`. A task counts there only
  once all its episodes for that seed are in.
- Native Python backend artifacts belong under `robot/`; Harness events
  and usage provenance belong to `harness/harness-result.json`.
- Inspect supervision, SDK endings and cleanup evidence separately from
  RoboDojo's authoritative verdict. See [Output Files](../guide/outputs.md).

## Results

These are historical upstream Python-cell results, not native PTC
measurements or outcomes from local deterministic fixtures.

GPT-6 Astra, seed 0, all 42 tasks (2,100 episodes):

| | Generalization | Precision | Long-Horizon | Memory | Open | **Average** |
|---|---|---|---|---|---|---|
| SR (%) | 45.83 | 37.25 | 48.00 | 63.00 | 64.00 | **51.62** |
| Score | 50.65 | 47.02 | 63.26 | 63.00 | 67.09 | **58.20** |

That is 19.4 points above the best entry (32.26) of a snapshot of the public
[leaderboard](https://robodojo-benchmark.com/LeaderBoard) taken on October 9, 2026; the board changes as entries arrive.
An episode takes 25.7 LLM calls on average.

## What Runs Where

- **Evaluation client** (RoboDojo, in the simulator's environment) owns Isaac Sim: it builds the observation,
  counts the task's action budget and gives the verdict.
- **Python Robot Runtime** owns the bridge, primitives, serialized Robot
  calls, authoritative verdict collection and backend cleanup.
- **Official DeepSeek Harness** owns model requests, native PTC execution
  and image attachment projection.

The two sides talk XPolicyLab's websocket protocol (`update_obs` / `get_action`). A model may think for minutes
between two actions, so the policy server answers "wait" until the next action is ready and the client asks again;
no request is held longer than `poll_s` (20 s).

## Primitives the Agent Can Call

Motion:

- `move_to(xyz, arm, gripper, pitch, yaw, roll, path)`: move one arm's grasp point to a world position, with an
  orientation. A pose out of reach moves nothing, and the result names reachable poses nearby.
- `set_gripper(arm, gripper, opening=None)`: close or open one gripper until the fingers stop; the result says
  whether something is held and how wide it is.
- `home(arm="both")`: return an arm to the joint angles it had when the episode started.

Perception and state:

- `locate(text_prompt, camera)`: find an object by words and measure it in 3D from the colour cameras: centre,
  top, footprint, heading and the yaw of a top grasp across it.
- `segment(text_prompt, camera)`: the SAM3 mask of an object in the current image.
- `back_project(row, col, camera)`: the world point seen at one pixel.
- `state()`, `image(camera)`, `show(camera)`, `camera_meta(camera)`, `artifact(name)`: the recorded state of both
  arms, the images, and what the model looks at.

Twists and button presses are compositions of these; the knowledge text says how.

??? note "API reference: what the agent reads, generated from `pyrualean.robodojo_xpl_rgb` when these docs are built"

    <!-- api-reference: robodojo_xpl_rgb primitives=no-vla -->
