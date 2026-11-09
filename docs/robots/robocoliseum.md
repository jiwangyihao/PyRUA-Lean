# RoboColiseum

[RoboColiseum](https://robocoliseum.ai/leaderboard) is an embodied-AI benchmark jointly initiated by nearly 20
universities, companies and research institutes worldwide, including Hugging Face, NVIDIA and Tsinghua University. It runs on
[GenieSim](https://github.com/AgibotTech/genie_sim): the G2 robot in Isaac Sim, on four boards (instruction following,
spatial reasoning, general manipulation and robustness). GenieSim's own benchmark runs the simulator and judges every
episode. The native branch connects the persistent Python Robot Runtime to
the official DeepSeek Harness native PTC executor. The Robot library uses
no VLA policy and must not expose privileged benchmark progress.

## Overview

| | |
|---|---|
| **Robot** | AgiBot G2 (`G2_omnipicker`): two 7-joint arms with one gripper each, a 5-joint waist and a wheeled base |
| **Agent runtime on `next`** | Official DeepSeek Harness AgentLoop and native PTC/Node executor; provider and model are selected explicitly |
| **Models on the policy side** | SAM3 (segmentation), as one HTTP service for every policy process; no VLA |
| **Boards** | `instruction`, `spatial`, `manip`, `robust` |
| **Hardware** | Linux x86_64, Python 3.11 or 3.12 (the arm IK's wheels); an NVIDIA GPU for SAM3 (about 10 GB). The simulator runs on the platform, or wherever you run GenieSim |

### Observation and Action

| Item | Description |
|---|---|
| Observation | GenieSim's inference request: three colour images (`head`, `hand_left`, `hand_right`), each camera's depth image and calibration (intrinsics and pose; the benchmark withholds the calibration while it degrades the images, as the robustness board's camera-quality cases do), the joints of both arms, the grippers and the waist, both end-effector poses, and the instruction. No object poses, and the task's progress is not read. |
| Action | One action per request: arm motions are solved in the library on the benchmark's own IK (`ik_solver`) and sent as joint targets (`JOINT_ABS`), with the gripper commands; the waist as joint targets, the base as a relative pose. |
| Success | The benchmark's own checks of the scene, stage by stage, every 30 actions. The agent never sees them; when a program finishes, the robot holds still until the benchmark ends the episode. |
| Task prompt | The instruction, and one knowledge text for every task: how the tools behave and how the benchmark judges a stage (which state counts, when it is checked). No task recipes. |

## Installation and Resources

1. The policy environment, from a PyRUA-Lean checkout:

    ```bash
    pip install -e ".[runtime,robocoliseum]"
    ```

    The extra installs the bridge's and perception's packages and the benchmark's arm IK, `ik_solver`, which is not
    on PyPI: its wheel comes from GenieSim's `3rdparty/` at a fixed commit. The robot's URDF and the solver's
    configuration are GenieSim's own, shipped in `pyrualean/hosts/robocoliseum_ik/`; `GENIESIM_IK_SDK` names another
    directory holding them (`G2_NO_GRIPPER.urdf`, `g2_solver.yaml`) when GenieSim's robot description changes.

2. SAM3, as one service for every policy process on the machine. Its environment needs a CUDA build of `torch`, the
   `sam3` package (it pins `numpy<2`, so a separate environment is simplest) and the checkpoint:

    ```bash
    pip install "sam3 @ git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8" \
        einops pycocotools psutil
    bash integrations/xpolicylab/PyRUA_Lean/download_assets.sh   # sam3.pt (3.4 GB), into that directory's checkpoints/
    python src/pyrualean/hosts/sam3_http.py --port 8790 \
        --checkpoint integrations/xpolicylab/PyRUA_Lean/checkpoints/sam3.pt
    ```

    It prints `SAM3 ready on http://127.0.0.1:8790` once loaded. `PYRUA_SAM3_ENDPOINT` points the policy processes at
    another address. Without the service, finding an object by name reports that SAM3 is not running; measuring the
    object at a pixel still works.

## Model Configuration

Configure an image-capable provider through the official Harness interface.
Native `play` requires `--provider` and `--model`; `--reasoning` defaults to
`high` and must suit that route. Endpoint and sampling settings belong to
the official provider configuration, not legacy `--openai-*` flags.

The original GPT-6.1 Sol Python-cell runs used a different execution
interface. Their settings and results are historical, not validation of
this native PTC branch. See [Agent Configuration](../guide/agents.md).

## Run a Task

The native supervisor owns one episode. Install the native launcher and
configure its provider before starting the policy. Set
`GENIESIM_OUTPUT_ROOT` to the benchmark output directory if authoritative
scores are to be read from that run.

```bash
pyrualean play --robot robocoliseum --task g2op_if_pick_block_color --seed 1 --provider deepseek-official --model deepseek-flash --primitives no-vla --budget-s 1800 --out runs/pick_block_color -- --bridge-host 127.0.0.1 --bridge-port 8999 --output-root "${GENIESIM_OUTPUT_ROOT:?Set GENIESIM_OUTPUT_ROOT to the benchmark output directory}"
```

While the Robot Runtime waits for the benchmark, start GenieSim in its
own simulator environment and checkout:

```bash
python source/geniesim_benchmark/src/geniesim_benchmark/app/app.py --config source/geniesim_benchmark/src/geniesim_benchmark/config/g2op_if_pick_block_color.yaml --benchmark.infer_host 127.0.0.1:8999 --benchmark.model_arc corobot
```

The bridge address is the benchmark-facing endpoint, not the private
authenticated MCP endpoint. Native service parsing renames the host's
`--host`/`--port` options to `--bridge-host`/`--bridge-port`; backend options
belong after `--`. The task, seed, provider and output directory are explicit.

The upstream platform job driver served multiple gateway episodes using
the historical runtime. Its old `--arm`/`--runtime` commands are not native
`play` compatibility modes. Platform job/gateway integration and a real
GenieSim run require their own validation; local deterministic MCP fixtures
do not establish either result.

## View Results

- Python backend artifacts belong under `robot/`; the official Harness
  record belongs to `harness/harness-result.json`.
- Keep `supervision.json`, native SDK endings and cleanup uncertainty
  separate from the benchmark verdict.
- When the host produces `benchmark_verdict.json`, retain its stage and
  end-to-end scores as backend evidence. Missing scores remain unknown.
- See [Output Files](../guide/outputs.md) for identity-bound aggregation.

## What Runs Where

- **Benchmark** (GenieSim, in Isaac Sim: on the platform online, or in your simulator environment) owns the
  simulator: it builds every request, counts each stage's action budget and judges the episode.
- **Python Robot Runtime** answers the benchmark's bridge requests and owns
  primitives, serialized calls, final verdict collection and backend cleanup.
  It does not own a second online model loop.
- **SAM3 service** segments for every policy process on the machine.
- **Official DeepSeek Harness** owns model requests, native PTC programs and image attachment projection.

One request is answered with one action, so a primitive sees the result of every native action. The benchmark does
not step the simulator while the model thinks.

## Primitives the Agent Can Call

Motion:

- `move_to(xyz, arm, gripper, pitch, yaw, roll, path)`: move one arm's grasp point to a position, with an
  orientation. A pose out of reach moves nothing, and the result names reachable poses nearby.
- `move_both(left, right)`: both arms' grasp points at once, each to a position.
- `set_gripper(arm, command)`: close or open one gripper until the fingers stop; the result says whether something
  is held.
- `move_waist(forward, up, turn_deg, lean_deg)`, `move_base(forward, left, turn_deg)`: the waist and the wheeled
  base.
- `home(arm="both")`: return an arm to the joint angles it had when the episode started.
- `wait_for_check(checks=1)`: hold still until the benchmark's next stage check has seen the scene.

Perception and state:

- `locate(target, camera)`: find an object by words (SAM3) or at a pixel and measure it in 3D from the depth image:
  centre, top, the surface it stands on, extent, tilt, and the yaw of a top grasp across it.
- `segment(camera, text=..., row=..., col=...)`: the object's region in the current image.
- `back_project(row, col, camera)`: the point seen at one pixel.
- `state()`, `image(camera)`, `show(camera)`, `artifact(name)`: the recorded state of both arms, the images, and
  what the model looks at.

??? note "API reference: what the agent reads, generated from `pyrualean.robocoliseum` when these docs are built"

    <!-- api-reference: robocoliseum -->
