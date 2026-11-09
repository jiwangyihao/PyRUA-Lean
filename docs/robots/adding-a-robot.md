# Adding a Robot

The native branch reuses each registered Robot class, host, backend and
knowledge text. The benchmark keeps its simulator and authoritative verdict;
the Python Robot Runtime exposes the supported capabilities over authenticated
MCP, and the official DeepSeek Harness owns planning and native PTC execution.

XPolicyLab is one benchmark integration route, with [RoboDojo](robodojo.md)
as an existing reference. [RoboColiseum](robocoliseum.md) uses GenieSim's
inference protocol instead. Do not add a new planner loop to a robot host.

## How a native episode runs

1. The supervisor selects the registered adapter and starts its Python host.
   The host builds the backend, Robot instance and task card.
2. The Robot Runtime publishes an identity-bound readiness document only
   after backend and authenticated MCP readiness.
3. The official Harness validates the capability manifest before submitting
   model input. Only `run_code` is directly callable; Robot calls use its
   generated program SDK.
4. A primitive computes native actions from observations. The benchmark
   client steps the simulator and supplies subsequent observations through
   its own bridge protocol.
5. Terminal state closes new admission. Cancellation must unblock and drain
   Python work before verdict collection, snapshots and owned-resource
   teardown. The model declaration is not the benchmark verdict.

For XPolicyLab, `pyrualean.hosts.xpolicylab_bridge` adapts `update_obs` and
`get_action` into the environment stepped by primitives. This bridge is
separate from the authenticated Robot MCP transport.

## What a robot needs

| Piece | File | RoboDojo |
|---|---|---|
| Robot class: the API the agent writes against, one method per primitive with typed results; its docstrings are the API reference in the prompt | `src/pyrualean/<robot>.py` | `robodojo.py` (`RobodojoRobot`), specialised by `robodojo_xpl_rgb.py` |
| Primitives: motion, gripper and perception of this library's own, computed from the observation | `src/pyrualean/hosts/<robot>_tools.py` and helpers | `robodojo_tools.py`, `robodojo_kinematics.py`, `robodojo_sight.py` |
| Toolkit: the primitives over an environment that has only an observation and an action, with each step's images and state recorded | `src/pyrualean/hosts/<robot>_native.py` | `robodojo_native.py` |
| Host: builds the toolkit over the bridge and writes the task card; for `pyrualean play` on one machine it also starts the benchmark's client | `src/pyrualean/hosts/xpolicylab_<benchmark>.py` | `xpolicylab_robodojo.py`, `xpolicylab_robodojo_rgb.py` |
| Knowledge: one text for every task | `src/pyrualean/knowledge/<robot>.md`, `<robot>-novla.md` | `robodojo_xpl_rgb.md`, `robodojo_xpl_rgb-novla.md` |
| Adapter: XPolicyLab's policy directory | `integrations/xpolicylab/PyRUA_Lean/` | the same directory |

Shared native components are the Robot service, canonical value/image
transport, official AgentLoop/PTC/Node services, attachment projection and
episode lifecycle guards. New robots do not add runtime selectors,
private executors or copied model loops.

## The robot class

- Every public method and property is rendered into the API reference from its signature and docstring, so write
  them for the model; everything host-facing starts with `_`.
- Results, not exceptions: what a primitive measured (`reached`, `found`, how wide the gripper is) is a field of a
  frozen result dataclass. `ValueError` for bad arguments, `ToolError` when a tool fails, `EpisodeFinished` once the
  episode is over.
- A member the benchmark cannot support goes into `ABSENT_MEMBERS` instead of answering with a constant: RoboDojo
  judges only the final scene, so its robot has no `done`.
- Only what a program cannot compose from other primitives is a primitive; the knowledge text says how to compose
  the rest (on RoboDojo a twist is a `move_to` with another `roll`, a button press a `move_to` past the surface).
- Nothing privileged: the primitives read the observation the client sends, and constants of the embodiment and
  the default scene taken from the benchmark's public configuration.
- The class subclasses `RobotBase` (`src/pyrualean/_robot.py`): it declares `CAMERAS`, `IMAGE_ARTIFACTS`,
  `ON_MOTION_IMAGES`, `STATEFUL_TOOLS`, `RESULT_TYPES` and `VLA_PRIMITIVES`, implements `_state_from_envelope` and
  `_summary_dict`, and sends every primitive through `_readonly` or `_stateful`.
- The module ends with its registration, `ADAPTER = RobotAdapter(name=..., robot_cls=..., host=..., knowledge=...,
  blurb=...)`, with the XPolicyLab host as `host`, and the robot's name goes into `ROBOTS` in
  `src/pyrualean/robots.py`: `get_adapter` refuses any other name.

## The adapter

`integrations/xpolicylab/PyRUA_Lean/` records the upstream XPolicyLab policy
integration. Its historical planner settings are not native `play` options.
For the native path, integrate through the registered host and Robot Runtime;
validate the benchmark-specific client lifecycle separately.

| File | Role |
|---|---|
| `deploy.yml` | Historical XPolicyLab policy configuration; not the native Harness profile or common CLI contract. |
| `model.py` | Existing upstream per-trial policy integration. Do not treat its old planner loop as the native product entry point. |
| `deploy.py` | XPolicyLab's evaluation loop with three changes for a policy that thinks between actions: ask again on "wait", end the episode on an empty answer, and pass the step count and limit with every observation. It reports the verdict back through `trial_end`. |
| `eval.sh`, `setup_eval_policy_server.sh`, `setup_eval_env_client.sh` | XPolicyLab's entry scripts. |
| `install.sh`, `download_assets.sh` | The policy environment and SAM3's checkpoint. |
| `README.md` | XPolicyLab's policy README: installation, evaluation, configuration and notes. |

## The knowledge text

`knowledge/<robot>.md` (and `<robot>-novla.md` without the VLA primitives) is the same for every task: frames and
units, how each primitive behaves, how to judge progress from the images, and the benchmark's success rules that
an instruction does not spell out (RoboDojo, for most tasks: both arms back at their start pose, the grippers open). No task
recipes.

## Checking a new robot

1. Unit tests against a scripted environment, for every primitive and the API reference (`tests/test_robodojo*.py`).
2. XPolicyLab's debug client, which exercises the loop, the action keys and their dimensions without a simulator
   or a model: `EVAL_ENV_TYPE=debug bash eval.sh <bench_name> <task> ...`.
3. Exercise the registered host through native `pyrualean play`, supplying
   explicit robot, task, provider, model and fresh output directory. Put
   supported host startup options after `--`; RoboDojo needs its source
   checkout and compatible simulator environment.
4. Verify actual official executor/MCP behavior, including complete values,
   images, capability rejection, failed-finish recovery, terminal admission,
   cancellation/drain and credential isolation.
5. Validate a real benchmark episode separately before reporting simulator
   success. Scripted fixtures and debug clients do not establish that result.
