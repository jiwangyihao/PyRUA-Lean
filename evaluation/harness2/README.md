# Harness 2 real-simulator evaluation

> **Quickstart / Latest Recipe (`6b83b94+`)**: For the up-to-date end-to-end build, non-SG gateway routing, 4-patch `episode.py` launch commands, Cold→Warm skill transfer, and verification checklist, see **[RECIPE.md](RECIPE.md)**.

This directory drives the **official DSH host** and a real RoboCasa365 simulator. In direct DAG mode the episode coordinator, DSH, PTC execution and simulator all run on the selected GPU node, without a scheduler. Only the OMP-backed model gateway stays on the controller. The earlier split deployment ran the coordinator and DSH on the controller. Neither mode uses a learned VLA or a substitute agent/tool loop.

For the release-bound second audit, see [round-two mechanism results](round2-results.md) and [per-attempt evidence](round2-results.json). These are distinct from the original scored ablation.

## Safety and evidence boundaries

- Start only newly authorized experiments. Do not discover, attach to, stop, or modify other jobs, mounts, or run directories.
- Keep OMP credential discovery/refresh and the provider gateway on the controller. In direct mode give the target host only the dedicated per-run gateway capability, outside the study, source and generated-code workspace. Never copy an upstream token, account database or credential directory to the node.
- `remote_bridge.py` binds literal `127.0.0.1` and requires a distinct owner-private bridge bearer before **every** RPC. It refuses VLA primitives.
- `episode.py` creates separate local MCP, host-control, and policy-clock capabilities. The host-control socket remains PID-bound. Tokens are passed in process environments or private files, not prompts, argv values, reports, or git artifacts.
- Test rejection of unauthenticated requests before model or simulator work. In direct mode the simulator and coordinator share a node-local loopback; forward only the model endpoint. In split mode verify the simulator bridge before forwarding it. A rejected request must not create an episode.
- Use an owner-private, executable `/var/tmp` tree for the staged host. Keep the existing SDK workspace policy: `bwrap` is not the only supported runner; the maintained host also accepts `landlock-run` with partial enforcement if its real workspace/control-write probe passes. No system-wide sandbox installation or kernel-policy change is required by this deployment.
- Raw RGB, NPZ, videos, complete traces, and generated repositories stay in private evidence directories. Only sanitized metrics, reports, code, and input hashes belong in git.

## Prerequisites

The authorized host for the recorded study was `dag-gpu-9022`. Its existing **read-only dependency assets**, not live services, were:

```sh
SIM_PY="$HOME/pyrualean-repro/robocasa/venv/bin/python"
RPENT="$HOME/pyrualean-repro/robocasa/RPent"
ASSETS="$HOME/pyrualean-repro/robocasa/assets"
```

A launch needs Node >=24.9, the pinned DSH `0.2.2-rc.1` peers, Python MCP/runtime dependencies, the RoboCasa assets, and a free authorized GPU allocation. Inspect GPU capacity, not other jobs' state. The recorded runs shared GPU 1; they are not exclusive-resource performance measurements.

The repository's native v1 launcher is not the DSH v2 protocol. `episode.py` explicitly composes the versioned `pyrualean.sdk_ptc_surface.SdkPtcSurface` and `HostControlServer` with the official DSH launcher. Its remote backend honors exact recorded-step artifact reads while the next action runs.

## Direct GPU-node execution (no scheduler)

Choose a DAG node with the RPent environment/assets, an executable owner-private staging filesystem and sufficient **current** GPU headroom. A free-memory sample is not an exclusive lease. Use a new `/var/tmp` deployment root. The controller builds and holds OMP auth; the node runs the official coordinator, DSH service, PTC programs, simulator bridge and RPent. Do not move the OMP database, cloud keys, HOME, or experiment capabilities in the software archive.

**Controller:** use the [tested release workflow](#round-two-test-freeze-and-verify-before-a-new-run) and a **fresh dedicated** gateway. Pack its Phase-A artifacts and register its gateway for one unique run ID:

```sh
python3 -B "$E/dag_bundle.py" pack --phase-a-root "$STUDY" --coordinator "$COORDINATOR"   --node "$NODE24" --uv "$UV" --wheelhouse "$WHEELS" --out "$TRANSFER/bundle.tar.gz"
python3 -B "$E/dag_gateway.py" export --ready "$STUDY/gateway/ready.json"   --phase-a "$STUDY/phase-a.json" --run-id "$RUN_ID" --out "$TRANSFER/controller-gateway.json"
```

The wheelhouse is the ten hash-pinned, CPython-3.10-compatible PTC distributions; packing produces an inventory, archive SHA256 and independent bootstrap/manifest pins. Transfer the archive, both sidecars, `dag_bundle.py`, and the safe gateway metadata through verified SSH. Copy **only this gateway's random local capability** via SSH stdin to an exclusive `0600` file outside the target study, source and workspaces. The simulator uses a different, target-generated capability. Use `umask 077` and private (`0700`) parent directories on both machines.

Native compatibility is checked through the official SDK → DSH boot → Cordis loader entry point. Finding a `.node` file or loading it by absolute path is insufficient: its own resolver must see the tested platform dependency. The bundle recreates pnpm's shared fallback only for names and exact targets already in the reachable graph, without a global `NODE_PATH`. A no-model `sdk-minimal` session can also verify the real working-directory RPC before any simulator episode.

Forward **only** the controller gateway. With a dedicated SSH control socket on the controller:

```sh
FORWARD="127.0.0.1:0:127.0.0.1:$CONTROLLER_GATEWAY_PORT"
PORT=$(ssh -S "$MUX" -O forward -R "$FORWARD" "$HOST")
ssh -S "$MUX" "$HOST" "ss -H -ltn 'sport = :$PORT'"
```

Require a literal `127.0.0.1:$PORT` listener, **not a wildcard**. Do not enable agent forwarding, a general HTTP proxy, or `GatewayPorts`. Model requests without the capability must fail. Copy the genuine ledger prefix of this dedicated controller gateway to `study/controller-ledger/requests.jsonl` **after staging and before binding**; mirror subsequent rows over the authenticated channel. Check the final ledger hash before scoring. A delayed/missing receipt is not zero retries or free usage.

**Target:** verify the bootstrap and archive against the controller's independent SHA256 pins before running them. `PAYLOAD` must not yet exist. This runs the real target interpreter/library, Node and SDK peer-resolution probes, not a relabelled controller `verification.json`:

```sh
python3 -B "$IN/dag_bundle.py" stage --bundle "$IN/bundle.tar.gz"   --manifest-sha256 "$MANIFEST_SHA" --python-base "$CPYTHON_31021_BASE" --out "$PAYLOAD"
E="$PAYLOAD/source/evaluation/harness2"; S="$PAYLOAD/study"
export PYTHONPATH="$PAYLOAD/source/src:$PAYLOAD/coordinator:$E"
export PYRUALEAN_COORDINATOR_ROOT="$PAYLOAD/coordinator" PYRUALEAN_SDK_PTC_SOURCE_ROOT="$PAYLOAD/source"
"$SIM_PY" -B "$E/dag_gateway.py" bind --study "$S" --metadata "$IN/controller-gateway.json"   --run-id "$RUN_ID" --base-url "http://127.0.0.1:$PORT/v1" --capability-file "$MODEL_CAP"   --ledger-mirror "$S/controller-ledger/requests.jsonl"
```

Run the simulator on the selected physical GPU directly; with no pre-existing device mask, pass its `nvidia-smi` index. Set `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`, and put the RPent virtual environment on `PATH`. In a dedicated foreground service:

```sh
"$SIM_PY" -B "$E/remote_bridge.py" --root "$SIM_ROOT" --rpent "$RPENT" --assets "$ASSETS"   --gpu "$GPU" --token-file "$SIM_CAP" --ready-file "$OPS/bridge-ready.json"
```

Run the existing episode / System 1 / Code Evolution drivers **on this same node**. Use `--authorization "$S/stage-b.json"`, `--packages "$S/runtime/packages"`, `--node "$S/runtime/bin/node"`, `--gateway-ready "$S/gateway/ready.json"`, `--model-patch "$E/model/cordis.patch.yml"` on gated drivers, the target loopback simulator URL from `bridge-ready.json`, and `--bridge-token-file "$SIM_CAP"`. Evolution also verifies `$S/release/SHA256SUMS`; all new output goes below `$S/episodes`. For evidence join the target simulator ledger, target traces and the dedicated controller ledger mirror by episode/request ID. `episode.json` reports coordinator placement; `agent/created` reports the actual Node host/PID; `boot_begin` reports the bridge host/PID and selected device. Paths or a successful SSH login alone prove none of these.

Revoke only the owned gateway capability/forward and stop only the bridge and processes created for this deployment. `ssh -S "$MUX" -O cancel -R "$FORWARD" "$HOST"` removes the above forward. The split-host instructions below are for previous experiments, not a prerequisite for direct DAG runs.

## Fresh remote bridge and tunnel

Use new names and ports for every experiment. The following variables are examples to set from newly created resources, not endpoints to reuse:

```sh
REPO=/path/to/PyRUA-Lean
LOCAL=$(mktemp -d /var/tmp/pyrua-harness2-XXXXXXXX)
REMOTE=$(ssh dag-gpu-9022 'mktemp -d /tmp/pyrua-harness2-XXXXXXXX')
PORT=39480  # choose a currently free port for this NEW experiment
chmod 700 "$LOCAL"
ssh dag-gpu-9022 "mkdir -m 700 '$REMOTE/code'"
scp "$REPO/evaluation/harness2/remote_bridge.py" "dag-gpu-9022:$REMOTE/code/"
# Copy a frozen, explicit checkout's src/pyrualean into REMOTE/code/src.
# Do not copy credentials, run outputs, or an old live deployment.
tar -C "$REPO" -czf "$LOCAL/backend-source.tar.gz" src/pyrualean
scp "$LOCAL/backend-source.tar.gz" "dag-gpu-9022:$REMOTE/code/"
ssh dag-gpu-9022 "tar -xzf '$REMOTE/code/backend-source.tar.gz' -C '$REMOTE/code'"
```

Generate a new bridge-only capability on the remote host. The file path, but never the value, can appear in commands:

```sh
ssh dag-gpu-9022 "umask 077; python3 -c \"import secrets,pathlib; p=pathlib.Path('$REMOTE/bridge.token'); p.write_text(secrets.token_urlsafe(48)); p.chmod(0o600)\""
scp "dag-gpu-9022:$REMOTE/bridge.token" "$LOCAL/bridge.token"
chmod 600 "$LOCAL/bridge.token"
```

Start an owned SSH process **without forwarding** first:

```sh
ssh dag-gpu-9022 "PYTHONHASHSEED=0 PYTHONPATH='$REMOTE/code/src' MUJOCO_GL=egl \
  \$HOME/pyrualean-repro/robocasa/venv/bin/python '$REMOTE/code/remote_bridge.py' \
  --root '$REMOTE/episodes' --rpent \$HOME/pyrualean-repro/robocasa/RPent \
  --assets \$HOME/pyrualean-repro/robocasa/assets --gpu 1 --port '$PORT' \
  --token-file '$REMOTE/bridge.token'"
```

In another owned process, verify both missing and incorrect authorization return HTTP **401**, with no dispatch/episode artifact. Then forward only loopback:

```sh
ssh dag-gpu-9022 "curl -s -o /dev/null -w '%{http_code}\n' -X POST \
  http://127.0.0.1:$PORT/rpc -H 'content-type: application/json' --data '{\"op\":\"auth_probe\"}'"
ssh dag-gpu-9022 "curl -s -o /dev/null -w '%{http_code}\n' -X POST \
  http://127.0.0.1:$PORT/rpc -H 'content-type: application/json' \
  -H 'Authorization: Bearer deliberately-invalid' --data '{\"op\":\"auth_probe\"}'"
ssh -N -o ExitOnForwardFailure=yes \
  -L "127.0.0.1:$PORT:127.0.0.1:$PORT" dag-gpu-9022
```

After `ssh -N` starts, verify the **local end of the tunnel** reaches the remote bridge from another terminal. A listening port alone is not readiness:

```sh
test "$(curl --noproxy '*' -sS --max-time 5 -o /dev/null -w '%{http_code}' \
  -X POST http://127.0.0.1:$PORT/rpc --data '{"op":"auth_probe"}')" = 401
```

If SSH exits 255 with `Exceeded MaxStartups`, the server refused the connection before authentication. Keep the failed attempts. Close only your completed study's unused SSH sessions; do not change server limits. Recover with one owner-private control socket (`ssh -NTM -S "$LOCAL/control.sock" ...`) and reuse it (`ssh -S "$LOCAL/control.sock" ...`) to inspect the owned remote episode directory and ledger. Recheck the HTTP response through that tunnel. Only start a fresh cohort after reconciling every prior attempt; never replay a physical action whose completion is uncertain.

The bridge serializes stateful actions, exposes only the no-VLA backend allowlist, and permits pinned artifact reads without the action lock. `start` uses an exclusive new episode directory; `close` drains only the simulator resources it created. Never replay an uncertain robot effect automatically.

## Frozen local DSH and Python runtimes

Use the integration owner's released **built** outputs, not WIP packages. Put each release in its own immutable directory. Do not overwrite a release used by an active episode. Copy `lib`, package metadata, and Cordis patches together, and resolve their pinned dependencies through the installed peer tree.

For `reg-py-json`, the product verifies a manifested deployment with:

```text
RUNTIME/
  manifest.json
  bin/node
  python/base/                 # CPython 3.10.21
  python/libs/                 # venv created from this exact base
  python/provenance.json
  packages/dsh-pyrualean/{lib,cordis.patch.yml,package.json,node_modules}
  packages/dsh-code-evolution/{lib,cordis.patch.yml,package.json,node_modules}
  packages/dsh-ptc-system1/{lib,cordis.patch.yml,package.json,node_modules}
```

`stage_runtime.py` creates both required metadata files and verifies them with the actual staged product resolver. Each output path must be new and outside `/tmp`. Inputs are immutable built releases containing `packages/` and a published `SHA256SUMS`; do not point it at WIP source or a live coordinator directory.

```sh
# REPO and LOCAL are the explicit checkout and fresh /var/tmp root from above.
# Set these two values to the integration owner's approved baseline release.
: "${BASELINE_RELEASE:?Set the immutable baseline release root}"
: "${BASELINE_RELEASE_SHA256:?Set its published SHA256SUMS digest}"
# Recorded fixed-Python candidate release (replace together for a NEW approved build).
CANDIDATE_RELEASE=/var/tmp/pyrua-T1T2-python.0CDwOOuL
CANDIDATE_RELEASE_SHA256=aca27520fbe0a4c279b2f199eea166a8696e1a40d580625eb1070d05d9cc7a2f

python3 -m venv "$LOCAL/staging-tools"
"$LOCAL/staging-tools/bin/pip" install uv
npm install --prefix "$LOCAL/node-toolchain" --no-audit --no-fund node@24.12.0
UV="$LOCAL/staging-tools/bin/uv"
NODE24="$LOCAL/node-toolchain/node_modules/node/bin/node"

python3 "$REPO/evaluation/harness2/stage_runtime.py" \
  --release "$BASELINE_RELEASE" --release-manifest-sha256 "$BASELINE_RELEASE_SHA256" \
  --peer-packages "$REPO/packages" --node "$NODE24" --uv "$UV" \
  --out "$LOCAL/runtime-baseline"
python3 "$REPO/evaluation/harness2/stage_runtime.py" \
  --release "$CANDIDATE_RELEASE" --release-manifest-sha256 "$CANDIDATE_RELEASE_SHA256" \
  --peer-packages "$REPO/packages" --node "$NODE24" --uv "$UV" \
  --python-base "$LOCAL/runtime-baseline/python/base" \
  --out "$LOCAL/runtime-candidate"

BASELINE_PACKAGES="$LOCAL/runtime-baseline/packages"
CANDIDATE_PACKAGES="$LOCAL/runtime-candidate/packages"
NODE="$LOCAL/runtime-candidate/bin/node"
cat "$LOCAL/runtime-baseline/verification.json" "$LOCAL/runtime-candidate/verification.json"
```

The helper copies only manifest-listed release files, links their installed peer trees, copies Node into the fresh sandbox-visible root, and independently provisions CPython 3.10.21 plus the five pinned distributions. The optional `--python-base` accepts a standalone base, never an old venv. It writes the **observed complete** lower-case distribution/version inventory to `python/provenance.json`, writes `manifest.json` with the staged relative paths and hashes, rereads and checks both files, and exercises the actual deployed `deploymentRoot()` / `pythonExecutable('reg-py-json')`. It also checks the Python realpaths and pinned package inventory and resolves the installed DSH peers. `verification.json` records the results and metadata hashes. No simulator, agent loop, model request, or credential store is started.

Peer dependencies are explicit links, not vendored copies: preserve the resolved peer paths and their locked versions while the runtime is used. The verification receipt records the paths. This staging helper does not claim that moving only the new directory to another machine carries those dependencies with it.

The helper rejects output paths overlapping the release, peer-package trees, or supplied standalone Python base **before creating any output**. It hashes and parses the same checksum-manifest byte snapshot. Its source-base probe disables Python bytecode writes; the internally downloaded base is the intentional fresh-root exception.

### Round two: test, freeze, and verify before a new run

With the dependencies above installed and the coordinator migration applied, run from the current checkout. `STUDY` must be a new path outside `/tmp` and both checkouts. `COORDINATOR` points to the real DAGroup-coder sources, not its embedded legacy robot checkout. Use the same local Bun and Node binaries throughout.

```sh
"$REPO/.venv/bin/python" "$REPO/evaluation/harness2/round2_release.py" prepare \
  --coordinator "$COORDINATOR" --out "$STUDY" --node "$NODE24" --uv "$UV" --bun "$BUN" &&
"$REPO/.venv/bin/python" "$REPO/evaluation/harness2/round2_release.py" serve \
  --root "$STUDY" --bun "$BUN" --probe-decisions
```

`prepare` compiles the three packages in a fresh tree, tests their compiled output, runs project-root pytest with the real coordinator, and stages those exact bytes. An optional `--python-base` can reuse an immutable standalone CPython 3.10.21 installation. `serve` keeps its authenticated gateway in the foreground. Use the printed `stage-b.json` only for new experimental directories below its `output_parent`. If no verified OpenAI Platform binding is available, the default gateway refuses startup; an explicitly chat-only gateway can evaluate T2, not T1. Do not assert an official billing/credential origin for an unverified provider alias. Never put an upstream key in a shell argument, environment variable or report.

For a coordinator-only check with both source checkouts installed, set `PYRUALEAN_COORDINATOR_ROOT="$COORDINATOR"` and run `"$REPO/.venv/bin/python" -m pytest integrations/dsh-sdk-coordinator` from the next checkout. For SDK PTC bundle selection set `PYRUALEAN_SDK_PTC_SOURCE_ROOT="$REPO"`; non-PTC transports keep their legacy source pin. One successful packaging or offline test is not a live admission, physical effect, or speedup measurement.

For a controlled pre-start release transition, a study root may contain:

```json
{
  "schema": "pyrualean-harness2-runtime-selection-v1",
  "variants": {
    "reg-py-json": {
      "evolution": {
        "packages": "/absolute/new/immutable/packages",
        "checksum_manifest": "/absolute/new/release/SHA256SUMS",
        "release_manifest_sha256": "<published SHA256SUMS digest>",
        "reason": "explicit release selection"
      }
    }
  }
}
```

The driver verifies the manifest hash and every selected package file before simulator startup, records requested/effective paths, and never changes artifacts during an episode. Both compared Python evolution arms must use the same release.

## Local model route

Start the authenticated gateway documented under `model/` using the official local OMP SDK/credential path. Pass its new private `ready.json` to the episode driver. The driver reads only that ready file's **local gateway** bearer file; it sets `PYRUALEAN_MODEL_EXTERNAL_CREDENTIALS=1` so the product overlay supplies exactly one credentials service.

The model overlay supplies real image input, streamed tool-argument deltas, request IDs, episode attribution, native role/session attribution, actual token usage when reported, and a catalog-equivalent price. Missing/zero-only unverifiable usage stays unavailable. Subscription invoices/incremental charges are not observable. The official DSH agent, subagent forks, PTC executors, and sandbox remain in control.

## Episode and paired matrix

An end-to-end smoke must precede efficacy claims. Label it as a smoke: safe real gripper action, recorded RGB feedback, and an explicit non-success finish. Do not count a smoke as kitchen-task success.

```sh
PYTHONPATH="$REPO/src" "$REPO/.venv/bin/python" "$REPO/evaluation/harness2/matrix.py" \
  --simulator-url "http://127.0.0.1:$PORT" --bridge-token-file "$LOCAL/bridge.token" \
  --gateway-ready /absolute/new/gateway/ready.json \
  --baseline-root "$BASELINE_PACKAGES" \
  --candidate-root "$CANDIDATE_PACKAGES" \
  --node "$NODE" \
  --model-patch "$REPO/evaluation/harness2/model/cordis.patch.yml" \
  --out "$LOCAL/study" --variant reg-ts \
  --arms native-ptc system1-text system1-vision system1-admission evolution-full evolution-streaming \
  --seeds 0 1 --task PrepareCoffee --budget-s 300 --tag paired
```

Run `reg-py-json` on a separately owned simulator or after the first matrix, never concurrently through the same bridge. Episode and matrix entrypoints default to 40 program/turn slots; use `--max-turns 100 --max-executions 100` explicitly for a 100-call Composite protocol. The selected limits are recorded and applied to both the host ready contract and the owned execution surface; keep them identical across compared arms. The policy wall deadline remains independent. RoboCasa's simulator-frame limit is nominal in this backend; report actual frames rather than claiming it enforced a frame cap. Arm order reverses on alternate seeds. No automatic retries occur. The source task, seed, initial proprioception and RGB hashes are recorded for pairing.

Arms:

| Arm | Configuration |
|---|---|
| `native-ptc` | No System1 or evolution overlay |
| `system1-text` | System1 text-only private observation; admission off |
| `system1-vision` | System1 real recorded multi-view RGB + state; admission off |
| `system1-admission` | Same visual monitoring plus asynchronous prewrite/admission |
| `evolution-full` | Current safe executor, full-trigger scheduling, improve-first/layer barriers (`STREAMING=0`, `LEGACY_BARRIERS=1`) |
| `evolution-streaming` | Streaming declaration dispatch + dependency DAG (`STREAMING=1`, `LEGACY_BARRIERS=0`) |

The full-trigger comparator is a legacy **schedule on the same safe executor**, not an unsafe bit-for-bit old plugin. Every arm/language has its own external code repository. Natural-policy episodes may emit no declarations: that is an inactive mechanism, not evidence that parallel forks helped.

`mechanism.py` now delegates to the round-two controlled driver below. Older Python-only mechanism artifacts remain immutable; the new driver does not resume them or update historical reports.

### Matched LIBERO Pi0.5/SAM3 recording (T2)

For the double-mug task, pass `--robot libero --suite libero_10_swap --task 4 --primitives full` to both `episode.py` and `demo_baseline.py`. Give `remote_bridge.py` and `demo_baseline.py` the same `--vla-manifest` pointing to the installed `models/resource-manifest.json`; start the bridge with `--robot libero --primitives full`. The manifest binds both private model servers to their installed checkpoints. Do not pass RLDX paths or shared policy endpoints. Record each arm with `demo_camera.py wrap --robot libero` before `--`. RoboCasa remains the default.

Run seed 2 with an empty skill repository and seed 3 with that same repository. Each original arm starts fresh. Match main-model effort, camera settings, environment-step limit, turn limit and wall-clock budget. For each take retain the raw result, request and action logs, paired camera frames, and final `camera-coverage.json`. A nonempty journal alone cannot prove the last physical step was captured. The harness qualification also cites the hashed bridge ledger; the original qualification cites its hashed launch and native calls.

Publish only when the simulator reports success on both arms at both seeds, the cold trace shows overlapping completed forks publishing distinct skills, and the warm trace shows completed calls to an unchanged cold version. Report measured overlap separately from wall-clock time or foreground waiting.

### Matched physical disturbance recording (T1A)

For the disturbed pair, pass `--slip-target OBJECT` before `--` in both `demo_camera.py wrap` invocations. Register the same free task object, scene, seed and camera settings before either take. Without this option the recorder does not intervene. The first uninterrupted native bilateral grasp that lifts the target at least 25 mm triggers one 120 mm translation along world +X before the next physics step. Regrasping cannot trigger it again.

`disturbance.json` records the native step, host clocks, measured positions, detachment and the exact trigger/parameters for the renderer. A requested slip that never fires or cannot be verified invalidates the disturbed take. A slip receipt alone does not prove an online early stop, successful recovery or a matched task result.

### Round-two System 1 admission pair

`run --admission-only --stereo-observation` adds the native right-side RoboCasa camera to the private System 1 view list (`agentview`, `wrist`, `agentview_right`). The first two remain the recorded RGB images; the third is rendered at 768×768 before the physical action lock is released. Reads require an absolute recorded step and never render again. The right frame is published only after the native end receipt; capture or ledger failure cannot turn an already completed action into another action. The default two-camera evidence and the model-visible tool surface are unchanged. A stereo trial must join the native camera, step and PNG digest to the actual outbound judge request (`native_stereo_wire_identity`), in addition to the physical execution gates.

To isolate a **new** paired check without replaying the four already measured monitor cases, use `round2_system1.py run --admission-only`. Supply the same `--authorization`, staged `--packages` and `--node`, `--gateway-ready`, `--model-patch`, `--simulator-url` and owner-private `--bridge-token-file` as the full protocol; `--out` must be a fresh child of the authorized episode directory. Both TS and Python are registered before either starts. `--variant` is incompatible with this mode. No filter changes a prompt, admission threshold, wait, or action budget.

For a separately preregistered timing study, `run --admission-only --candidate-wait-ms 6000` sets the hard post-program join cap for both languages (range `0..15000`, default `2000`). The initial window depends on predecessor overlap; only recent public output before that cutoff can extend it once within the cap. Author and episode deadlines, fresh state, the Decisions conjunction and serial dispatch gates are unchanged. Use the preregistration, episode metadata and native `candidate-wait` events to distinguish requested bounds, actual waits, declines and timeouts. A missing event is not a zero-duration successful wait.

For a directly recorded admission episode, `episode.py` accepts three independent timing controls: `--candidate-wait-ms` bounds the post-program join, `--prewrite-timeout-ms` bounds the background author, and `--admission-evaluate-timeout-ms` bounds the admission judge. For example: `--monitor admission --candidate-wait-ms 8000 --prewrite-timeout-ms 25000 --admission-evaluate-timeout-ms 12000`. The last two flags require positive milliseconds; omitting either leaves that plugin deadline unchanged. Explicit values appear in both `command.json` and `episode.json`.

After both attempts end, copy the owned bridge ledger locally. `round2_system1.py summarize --root "$PAIR" --bridge-ledger "$LEDGER" --gateway-ledger "$GATEWAY_LEDGER" --output "$NEW_RESULT"` joins dispatches to physical work. An SSE/HTTP completion, a candidate, a denial, and a completed speculative execution are separate events. An admission-only pair cannot authorize the formal ablation.

### Round-two T2 Stage-B protocol

Only launch after Main verifies Stage A and issues the shared `round2_gate.py` authorization binding the staged release, fresh gateway and approved output parent. `round2_evolution.py protocol` prints the fixed protocol without any dispatch. `run --cohort all` executes **12 sequential episodes**: natural TS cold, Python cold, TS warm, Python warm, then controlled cold TS full/stream, Python full/stream, followed by the same controlled warm order. Every episode uses `PrepareCoffee`, seed **1**, no VLA, 40 turns/executions and the same per-cohort budget (natural 600s, controlled 180s). All attempts, including failed cold attempts, retain their unconditional warm partner; there are no automatic retries.

For an independent controlled-language check, pass e.g. `--cohort controlled --variant reg-py-json --seed 2` to `protocol` and `run`. The default cohort still uses seed 1. Selection preserves both triggers and both cold/warm phases in fixed order. The simulator seed is part of every episode ID and launch; reports reject mixed seeds or duplicate cells. A targeted run cannot certify an unmeasured language, the natural cohort, or Stage C.

Natural pairs receive **no extra prompt**, start empty, and share only their own language-specific cold/warm repository. Controlled full/stream repositories are separate, initialized with byte-identical per-language pure helpers through the product store. Controlled prompts use inline declarations, `@module` and `@improve` (never structured JSON arrays), three independent helpers, one parameterization, real gripper/state/camera calls and an explicit non-efficacy `stuck` finish. There are no artificial waits or filler. Full/stream also differ in legacy layer-barrier versus DAG scheduling; these are **not trigger-only, cache-controlled or statistically estimated efficacy comparisons**.

The base task prompt distinguishes ephemeral local variables/inline helpers from published repository functions; it must not negate the runtime's persistence contract. Natural requests still contain only the authentic task, API and operating knowledge, with no declaration quota or controlled diagnostic directions. Authoring guidance explains stub-only publication and direct catalog-function reuse in the product prompt. A change to either prompt requires new matched TS/Python cold/warm evidence on a newly frozen release, never relabeling the earlier run or selecting only successful cold attempts.

```sh
PYTHONPATH="$REPO/src" "$REPO/.venv/bin/python" "$REPO/evaluation/harness2/round2_evolution.py" run \
  --cohort all --authorization "$AUTH" \
  --packages "$CANDIDATE_PACKAGES" --node "$NODE" \
  --checksum-manifest "$RELEASE_MANIFEST" --checksum-sha256 "$RELEASE_SHA256" \
  --gateway-ready "$NEW_GATEWAY_READY" --model-patch "$REPO/evaluation/harness2/model/cordis.patch.yml" \
  --simulator-url "$NEW_SIMULATOR_URL" --bridge-token-file "$NEW_BRIDGE_TOKEN_FILE" \
  --out "$LOCAL/t2-round2"
```

Use `--cohort natural` or `--cohort controlled` with **different new roots** to launch the slices separately; `mechanism.py` accepts the same launch flags and selects controlled. Do not launch any concurrent episodes through one bridge. The simulator-frame limit is nominal as noted above; only actual recorded frames are evidence.

The independent stream check makes exactly **10 sequential real-provider calls, alternating TS/Python (5+5)** with fresh prompts, 120s request deadlines and 4096 output-token caps. It **never executes returned code**, calls robot tools, evaluates strings, prints provider bodies, records raw reasoning, supplies fake fallbacks or retries. `trace.mjs` observes actual fully assembled `llm/stream` `run_code` schemas without creating an executor or changing requests. Supply new **native-PTC and evolution traces for both languages using this same staged product launch**; task success is irrelevant to schema eligibility. The check requires exact baseline/evolution parameter equality and no obsolete fields/unions, then validates complete SSE, strict JSON, the actual product argument schema and language syntax. Refusals, truncation, network failures and malformed arguments are distinct failed outcomes, not `0/10` successes.

Stream diagnostics distinguish `provider_stream_error` (an in-band error, including HTTP 200 SSE) from `stream_protocol_error`, malformed tool arguments and transport exceptions. They retain safe request IDs, observed finish/DONE counts, argument byte counts/SHA-256, nonempty delta counts and strict JSON validity through the first stream fault.

A final closing brace is only a structural hint; neither it nor valid JSON is a success without the complete protocol and existing schema/syntax gates. `upstream_sequence_gaps: null` means the chat wire supplies no upstream sequence numbers, not zero loss. Error bodies, argument text and private reasoning are not persisted. These fields apply only to new captures; never rewrite a scored attempt or infer the withheld provider cause from a generic error envelope.

```sh
"$REPO/.venv/bin/python" "$REPO/evaluation/harness2/round2_evolution.py" stream-smoke \
  --authorization "$AUTH" --packages "$CANDIDATE_PACKAGES" --node "$NODE" \
  --checksum-manifest "$RELEASE_MANIFEST" --checksum-sha256 "$RELEASE_SHA256" \
  --gateway-ready "$NEW_GATEWAY_READY" --model-patch "$REPO/evaluation/harness2/model/cordis.patch.yml" \
  --baseline-ts "$BASELINE_TS_TRACE" --baseline-python "$BASELINE_PY_TRACE" \
  --evolution-ts "$EVOLUTION_TS_TRACE" --evolution-python "$EVOLUTION_PY_TRACE" \
  --out "$LOCAL/t2-round2-stream"

# Copy only the newly owned simulator bridge ledger locally before reporting.
"$REPO/.venv/bin/python" "$REPO/evaluation/harness2/round2_evolution.py" report \
  --roots "$LOCAL/t2-round2" --bridge-events "$NEW_LOCAL_BRIDGE_LEDGER" \
  --stream-report "$LOCAL/t2-round2-stream/stream-report.json" --out "$LOCAL/t2-round2-gates"
```

Prefer native schema observations from the new monitor-free or T1 main episodes. If neither is available, obtain native schemas independently without simulator or provider calls:

```sh
"$REPO/.venv/bin/python" "$REPO/evaluation/harness2/round2_evolution.py" schema-capture \
  --authorization "$AUTH" --packages "$CANDIDATE_PACKAGES" --node "$NODE" \
  --checksum-manifest "$RELEASE_MANIFEST" --checksum-sha256 "$RELEASE_SHA256" \
  --gateway-ready "$NEW_GATEWAY_READY" --model-patch "$REPO/evaluation/harness2/model/cordis.patch.yml" \
  --out "$LOCAL/t2-round2-native-schemas"
BASELINE_TS_TRACE="$LOCAL/t2-round2-native-schemas/reg-ts/trace.jsonl"
BASELINE_PY_TRACE="$LOCAL/t2-round2-native-schemas/reg-py-json/trace.jsonl"
```

This fallback launches two real SDK-native single-step sessions with the staged product runtimes and official executor. It disables the robot episode plugin, restricts capabilities, uses a read-only sandbox, denies every tool execution, captures the actual assembled `llm/stream` schema, then deliberately stops **before adapter dispatch**. There are **zero provider requests and zero executed tools**, not fake model responses. Separate `schema-session.json` receipts bind the trace, release, Node and model patch; these sessions are never counted as physical cohort evidence or as any of the ten stream-check calls. All three gated commands bind the supplied Node and model patch through the shared Stage-A authorization.

Reports are exclusive-created outside repositories. `gates.json` hashes source evidence and keeps simulator success separate from mechanism gates. It reports native fork start/end/overlap, typed repair categories, unknown cancellation causes, tool errors, remote completed motion calls, actual exposed child wait, and v2 body-entry/completion counters. Warm version credit requires unchanged before/after source hashes **and no intervening module mutation**; missing counters remain unknown, not zero, and completed bodies are not inferred from enclosing program success. Wait reduction is preregistered as at least **250ms and 10%** with observed streaming overlap. Missing joins, missing bridge evidence, mismatched pairs, incomplete cells or a failed stream call keep T2 closed. A T2 pass never authorizes Stage C by itself: Main must also verify all T1 gates and the nonzero-baseline benchmark requirement.


## Analysis, adjudication, and reporting

```sh
python evaluation/harness2/analyze.py \
  --root /absolute/scored-root --root /absolute/other-new-scored-root \
  --diagnostic-root /absolute/new-mechanism-root \
  --gateway-ledger /absolute/new/gateway/requests.jsonl \
  --bridge-ledger /absolute/new/bridge.jsonl \
  --adjudications /absolute/new/review/adjudications.jsonl \
  --case-map /absolute/new/blinded/evidence/mapping.json \
  --out /absolute/new/report-directory
```

- Every planned attempt remains in its cohort denominator, including malformed model output and assembly/planner failures. Pre-start infrastructure refusals are separately counted.
- Success comes only from the environment predicate. Completed host execution is not task success.
- Report main stream wall, **actual exposed child lifetime intersection**, materialization wall, measured remote motion/tool wall, and counts separately. These intervals may overlap.
- Include all forks, including cancelled speculative forks and repairs, in accounting. Never treat cancelled/missing usage as free.
- `materialized.reused`/catalog hits are distinct from measured invocation journals. Cross-episode runtime reuse requires matching pre/post module versions and actual new invocation records. The frozen release meters exported function wrappers; for a Python async function, a count proves wrapper invocation/coroutine creation, not necessarily that the coroutine body was awaited or completed. Confirm real robot effects separately.
- Small-sample mean/P95 is descriptive, not a significance claim. Different failed action trajectories cannot establish speedup.

`stop_cases.py` exports only completed, explicitly listed episodes into opaque case directories. It uses recorded simulator observations at exact existing steps, not new camera calls. Terminal task outcomes, arm labels, original stop reasons, and timings are omitted from reviewer packets; complete raw stop records are retained separately for eligibility verification. `adjudicate.py` consumes these packets with its preregistered rubric. Reviewer usage is separate. Unresolved cases remain in the denominator, with bounds; do not replace them with favorable guesses.

Archive the owned backend output directories and complete local traces, compute hashes, then close only the bridge/tunnel processes you created. Exclude capability files from archives. Keep all failed setup/smoke attempts and their errors as diagnostic evidence. Do not modify an already scored episode after a code fix; select a distinct diagnostic/release cohort instead.

## Separate final capability evidence

`admission-replay-evidence.json` records Main's production admission replay against a real final-program snapshot with two PNG references and zero robot tool calls. It is a capability/contract check, **not** another efficacy episode. Its positive observation candidate and rejected premature-success candidate must not be pooled into the scored admission hit rate.

The frozen TypeScript mechanism diagnostics exposed a child primitive-contract mismatch: forks saw raw Python-style signatures rather than the named-object registered-tool schemas. The maintained host corrected that contract only after the scored runs. Preserve the failed generated calls and identify the affected artifact stamp; do not credit the correction to earlier results or silently retry them.

## T3 fixed-node benchmark selection and interface ablation

T3 runs the complete harness and simulator on explicitly assigned nodes. The
controller only forwards model traffic, collects evidence and computes statistics;
`t3_prepare.py` and `t3_node_batch.py` do not invoke a scheduler, select GPUs or
reserve resources. Shared-GPU utilization is not an exclusive-capacity test.

Freeze the protocol and case manifests before execution. Preparation preserves
manifest order and scientific budgets, excludes accepted/dispatched cases, and
creates one to three distinct, explicitly authorized attempt identities per case.
Confirmation manifests additionally require a bound benchmark-selection record.
The input archive contains execution-scoped capabilities, never upstream keys or
the controller signing key. Use a new private directory outside the source tree:

```sh
python evaluation/harness2/t3_prepare.py \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA256" \
  --template "$EPISODE_TEMPLATE" --placement "$EXPLICIT_PLACEMENT" \
  --gateway-ready "$GATEWAY_READY" --accepted "$ACCEPTED_LEDGER" \
  --case-ids "$CASE_IDS" --claimed "$PREVIOUSLY_DISPATCHED_CASE_IDS" \
  --attempts 3 --out "$NEW_INPUT_DIRECTORY"
```

After transferring and validating those exact inputs, run on the selected node
with the frozen source/coordinator `PYTHONPATH`:

```sh
python -B -m evaluation.harness2.t3_node_batch \
  --plan "$NODE_PLAN" --checkpoint "$PRIVATE_CHECKPOINT" \
  --archive-workers 1 --max-unarchived 2
```

Resume only with the identical plan/checkpoint. A claimed attempt is never
launched twice. A successor attempt requires an infrastructure failure and proven
stopped ownership; a valid environment failure is not retryable. Exhausting the
listed attempts blocks the batch. Encrypted archiving is bounded and independent
of the execution slot; unaccepted evidence is never deleted.

Immediately before every episode launch, the node checks the single GPU selected
by `CUDA_VISIBLE_DEVICES`: NVML must report Default compute mode and at least
32 GiB free. Missing or ambiguous observations block without claiming the attempt.
A recorded episode-level CUDA `OutOfMemoryError` stops the batch after preserving
its archive; it does not automatically spend another authorized attempt. These
checks are observations, not exclusive leases: shared workloads can still consume
memory after admission. Any relocation needs stopped ownership and explicitly
rebound, unused attempt specifications; valid policy outcomes remain non-retryable.

`t3_prepare` passes the selected physical GPU ordinal both as
`CUDA_VISIBLE_DEVICES` and as `runtime.cell.cuda_device`; the latter is not the
masked process's logical device `0`. RPent launchers may replace the inherited
mask or pin EGL/Torch directly from that physical ordinal. Admission rejects an
explicit child selector that conflicts with the admitted mask before claiming an
attempt. Rebind unused authority through new immutable specifications only.
Preserve older specifications and scores, and record any discovered discrepancy
between their requested GPU and derived child-device configuration separately.

If a process exits while `/proc/PID/task` is being enumerated, keep descendants
already discovered and let the existing subreaper observation reconcile adoption.
Only `FileNotFoundError` and `ProcessLookupError` are handled at this boundary;
other exceptions retain their failure behavior. Publish repaired source snapshots
for future plans rather than modifying the code of running or archived attempts.

### Candidate results are not scientific acceptance

`T3_EXECUTION_TERMINAL`, `T3_ARCHIVE_READY` and `T3_BATCH_COMPLETE` are operational
events, not score receipts. `t3_postflight.py` first verifies every indexed regular
source file on the stopped node and exports original essential bytes:

```sh
python t3_postflight.py node-export --episode "$EPISODE" \
  --archive-receipt "$NODE_ARCHIVE_RECEIPT" --output "$NODE_EXPORT"
```

Transfer the export and original archive receipt unchanged, then verify on the
controller against the frozen implementation and all original gateway exchanges:

```sh
python evaluation/harness2/t3_postflight.py controller-credit \
  --spec "$ORIGINAL_SPEC" --node-export "$LOCAL_NODE_EXPORT" \
  --archive-receipt "$LOCAL_ARCHIVE_RECEIPT" --gateway-root "$GATEWAY_ROOT" \
  --source-root "$FROZEN_SOURCE" --receipt "$NEW_VERIFICATION_RECEIPT" \
  --outcome "$NEW_ACCEPTED_OUTCOME" --accepted "$ACCEPTED_LEDGER"
```

Credit is locked, immutable and idempotent for the same execution; a different
valid attempt for an already accepted case is refused. Both valid successes and
valid failures enter the ledger. Missing/ambiguous evidence stays unverified,
never silently becomes a failed task or licenses model replay. The receipt
distinguishes node-wide source verification plus controller essential-byte
verification from actual full controller archive restoration. Only supplying
`--controller-archive` together with `--keyring` performs that restoration.

Keep infrastructure attempts and raw provider errors separately. Known request
usage may be reported as an observed subtotal, but unknown requests are not free
and a partial subtotal is not a complete episode cost. Analyze the full frozen
denominator, not a favorable completed subset:

```sh
python evaluation/harness2/t3_analyze.py --manifest "$ANALYSIS_MANIFEST" \
  --results "$NORMALIZED_OUTCOME_SNAPSHOT" --protocol "$FROZEN_PROTOCOL" \
  --out "$NEW_REPORT_DIRECTORY" --seed 20261126 \
  --bootstrap-samples 20000 --permutations 20000
```

Incomplete readouts retain missing-case bounds and cannot select a default PTC
configuration. RoboDojo uses the frozen RGB adapter: depth and simulator-supplied
camera matrices remain disabled; its documented `camera_meta` derives calibration
from fixed camera parameters and robot state, not privileged depth observations.

Hosted RoboDojo clients set Kit's `/structuredLog/enable=false` in each episode's
private `scripts/eval_policy.sh`, before startup. This prevents the detached
`omni.telemetry.transmitter` from outliving the worker without weakening descendant
cleanup checks. Shared scripts and installations are never modified; unsupported
`KIT_ARGS` initializers and shared script targets fail before launch. See the
[vendor telemetry controls](https://docs.omniverse.nvidia.com/kit/docs/carbonite/latest/docs/structuredlog/OmniTelemetry.html).
Deploy this operational repair through a newly qualified immutable source snapshot
for unused attempts only. Preserve older unscored outcomes, retry limits, and the
full scientific denominator; a cleanup repair does not authorize replay or regrading.

### Autonomous, data-only collection

A collection plan pins the controller ledger, frozen source, gateway, verifier
paths and SSH argv. Each worker pins one host, node-plan SHA-256 and console log;
each execution pins its case, original local spec/hash and node output directory.
Run with a new private state directory outside evidence and source trees:

```sh
python evaluation/harness2/t3_collect.py --plan "$COLLECTION_PLAN" \
  --state "$NEW_PRIVATE_COLLECTION_STATE" --concurrency 2
```

Ordinary console JSON metadata is not a batch event. Known batch event names or
batch-schema claims still undergo strict identity, sequence and original-evidence
checks, including the original verdict and ownership hash. The collector retains
infrastructure archives without scoring them and delegates scientific credit to
the same postflight verifier; it never starts models or removes source evidence.

For a node that rejects new handshakes with `Exceeded MaxStartups`, an operator
may first authenticate a dedicated SSH master and verify its node identity.
Collection clients still require `ControlMaster=no`, strict host-key checking
and no agent forwarding. A non-`none` `ControlPath` requires one assigned host,
`ProxyUseFdpass=no`, `ProxyCommand=/bin/false` (no new-connection fallback), and
`ssh_master` containing the absolute `path` and `sha256` of a frozen binding.
The `t3-ssh-master-binding-v1` binding records `ssh_host`, `node_hostname`,
`control_path`, `host_key_checking="yes"`, `agent_forwarding=false`, and
`socket_identity` (`device`, `inode`, `uid`, `ctime_ns`). Binding bytes and host
are checked when loading the plan; before every remote command the collector also
requires an owner-private parent and the same owned socket identity. Historical
acceptance remains readable after the connection closes. A lost or replaced socket
refuses delivery; it does not reconnect or authorize a model replay.

Inotify is registered before the initial scan. If notification resources are
exhausted, the collector records and reports a one-second timed-rescan mode while
still checking parent-directory identities and waking immediately for completed
transfers. No global kernel limits are changed.

The identical plan/state resumes interrupted read-only delivery. Settled refusals
remain pending, not automatically retried. After correcting a delivery defect,
preserve the refused state and use a fresh one; the accepted ledger prevents
duplicate scientific credit. Exit 0 certifies only the explicitly listed wave;
exit 2 means blocked or pending, not a failed benchmark verdict or permission to
rerun a model. Neither worker completion nor archive count replaces ledger-based
coverage of the frozen scientific manifest.

### Preserve gateway bytes before any authorized reclamation

The node episode archive does not include controller-only raw gateway traffic.
`t3_retention.py` retains that traffic separately for an already accepted attempt,
together with the original acceptance, export, archive and journal metadata. Its
module docstring specifies the explicit controller/node configuration. Deploy
the same script beside `t3_archive.py` and `t3_postflight.py` on the assigned node:

```sh
python evaluation/harness2/t3_retention.py retain --config "$RETENTION_CONFIG"
```

Expected archive members come from the original source snapshot, not the staging
copy. Names, hashes and sizes must match before encryption; a full controller
decryption/restoration verifies that independent index. The node independently
hashes, fsyncs and publishes the transferred ciphertext. The immutable retention
receipt binds both proofs. This command does not remove original evidence, rotate
keys, change the accepted ledger or claim additional scientific credit.

Reclamation is a separate, explicitly authorized operation, never chained to
model execution or inferred merely from archive completion:

```sh
python evaluation/harness2/t3_retention.py reclaim --config "$RETENTION_CONFIG"
```

It rechecks acceptance, stopped ownership, original source snapshots and both
episode/wire ciphertexts, then publishes a durable intent before scoped removal.
Only the selected episode, its gateway raw subtree and the operation's hash-bound
plaintext staging copy are eligible. Failed, pending, running and unrelated
attempts remain untouched, as do ledgers, receipts, capabilities, checkpoints,
runtimes and keyrings. Links are never traversed. Interrupted quarantines remain
for explicit recovery; missing original-member proof refuses reclamation rather
than trusting a self-consistent but corrupted staging copy.

After `reclaim` has completed, a separately authorized final step can remove the
two large controller copies: the exact configured node export and the retained
local wire ciphertext. Both must be inside the explicit study root:

```sh
python evaluation/harness2/t3_retention.py reclaim-local \
  --config "$RETENTION_CONFIG" --study-root "$STUDY_ROOT"
```

This publishes an independent original-bound proof and durable intent before
quarantining either file. It freshly verifies the remote episode/wire archives,
preserves restore locations, indexes and small receipts, and refuses ambiguous
interruptions or replacement. Completed repeats verify preserved metadata and
remote hashes without requiring evicted large files. Source-based `retain` and
`reclaim` still require their original inputs; restore those inputs before using
them again after local finalization. Historical v1 acceptance is not upgraded or
silently accepted by the v2 custody gate.

For a finite explicitly listed set, `t3_custody_queue.py` consumes an authorization,
accepted ledger and exact manual/collector source descriptors. Its module
docstring defines `t3-custody-plan-v1`:

```sh
python evaluation/harness2/t3_custody_queue.py --plan "$CUSTODY_PLAN" \
  --state "$NEW_PRIVATE_CUSTODY_STATE" --concurrency 1
```

All listed collectors must durably settle before custody starts. Only the exact
accepted execution is eligible, including valid environment failures. The queue
runs `retain`, `reclaim`, then `reclaim-local`, with bounded staging reservations,
filesystem headroom checks, immutable source/config bindings and durable phase
diagnostics. It never schedules models, changes scientific credit or retries a
settled safety refusal. Completed local eviction is revalidated on restart.
Unaccepted entries remain ineligible. Exit 0 means only the listed eligible
custody work completed, not that the benchmark or frozen matrix is complete.

Collector checkpoints are mutable atomic publications, not immutable evidence.
Custody reads pinned safe descriptors and defers a scan only when unlink/replacement
proves a publication race; completed checkpoint bytes remain SHA-bound. In-place
mutation, unsafe paths/permissions, malformed documents and binding mismatches
still refuse. This does not relax the all-readers-settled barrier or the immutable
receipt, manifest and spec checks. Preserve old refused states when qualifying a
new reader implementation.

### RGB back-projection correction

An occluded single-view measurement can return estimated geometry without a
usable measured pixel region. RGB back-projection now consumes the region
explicitly returned by that measurement, rather than indexing the scene cache.
The existing table projection or past-table/image error remains the result when
no measured region is available; no object point is fabricated.

Scene-cache fingerprints cover each complete camera image, camera identity,
shape and dtype, rather than a sparse pixel grid. Contiguous image buffers are
hashed directly; only non-contiguous inputs require a contiguous copy. A change
outside the old sampling grid therefore cannot intentionally retain an old hit.

Qualify and publish this correction as a new runtime source snapshot. Do not
patch a running/frozen payload, suppress backend-error evidence or retrospectively
credit an older attempt whose environment succeeded but whose worker was invalid.
