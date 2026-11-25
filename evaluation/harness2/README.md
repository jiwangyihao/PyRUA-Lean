# Harness 2 real-simulator evaluation

This directory drives the **official DSH host** against a newly launched remote RoboCasa365 simulator. OMP supplies the local model transport only. Neither a learned VLA nor a substitute agent/tool loop is used.

## Safety and evidence boundaries

- Start only newly authorized experiments. Do not discover, attach to, stop, or modify other jobs, mounts, or run directories.
- Keep the coordinator, DSH, OMP credential store/refresh, and provider gateway local. Never copy an OMP/provider token, account database, or credential directory to the simulator.
- `remote_bridge.py` binds literal `127.0.0.1` and requires a distinct owner-private bridge bearer before **every** RPC. It refuses VLA primitives.
- `episode.py` creates separate local MCP, host-control, and policy-clock capabilities. The host-control socket remains PID-bound. Tokens are passed in process environments or private files, not prompts, argv values, reports, or git artifacts.
- Test missing/wrong bridge bearer rejection on the remote host **before** opening the SSH forward. A rejected request must not create a simulator episode.
- Use `/var/tmp` for local executable/runtime/control roots. The official bubblewrap workspace-write profile masks `/tmp`; an executable there is not sandbox-visible. The remote simulator can use a private node-local `/tmp` root.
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

Run `reg-py-json` on a separately owned simulator or after the first matrix, never concurrently through the same bridge. Each episode has exactly 40 program/turn slots and the same policy wall deadline. RoboCasa's simulator-frame limit is nominal in this backend; report actual frames rather than claiming it enforced a frame cap. Arm order reverses on alternate seeds. No automatic retries occur. The source task, seed, initial proprioception and RGB hashes are recorded for pairing.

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

`mechanism.py` separately preregisters a Python seed/function-demand cold/warm comparison, canonically publishes identical pure seed bytes, and preserves all four attempts unconditionally. Its safe real robot effects and cache/fork metrics are **diagnostic**, not task-efficacy evidence. Keep analogous TypeScript diagnostics in a separate root.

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
