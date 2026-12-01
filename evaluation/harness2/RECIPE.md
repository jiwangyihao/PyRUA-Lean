# PyRUA Harness 2.0 — Production Recipe (`next` / `6b83b94+`)

This is the concise end-to-end operator recipe for building, verifying, and running **PyRUA Harness 2.0** (Official DSH `0.2.2-rc.1` + `dsh-pyrualean` + `dsh-ptc-system1` + `dsh-code-evolution` + non-SG OMP/OpenAI Responses gateway) on RoboCasa365 / LIBERO simulators.

For deep protocol boundaries, audit ledgers, and security invariants, see [README.md](README.md) and [model/README.md](model/README.md).

---

## 1. Architecture Summary (Current `next` Stack)

- **Static System Prompt + Tail `developer` Catalog Deltas**: The base system prompt never mutates mid-episode. Skill catalog updates from `dsh-code-evolution` are appended as tail `developer` messages (`source.kind = 'code-evolution'`), preserving **85%–99% prefix KV-cache hit rates** across Main Agent, Compiler Forks, and System 1 Prewriter.
- **Full `high`-Effort KV-Cache-Isomorphic Forks**: Main Agent, Streaming Code Evolution Implementer/Improver subagents (sharing the CFG Lark `submit_module_code` tool schema), and System 1 Async Prewriter all inherit **`high` reasoning effort** by default and share the episode's hashed `prompt_cache_key` with stateless Responses (`PI_OPENAI_STATEFUL=0`).
- **Streaming Code Evolution (`dsh-code-evolution`)**: Inline TypeScript `declare async function` (`// @module skills/...`) declarations dispatch background Implementer forks during assistant streaming while the main agent writes composition code. Mid-episode `@improve` is reserved for real structural/API defects—not physical slips, missed grasps, or parameter retries.
- **System 1 Visual Monitor & Async Prewriter (`dsh-ptc-system1`)**:
  - **Visual Early Stop**: `gpt-6-luna` Decisions API (`stopThreshold = 0.70`) monitors live stereo snapshots (`agentview`, `wrist`, `agentview_right`) and aborts unsafe/broken physical motion immediately (`System1StopError`).
  - **Async Speculative Prewrite**: Starts immediately when a long physical motion begins, prepares the next guarded continuation in parallel, and hands off seamlessly upon passing the Decisions admission gate (`admitThreshold = 0.65`).

---

## 2. Build & Unit Test Verification

Run from the repository root (requires **Node >= 24.9** and **Bun >= 1.3**):

```bash
# 1. Build and test the 3 Harness 2.0 DSH packages
for pkg in packages/dsh-ptc-system1 packages/dsh-code-evolution packages/dsh-pyrualean; do
  (cd "$pkg" && npm run build && node --test tests/*.test.mjs)
done

# 2. Install locked gateway dependencies and run gateway policy tests
(cd evaluation/harness2/model && bun install --frozen-lockfile --ignore-scripts && bun test gateway-policy.test.ts)
```

All package tests (`dsh-ptc-system1`, `dsh-code-evolution`, `dsh-pyrualean`) and `gateway-policy.test.ts` must pass before staging a new GPU release.

---

## 3. Start the Host Model Gateway (Controller Side Only)

Keep OMP credentials and `gateway.ts` strictly on the **controller host**; bind to `127.0.0.1` and forward only the gateway port to the GPU node over SSH. **Never use SG protocol routes.**

### Option A — Recommended Split (Non-SG `openai-codex` Main + Paid `openai` System 1 Decisions)

Keeps high-volume Main / Subagent / Prewriter inference on your non-SG `openai-codex` OAuth subscription while using an official `openai` Platform API key **exclusively for lightweight System 1 Decisions (`gpt-6-luna`)**:

```bash
cd evaluation/harness2/model
RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pyrualean-gw.XXXXXXXX")"
chmod 700 "$RUN_DIR"

bun gateway.ts "$RUN_DIR" \
  --main-model openai-codex/gpt-6-astra \
  --decisions-auth-provider openai \
  --probe-decisions
```

> **Concurrency note**: Consumer `openai-codex` OAuth accounts enforce per-account burst limits. Run 1–2 concurrent lanes per OAuth account rather than hammering 3+ parallel episodes simultaneously on one account.

### Option B — Official OpenAI Platform API Route (High Concurrency, Pay-Per-Token)

Uses official `POST https://api.openai.com/v1/responses` (`api: openai-responses`, `billing_mode: openai-api-key`) for both Main/Prewriter/Subagents and Decisions—zero consumer OAuth burst 429s, billed directly to your OpenAI API balance:

```bash
cd evaluation/harness2/model
RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pyrualean-gw.XXXXXXXX")"
chmod 700 "$RUN_DIR"

bun gateway.ts "$RUN_DIR" \
  --main-model openai/gpt-6-astra \
  --decisions-auth-provider openai \
  --probe-decisions
```

Verify `$RUN_DIR/ready.json`:
- `main_api`: `"openai-responses"` (or native Codex non-SG route)
- `main_reasoning_effort`: `"high"`
- `code_evolution_low`: `false` (do **not** pass `--code-evolution-low` in standard runs)
- `decisions_status`: `"available"` (after `--probe-decisions`)

---

## 4. Run a Real-Simulator Episode (Direct GPU-Node Mode)

On the GPU node (`dag-gpu-*`), ensure the target GPU has sufficient free VRAM (`nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv`, recommended `>= 20 GiB` free), forward the controller gateway port via SSH `-R`, and launch the remote supervisor **detached** (`setsid`/`nohup`) so transient SSH disconnects never trigger `host_control_failed`.

### Step 4.1 — Start Simulator Bridge (Optional Camera & Physical Slip Wrapper)

Standard recording (with synchronized main + wrist camera frames):

```bash
"$SIM_PY" -u -B evaluation/harness2/demo_camera.py wrap \
  --rpent "$RPENT" \
  --out "$EP_DIR/frames" \
  --episode "$EP_ID" \
  --main-size 768 --wrist-size 320 -- \
  evaluation/harness2/remote_bridge.py \
    --root "$EP_DIR/sim" \
    --rpent "$RPENT" \
    --assets "$ASSETS" \
    --gpu "$GPU_ID" \
    --token-file "$EP_DIR/bridge.key" \
    --ready-file "$EP_DIR/bridge-ready.json" \
    --robot robocasa \
    --primitives no-vla
```

For **System 1 Visual Early-Stop demos** (`PickPlaceCounterToStove` with real 25 mm lift detachment via `_SlipAfterLift`), add `--slip-target obj` before `--` on `demo_camera.py wrap`.

### Step 4.2 — Launch Harness 2.0 Episode Coordinator

Use matched long-horizon limits (`--max-turns 70 --max-executions 70 --budget-s 1800 --max-env-steps 10000`) for RoboCasa Composite tasks (e.g., `PanTransfer`, `RecycleBottlesByType`, `ScrubCuttingBoard`, `PickPlaceCounterToStove`):

```bash
"$SIM_PY" -u -B evaluation/harness2/episode.py \
  --gateway-ready "$NODE_GATEWAY_READY_JSON" \
  --simulator-url "http://127.0.0.1:${BRIDGE_PORT}" \
  --bridge-token-file "$EP_DIR/bridge.key" \
  --node "$(command -v node)" \
  --launch packages/dsh-pyrualean/lib/launch.js \
  --out "$EP_DIR/host" \
  --episode "$EP_ID" \
  --arm harness \
  --variant reg-ts \
  --robot robocasa \
  --suite target \
  --task PanTransfer \
  --seed 60 \
  --budget-s 1800 \
  --max-env-steps 10000 \
  --max-turns 70 \
  --max-executions 70 \
  --primitives no-vla \
  --monitor admission \
  --system1-backend openai-decisions \
  --candidate-wait-ms 2000 \
  --prewrite-timeout-ms 45000 \
  --admission-evaluate-timeout-ms 12000 \
  --stereo-observation \
  --evolution streaming \
  --code-repo "$SKILLS_DIR" \
  --patch evaluation/harness2/model/cordis.patch.yml \
  --patch packages/dsh-ptc-system1/cordis.patch.yml \
  --patch packages/dsh-code-evolution/cordis.patch.yml \
  --patch evaluation/harness2/round2_context.patch.yml
```

### Step 4.3 — Cold vs. Warm Skill Transfer

- **Cold run**: Pass a fresh empty directory as `--code-repo "$SKILLS_DIR"`. On completion, persisted modules are archived at `$EP_DIR/host/repository-after`.
- **Warm run**: Create a new `$WARM_SKILLS_DIR/skills` directory and copy **only** the verified `skills/*.ts` files from the Cold donor's `repository-after` (never import prior `.evolution-audit/` runtime-usage rows or session logs). Pass `--code-repo "$WARM_SKILLS_DIR"` on a fresh unseen seed.

---

## 5. Post-Run Verification Checklist

Inspect these four original artifacts after every episode:

1. **`$EP_DIR/host/episode.json`**
   - `success` (`simulator_predicate`), `status` (`completed`), `executions_used`, `env_steps`, `policy_wall_s`.
   - `repository_before` / `repository_after` SHA-256 digests and `runtime_usage_new` (confirms real `completedCounts` on reused skills).
2. **`$EP_DIR/host/control/policy-state.json`**
   - `counts.admitted_speculative_executions`: count of System 1 prewrites that passed the `0.65` Decisions gate and actually executed.
   - `sandbox.enforcement`: verifies isolated `bwrap` / `landlock-run` workspace-write enforcement.
3. **`$EP_DIR/host/trace.jsonl`**
   - `plugin:dsh-ptc-system1/prewrite-start`, `plugin:dsh-ptc-system1/execution-start`, `subagent/start` counts and timestamps.
   - For early-stop episodes, verify `System1StopError` / `stopped_early (actual_judgment=true)` with `must_stop >= 0.70` in the session log.
4. **Controller `$RUN_DIR/requests.jsonl`**
   - Confirm `http_status: 200`, `transport.blocked_retries: 0`, and high prefix cache efficiency (`cached_tokens / input_tokens`, typically `85%–99%`).
   - Inspect `rate_limit_backoff_ms` and `transport.backoff_events` if any pre-response `429`/`5xx` retries occurred; when editing demo videos, exclude pure `429` backoff waits from displayed elapsed timing.

---

## 6. Common Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `host_status: planner_error` + `stop_reason: host_control_failed` | Control-plane SSH session dropped mid-episode | Launch the remote episode supervisor detached (`setsid`/`nohup`) on the GPU node and poll independently. |
| `HTTP 429` (`credit_balance_exhausted`) on `openai` | OpenAI Platform API credits exhausted | Add credits to the `openai` key (or keep Main on Option A `openai-codex` and reserve the paid `openai` key strictly for System 1 Decisions). |
| `HTTP 429` (`turn_rate_limit_exceeded`) on `openai-codex` | Transient upstream capacity / per-window turn limit on shared OAuth account | Handled automatically by gateway pre-response backoff (up to `6` retries / `360s` single wait honoring `Retry-After`, with SSE `: keepalive` comments; `system1-prewrite` capped at `30s` single wait and abortable immediately). Pass `--request-timeout-s 900` to `demo_baseline.py` and limit concurrent lanes per OAuth account. |
| `chat_retry_blocked` (`Upstream replay blocked`) | Post-2xx upstream SSE stream drop triggered an SDK replay blocked by the anti-replay guard | Re-run a fresh seed; never disable post-2xx anti-replay protection on scored runs. |
| Low GPU free VRAM on shared node | Other cluster workloads occupying GPU memory | Re-check `nvidia-smi` free VRAM before launch and place only on GPUs with `>= 20 GiB` free. |
