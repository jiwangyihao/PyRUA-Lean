--8<-- "packages/dsh-pyrualean/README.md"

## Python host observations (System 1)

The Python implementation is versioned in `pyrualean.snapshots` and
`pyrualean.sdk_ptc_surface`; it does not depend on an experiment checkout.
An existing backend/Robot owner can create the v2 surface with
`SdkPtcSurface(robo, out_dir, primitives, episode_id, max_executions=40)`, pass it
to `ArmMcpServer`, and start
`HostControlServer(surface, episode_id, host_control_token)`. Its `start()`
returns `@pyrualean-host-control-<episode_id>`. Supply that private address and
`PYRUALEAN_HOST_CONTROL_TOKEN` to the trusted DSH host only; do not expose either
to policy subprocesses. Claim pins the token-authenticated socket to the host's
kernel-supplied peer PID. Stop the control server and drain the surface before
tearing down the backend. The coordinator's `reproduction/sdk_ptc_surface.py`
imports these versioned classes, but its worker loads the **bundled regular
`pyrualean` package ahead of installed dependencies**. A worker-side pip install
cannot supply a submodule missing from that bundled package.

For a new build, create a fresh coordinator build workspace. Stage the matching
next checkout's complete `src/pyrualean` tree at
`<fresh-workspace>/PyRUA-Lean/src/pyrualean`, with the matching license/resources
and updated coordinator source helpers. Do not overlay individual files into an
old worker, campaign, deployment, or historical frozen-source binding. Run the
coordinator build from that fresh workspace: `profiles.source_manifest(REPO)`
walks this exact source tree, not the Python environment's installed package.

The complete migration artifacts are tracked under
`integrations/dsh-sdk-coordinator/`: `sdk_ptc_surface.py` is the coordinator
adapter template, `coordinator.patch` adds the SDK-only build preflight and exact
source-pair pins and updates existing coordinator test targets, and
`test_snapshot_sources.py` covers fixture preflights plus the **real staged source
manifest** and pin checks. No robot behavior is implemented in the template; it
imports the versioned v2 classes.

To reproduce the migration, set `NEXT` to this next checkout and `FRESH` to a
new source-only coordinator workspace containing `reproduction/` and
`pyrualean_coordinator/`, but no staged `PyRUA-Lean/src/pyrualean` yet. Use the
unmigrated static coordinator sources as the patch baseline, not an old worker
bundle or deployment. These commands neither build nor launch a job:

```bash
set -eu
test -d "$NEXT/src/pyrualean"
test -d "$FRESH/reproduction" && test -d "$FRESH/pyrualean_coordinator"
test ! -e "$FRESH/PyRUA-Lean/src/pyrualean"
mkdir -p "$FRESH/PyRUA-Lean/src"
cp -R "$NEXT/src/pyrualean" "$FRESH/PyRUA-Lean/src/pyrualean"
cp "$NEXT/LICENSE" "$NEXT/NOTICE" "$FRESH/PyRUA-Lean/"
cp "$NEXT/integrations/dsh-sdk-coordinator/sdk_ptc_surface.py" \
  "$FRESH/reproduction/sdk_ptc_surface.py"
cp "$NEXT/integrations/dsh-sdk-coordinator/test_snapshot_sources.py" \
  "$FRESH/reproduction/test_sdk_snapshot_sources.py"
patch --batch --forward -d "$FRESH" -p1 \
  < "$NEXT/integrations/dsh-sdk-coordinator/coordinator.patch"
(
  cd "$FRESH"
  PYTHONPATH="$PWD/PyRUA-Lean/src:$PWD" \
    python -B -m unittest reproduction.test_sdk_snapshot_sources
)
```

Apply the patch exactly once. If preparing from already migrated static sources,
confirm that its **entire reverse dry-run** succeeds instead of applying it again;
never ignore rejected hunks. Run subsequent SDK build/prepare commands from
`FRESH`, with its staged source package and coordinator first on `PYTHONPATH`.
The original coordinator root need not be a git repository, and is not modified
by these staging instructions.

Before bundling, SDK builds (`prepare-sdk` or explicit `build --harness dsh-sdk`)
run a source-only preflight when their selected coordinator shim imports
`pyrualean.sdk_ptc_surface`. This preflight requires
`pyrualean/sdk_ptc_surface.py`, `pyrualean/snapshots.py`, and a matching
`pyrualean/robot_service.py` alongside the bundled `pyrualean/__init__.py`, in one
staged package tree, and checks their required host/cache API definitions. Missing
or mismatched sources fail before compiler probing or bundle creation. The build
receipt then hashes the exact selected sources. Non-SDK builds remain unaffected
even when the shared manifest contains the current SDK shim. Only the SDK **PTC**
treatment (`prepare-sdk --mode ptc` or `build --harness dsh-sdk --mode ptc`) calls
`profiles.source_manifest(..., provider="nv", sdk_snapshot=True)` to bind this pair:

- Next MCP: `3aca3a4e7b5a7b90354f8c38887e68c2eb0a01d78b469df139a4eecfe7fbaa7c`.
- Named owned `SdkPtcSurface`: `228e4550e13a7e0b1e0dcbc4d957a9dd52a1e9fac12823f295d18bf7dcd4ce2e`.

The non-SDK MCP pin remains
`9d324bc727aa3a3d4d685355775dd21394fa0e7793c3e20c83725693d899b6a2`.
The next MCP is **not** claimed to have identical standalone lifespan semantics:
the SDK pair relies on the named surface's serialized effects, closed-admission
rechecks, rejection of queued work after shutdown, and drain of actual workers.
Request cancellation retains worker ownership until completion and never replays
an action. Targeted cancellation/drain tests cover these invariants. A different
MCP or owned-surface source fails closed, including explicit frozen SDK builds;
review and update the pair together rather than broadening the legacy pin.

SDK `pyrua` executes `OwnedToolSurface(CancellableCells)`, not `SdkPtcSurface`,
so it retains the exact legacy MCP pin in both normal and frozen-source builds.
The next-source staging recipe above is approved for SDK PTC only: attempting
`prepare-sdk --mode pyrua` against that PTC source tree fails closed before a
compiler or bundle runs. Bundling an unused `SdkPtcSurface` file does not approve
the new MCP for cells. The staged regressions exercise both mode selections and
the real legacy-pin rejection for PyRUA.

The older native `RobotService` also supports `observe_snapshot`, on its existing
`ready.rate_limit_control_socket` with its existing token/claim authentication.
That is a separate v1 channel: it has no v2 program windows and uses `program=0`.
Do not replace its rate-limit claim/begin/end lifecycle with v2 operations.

Capture is **off by default**. The first authenticated `observe_snapshot` opts in
without reading the robot. Send it before the first action. An optional `options`
object selects `mode` (`vision`, the default, or `text`), `cameras`,
`resolution` (`low`, `medium`, `high`), `format`
(`image/jpeg`, `image/png`, `image/webp`), `jpegQuality`, `maxImages`,
`maxImageBytes`, and `captureTimeoutMs`. Defaults are the adapter's main and
wrist/hand views (up to two), 256-pixel JPEG at quality 75, 2 MiB per image and a
2000 ms timeout. Medium caps the long side at 384 pixels; high at 2048.
Hard caps are three images, 2 MiB each, 6 MiB total, and 10000 ms. Missing
recorded resolutions are read from another available resolution and resized.

For text-only ablations, `options.mode: "text"` freezes the same per-action state
and identity but performs no camera discovery, artifact reads, encoding, or image
work. Final recorded-state reads can use the bounded observation worker without
requesting camera frames. Successful replies have empty camera/image arrays and
no `note`; faults still carry a diagnostic. Camera settings are ignored in text
mode. Changing mode invalidates previous captures rather than relabeling content.

Each monitored stateful result carries private `system1_snapshot: {program,
sequence}` evidence. Pass those paired fields at the top level of
`observe_snapshot` to request that exact action; omitting them reads the latest
action or final-program capture. Replies include `ok`, `episode_id`,
`terminal`, `program`, `sequence`, `available_cameras`, `configured_cameras`,
`state`, and `images: [{name, mimeType, data}]`. Image data is base64-encoded RGB,
in configured camera order. A missing/expired/faulted/timed-out capture returns
`ok: true`, a diagnostic `note`, and no fabricated images. Terminal episodes
retain cached evidence. Invalid requests or authentication fail with `ok: false`.

When no snapshot belongs to the completed v2 window, `program_end` performs a
fresh read of the backend's actual current recorded state while holding the same
serial program barrier. This covers initial, read-only, finish-only, and mixed
windows whose action capture was not enabled yet. It publishes a new sequence
under the completed program and pins RGB reads to that real absolute observation
step; it never relabels an older program's cached state or images. Earlier action
snapshots remain available by their original identity. The state-read wait is
bounded by `captureTimeoutMs`; faults, absent observations and timeouts produce
explicit unavailable evidence, and a late read cannot publish after its barrier
has been released. This adds no policy calls, action steps, tool-ledger entries,
show consumption or execution-budget charge.

Action completion freezes the already-recorded state and absolute observation
step under the robot lock. One lazy worker reads that **exact recorded step**'s
RGB artifacts and encodes them outside the lock. Observer waits never block
robot actions or the control acceptor. At most eight action snapshots are
retained; a stuck artifact read cannot spawn unlimited replacement workers.
Backends must support immutable absolute-step artifact reads concurrent with
subsequent actions. The cache never calls a policy tool, advances simulation,
increments tool/program budgets, writes tool ledgers, or consumes pending
`show`/`display` requests. V2 `program_end` remains the serial drain barrier and
the sole place that materializes the main agent's requested images.

