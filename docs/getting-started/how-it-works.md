# How It Works

The `next` branch keeps the Python Robot library and delegates online
planning and program execution to the official DeepSeek Harness. It does
not implement another AgentLoop or a Python PTC executor.

## Ownership

The Python supervisor starts an authenticated loopback Robot service and
waits for its identity-bound readiness document. The official SDK client
starts one owned Harness lifecycle. The official AgentLoop requests model
output; the official PTC executor runs its programs in the Node runtime.

Python keeps one Robot and backend alive throughout the episode. The
configured Node runtime uses per-call async function bodies: JavaScript
variables do not persist between programs, but robot state does.

## What the model can call

Only `run_code` is directly model-callable. The official generated program
SDK exposes three MCP bindings: `robot_call`, `robot_get` and `finish`.
Their capability manifest is checked before model input is submitted.
There is no arbitrary Python-code tool or unrestricted attribute access.

For example, inside a LIBERO program, using the generated binding:

```typescript
const reply = await tools.mcp__pyrualean__robot_call({
  method: 'state',
  args: [],
  kwargs: {},
});
return reply.structuredContent.value;
```

The official MCP bridge returns a content envelope, not the bare robot
value. Its `structuredContent` holds the Robot result. Text content encodes
the same JSON value, but sorted text keys need not have the same insertion
order as the structured object. Compare values structurally, not by an
unsorted `JSON.stringify` comparison.

Robot results preserve complete arrays, dataclass fields and computed
properties. Nonfinite numbers have explicit string representations; bytes
have an explicit base64 encoding. Intermediate values remain program-local
unless the program prints or returns them.

## Observations and model context

The model receives the task card, Robot API reference and applicable
operating knowledge. Initial camera observations are registered through
the official attachment service, not embedded as base64 prompt text.
Successful explicit `show` calls project image attachments through the
official PTC path for a later model step. Ordinary arrays are not implicitly
turned into images.

`no-vla` excludes VLA capabilities and their guidance while retaining
required perception. The capability list and actual Python signatures
remain authoritative at invocation time.

## Terminal state and cleanup

An invalid `finish` is recoverable. An accepted terminal response refuses
later robot actions and model steps, including when the program subsequently
throws. The native SDK ending is retained; blocked/error is not relabelled
as completed.

The model declaration is separate from `environment_success`. Python asks
the backend for the authoritative final verdict after owned work drains.
Missing verdicts stay unknown. Control metadata must not expose hidden
benchmark success channels to the policy.

Signals and deadlines close admission and cancel/drain owned work before
snapshots and teardown. A cancelled async waiter is not proof that its
Python worker stopped. Preserve cleanup errors and uncertainty; never
automatically replay an action. Published MCP transport closure remains
unobservable even when public SDK disposal settles.

## Limits of the boundary

The selected official read-only sandbox is a write-confinement policy,
not a filesystem-read, network or process confidentiality guarantee.
Tool filtering and an empty workspace do not make hostile code safe on
a credential-rich workstation. See [Agent Configuration](../guide/agents.md)
and the [package guide](../guide/native-package.md).

[Output Files](../guide/outputs.md) describes the separate robot, Harness
and supervision records. Historical Python-cell examples and paper scores
are not measurements of this native implementation.
