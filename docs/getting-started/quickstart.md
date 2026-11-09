# Quick Start

This fork's `next` branch runs one online path: the official DeepSeek Harness
AgentLoop and native PTC executor connected to the persistent Python Robot Runtime.
The example below selects full LIBERO capabilities, including Pi0.5 and SAM3.
It is a setup example, not a reproduced benchmark result.

For RoboDojo, follow [RoboDojo](../robots/robodojo.md) instead: it runs through XPolicyLab and needs none of the
RPent steps below.

## Requirements

- Linux, an NVIDIA GPU and a CUDA 12 driver; EGL for headless rendering.
- `uv`, `git`, Node >=24.9 and `pnpm` on `PATH`.
- Access to an image-capable model through an official Harness provider route.
  Configure its credentials separately; real model calls are billed by that provider.

Each RPent robot runs in its own RPent checkout and environment: their extras conflict, and RoboCasa365 needs
Python 3.10.

## 1. Install RPent's LIBERO-PRO stack

LIBERO-PRO runs on [RPent](https://github.com/RLinf/RPent)'s stack, at the commit the paper used:

```bash
git clone https://github.com/RLinf/RPent.git && cd RPent && git checkout 886b3b2
uv venv --python 3.11 && source .venv/bin/activate
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[libero-pro]"
export RPENT_ROOT=$PWD
cd ..
```

## 2. Install PyRUA-Lean

Into the same environment:

```bash
git clone --branch next https://github.com/jiwangyihao/PyRUA-Lean.git
uv pip install -e './PyRUA-Lean[runtime]'
pyrualean api             # Python Robot library reference; no simulator needed
```

The `runtime` extra declares the authenticated MCP service dependencies.
It does not install the simulator, robot assets or model weights. Keep the
robot-specific RPent environment and its dependencies.

## 3. Download Assets and Models

```bash
liberopro-download-assets --assets-dir /path/to/liberopro-assets
hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT --exclude optimizer.pt --local-dir /path/to/pi05
hf auth login                                                     # facebook/sam3 is gated: accept its licence first
hf download facebook/sam3 sam3.pt --local-dir /path/to/sam3

export LIBERO_PRO_ASSET_PATH=/path/to/liberopro-assets
export PI05_CHECKPOINT_PATH=/path/to/pi05
export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt
export LIBERO_TYPE=pro ROBOT_PLATFORM=LIBERO MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export LIBERO_CONFIG_PATH=/path/to/a/writable/dir
```

liberopro looks for its assets inside its own package: replace `site-packages/liberopro/liberopro/assets` by a
symlink to the assets directory. [LIBERO-PRO](../robots/libero.md) has the details.

## 4. Build and Configure the Native Harness Client

```bash
cd PyRUA-Lean/packages/dsh-pyrualean
pnpm install
pnpm run build
cd ../../..
```

Follow the [package guide](../guide/native-package.md) for native
dependency approvals, host peer provisioning, installed-bundle loading and
security limitations. The client uses published DSH `0.2.2-rc.1` packages,
not an official source checkout or a copied model loop.

Configure an available provider/model route through the official Harness
interface. The stock DeepSeek provider uses `DEEPSEEK_API_KEY`; do not place
that credential in a task prompt or checked-in configuration. See
[Agent Configuration](../guide/agents.md). There is no `--runtime` selector.

## 5. Run Your First Episode

Task 7 of `libero_spatial_swap`, seed 2, with at most 40 model generations
and a two-hour policy budget:

```bash
pyrualean play --robot libero --suite libero_spatial_swap --task 7 --seed 2 --provider deepseek-official --model deepseek-flash --primitives full --max-turns 40 --budget-s 7200 --out runs/demo --launcher node --launcher-arg "$PWD/PyRUA-Lean/packages/dsh-pyrualean/lib/launch.js" -- --cuda-device 0
```

The named provider/model is an example route; verify availability for your
account. `--out` must be fresh. Backend-specific arguments follow `--`.
Without `--primitives full`, the native CLI defaults to `no-vla`, which
retains required perception but omits VLA capabilities and their startup.

Robot startup, model policy time and cleanup grace have separate limits.
Do not reuse historical Python-cell memory or timing figures as measured
requirements of this native PTC integration. See [Running Episodes](../guide/running.md).

## 6. Look at the Result

```bash
pyrualean summarize runs/demo
```

Inspect `robot/result.json`, `harness/harness-result.json` and
`supervision.json` separately. The aggregate `result.json` is published only
after component identity validation. A declared successful `finish` is not
the benchmark verdict, and missing verdicts remain unknown.
See [Output Files](../guide/outputs.md).
