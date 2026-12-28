# Install this candidate: source checkout to first MOSS render

**Canonical installation guide for this public review candidate.** Start here for
MOSS and the ComfyUI bridge. This is early-development software, not a published
release. Preserve the [upstream credits](../README.md#upstream-credit-and-candidate-changes),
[license](../LICENSE), [notices](../THIRD_PARTY_NOTICES.md) and
[release gates](../PUBLIC_RELEASE_REVIEW.md).

An earlier, pre-remediation public snapshot used Python 3.13, a cached upstream
backend wheel and CPU PyTorch 2.15 to pass one default MOSS 512 × 512 render on
P150. That historical smoke test does not validate this candidate. No fresh network
install, post-remediation hardware run or live ComfyUI verification has been done.
Source builds, two-card operation, recovery and numerical quality remain unchecked.

## 1. Choose a checkout and environment

You need a Linux host with a Tenstorrent Blackhole card (upstream developed on
P150A), its driver and firmware already configured, enough host memory/storage for
the model and build, and permission to use an idle card. No memory/storage minimum
is established here. If hardware or driver setup is missing, stop and consult your
administrator; this guide does not install drivers, flash firmware or reset cards.

Use an existing checkout if available. Otherwise obtain the **operator-approved
candidate repository URL and revision** before cloning; no published candidate URL
is assumed. For example, after setting `REPO_URL` and `CHECKOUT` yourself:

```sh
git clone "$REPO_URL" "$CHECKOUT"
cd "$CHECKOUT"
git status --short
git rev-parse HEAD
```

These commands require consent for network access and local writes. Verify the
requested revision/scope before continuing; do not switch branches or overwrite
local edits automatically. Run subsequent repository commands from this root.

Before changing anything, identify an existing suitable Python environment,
tt-metal build, model directory and ComfyUI checkout with the operator. Do not
replace them or recursively search home/model caches. An installed upstream wheel
alone does not establish that this candidate's Python/native code is in use.

## 2. Dependencies and native backend

Have `uv` available first (the Python environment/package manager used below).
If it is missing, obtain it through your approved system setup; this guide does not
run an installer script. Also have `fuser` on PATH, commonly supplied by the Linux
`psmisc` package: the server invokes `fuser -v /dev/tenstorrent/N` before opening or
releasing a card and fails closed when it cannot confirm the card is idle. Never
use `fuser -k` to make a card available.

Choose **one** backend installation in a fresh environment. Both paths use this
checkout's server and ComfyUI nodes. Don't install the editable project over the wheel.

### A. Prebuilt backend (try this first)

From this checkout, with permission to download packages and no existing `.venv`:

```sh
uv venv -p 3.13
. .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
uv pip install 'kohakutt==0.1.2.dev20261118110021' safetensors Pillow transformers
```

This development wheel installed from local cache and supplied the Torch 2.15
native extension for the historical smoke test above. These commands normally use
the network: fresh-index availability and reproducibility have not been verified.
For a cache-only attempt, add `--offline` to both `uv pip install` commands; stop if
anything is missing. An upstream wheel supplies the backend, not this fork's server,
bridge or modified example files, which must run from this checkout. If unavailable,
review the source path rather than silently changing versions. Skip the source
build below and continue at **Runtime checks**.

### B. Build the backend from source

The [inherited upstream install guide](install.md) documents the general wheel and
source workflows. Its source prerequisites are Python 3.13, CMake 3.24+, Ninja,
clang++-20 and PyTorch 2.11–2.15 (CPU wheel), plus a **built** tt-metal tree containing
TT-NN, TT-Metalium and `tt-train` sources. These are inherited requirements, not a
newly tested compatibility matrix. [Project metadata](../pyproject.toml) declares
Python >=3.13 and torch >=2.11; that broader metadata is not a native ABI guarantee.

Reuse an approved compatible environment/build first. If creating a new environment
is approved, the upstream recipe below creates `.venv` and installs packages from
the network. Do not run `uv venv` over an existing environment. Activate the intended
environment in each terminal (including the server terminal).

```sh
uv venv -p 3.13
. .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
uv pip install -e ".[moss]"
```

The `moss` extra adds `safetensors`, `Pillow` and `transformers`. Contributors can
optionally install test and formatting tools with `uv pip install -e ".[dev,moss]"`.
These tools aren't needed to generate images. If the upstream PyTorch
pin is unavailable or conflicts with an existing environment, stop and resolve the
supported combination rather than silently upgrading packages.

Point at your approved, already-built tt-metal tree. Set `TT_METAL_HOME` yourself;
it is not a model directory. This adapts the upstream source-build commands:

```sh
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME"
CXX=clang++-20 cmake -S src/kohakutt_native -B build/native -G Ninja \
    -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"
ninja -C build/native
```

The output is `src/kohakutt_native/_ktt_native.so`. See
[CMake entry point](../src/kohakutt_native/CMakeLists.txt) and
[tt-metal build lookup](../src/kohakutt_native/cmake/KohakuTT.cmake): the default
lookup expects libraries and Ninja build information under `TT_METAL_HOME/build`.
The helper extracts include/define flags from a `clang++` command for a TT-NN
unity source in that Ninja build. Merely setting `CXX` for Kohaku-TT does not fix a
GCC-only tt-metal tree; a preflight with such a tree could not provide the command.
Use a compatible clang-built tree and stop on a missing command, not a guessed
compiler substitution.

The inherited packaging route is also available for review:
[`packaging/build_tt_metal.sh`](../packaging/build_tt_metal.sh) clones the
[pinned tt-metal](../packaging/tt-metal.pin), applies the included patches, optionally
runs its system dependency installer with sudo, then builds `ttnncpp` and
`hw_toolchain`. [`packaging/build_wheel.py`](../packaging/build_wheel.py) bundles the
backend; [`packaging/ci/build.sh`](../packaging/ci/build.sh) orchestrates multi-torch
builds and smoke imports in the [Docker build image](../packaging/ci/Dockerfile).
These are upstream build scripts, not a tested fork installation shortcut. Review
them before use: they can download, modify trees and install dependencies. No
source/wheel build was verified here. Do not patch or rebuild a shared tt-metal tree
without an agreed plan.

### Runtime checks

Host clang builds the native extension; **SFPI** is the separate RISC-V compiler
used to compile card kernels at runtime. The wheel does not eliminate that runtime
requirement. The [upstream guide](install.md) documents `ktt sfpi`, which **downloads**
the matching compiler to `KOHAKUTT_CACHE` (default `~/.cache/kohakutt`). Reuse an
approved populated cache when offline; do not run it expecting a read-only check.
If it is missing, obtain approval before running `ktt sfpi` or first-kernel work.
With consent for host/card telemetry, `ktt doctor` reports the host/cards read-only
but does probe hardware. Review warnings before starting inference. Do not treat a
successful package install or telemetry report as proof that native kernels work.

## 3. Locate the default MOSS model (no download implied)

Use the default [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)
from the [upstream example](../examples/06_moss_image/README.md), subject to its own
model terms. No weights are bundled and no model license is verified by this guide.
Ask before any download, agree on destination/size/terms, and prefer an existing
complete local copy. No particular downloader or new model version is prescribed.

Set `MODEL_ROOT` to the operator-approved local directory. It must contain the
Hugging Face-style `tokenizer/`, `text_encoder/`, `transformer/` and `vae/` layout,
including the corresponding configs/tokenizer files and complete safetensors
weights. A lone DiT file is not a complete model. File existence alone does not
prove compatibility. Source: [server](../examples/06_moss_image/serve.py),
[DiT loader](../examples/06_moss_image/dit.py),
[text encoder](../examples/06_moss_image/text_encoder.py) and
[VAE loader](../examples/06_moss_image/vae.py).

For this candidate, start with base weights only: no alternate checkpoint, LoRA,
SnapRef adapter or extra catalog roots. The candidate's DiT path is BF16-only;
quantized checkpoints/adapters are rejected. Ordinary LoRA source matrices are
F32, merged into supported unquantized bases before BF16 inference; BF16-only does
not mean all adapter files must be BF16. See the [strict adapter format requirements](../comfyui/README.md#supported-ordinary-lora-format-and-troubleshooting).
Historical `bfp8` measurements are upstream background, not fork results.

## 4. Start one card, loopback only

Obtain explicit permission to start a process, use the selected card and write the
control-token cache file. Confirm no other workload owns it. From the repository
root, in the backend environment, with `MODEL_ROOT` set:

```sh
python examples/06_moss_image/serve.py --model "$MODEL_ROOT" \
    --devices 0 --port 8003 --no-shared-model-defaults
```

Only use index `0` after the operator confirms it is the intended idle Linux device
index. If not, choose an approved supported index (`0` or `1`) consistently in the
server and UI. The server binds `127.0.0.1`; leave it that way. Do not use a tunnel,
public binding or proxy to expose it. The control token protects pause/resume,
**not general network-facing authentication**; never paste its contents into chat.

The parent loads a shared CPU text encoder; the worker loads DiT/VAE. Wait for
`Ready at http://127.0.0.1:8003`. Loading and first-shape compilation can take time;
no startup-time guarantee is made. `--lazy-dit` is optional later: it defers DiT
loading until the first render, not VAE loading. Keep the first test simple.

## 5. Check health before opening the UI

With permission for a loopback HTTP check, run this in a second terminal (requires
an already available `curl`; do not install it automatically):

```sh
curl --fail --silent --show-error http://127.0.0.1:8003/health
```

For the command above, expect JSON equivalent to:

```json
{"status": "ok", "devices": {"0": "ready"}}
```

The [health handler/router](../examples/06_moss_image/serve.py) also reports `busy`,
`paused` and `draining`. Do not queue a first render until the chosen card is ready.
Health is process/routing readiness, **not a numerical or image-quality test**.
With lazy loading, it does not prove DiT has loaded. Stop on errors; do not pause,
resume, terminate unrelated jobs or reset devices as an automatic repair.

## 6. Install the two-node ComfyUI bridge

Use an existing, operator-approved local ComfyUI installation and its own environment.
The backend runs separately; do not install Kohaku-TT into ComfyUI merely to connect
the bridge. This repository does not pin a ComfyUI version or supply a ComfyUI core
installation recipe; core installation/launch are upstream responsibilities. If no
installation exists, agree on that separate setup before proceeding.

After consent to write under ComfyUI, copy the complete
[`comfyui/kohaku_tt/`](../comfyui/kohaku_tt/) directory to
`custom_nodes/kohaku_tt/` in that installation, using your normal file-copy workflow.
Do not overwrite an existing node folder without reviewing it and agreeing on a
backup/update plan. Restart ComfyUI only with permission, using its existing launch
procedure. Keep both processes on the same host/loopback. Check its startup logs for
import errors before changing dependencies.

Exactly two **custom node types** should register (not two servers or machines):

- `KohakuTTGenerate`: **Kohaku-TT MOSS Render (p150)**.
- `KohakuTTSnapRef`: **Kohaku-TT SnapRef (filenames)**, optional for references later.

See [bridge configuration](../comfyui/README.md),
[registration](../comfyui/kohaku_tt/__init__.py) and
[node definitions](../comfyui/kohaku_tt/kohaku_tt_nodes.py). Browser refresh may be
needed after restart; actual UI/version compatibility has not been tested here.

## 7. First render

1. Add one **Kohaku-TT MOSS Render (p150)** node. Set server to
   `http://127.0.0.1:8003` and device to the approved `0` (or matching server index).
2. Type a simple prompt, such as “a lighthouse on a rocky coast at sunset”. Keep
   512 × 512, 28 steps, guidance 3, seed 0, batch 1 and empty negative prompt
   (the node defaults to 1024 × 1024; change both dimensions for this smoke test).
   Leave checkpoint blank (startup default), LoRA stack empty and SnapRef unconnected.
3. Connect its `IMAGE` output to built-in **Preview Image** (or **Save Image** if
   writing output files is approved). No text-encoder, VAE Decode or additional
   custom node is needed. Queue one render only after permission for device work.
4. Verify one decoded image appears, the selected device is echoed without a routing
   error, server logs show no traceback, and health returns to `ready` afterward.
   A successful image is a smoke test, not a quality/numerics benchmark.

Only after that passes, consult the [bridge guide](../comfyui/README.md) for optional
SnapRef/LoRA/catalog configuration or independent two-card Render instances. Two
cards mean independent local inference, not distributed or sharded inference.

## Pause/resume and a second card

With approval to change device ownership, use the server CLI in the backend
environment, matching the running server's port and any custom `--control-file`:

```sh
python examples/06_moss_image/serve.py --port 8003 --pause-card 0
python examples/06_moss_image/serve.py --port 8003 --resume-card 0
```

These commands contact the existing server; they do not start another model server.
The token defaults to `~/.cache/kohaku-moss-8003.token`; keep it private. Pause marks
the card unavailable, waits for an active request to drain, closes the worker and
checks for device holders. It is not an immediate cancellation or a hardware reset.
Resume checks idleness and reloads the worker (DiT remains deferred with
`--lazy-dit`). Do not resume a card owned by another workload. On failure, inspect
the error and health; do not assume memory was released or automatically retry.

For two approved idle cards, restart using your controlled shutdown procedure with
`--devices 0,1` instead of `--devices 0`. Optionally add `--start-paused 1` to leave
card 1 unopened until explicitly resumed. Both share one parent CPU text encoder.
In ComfyUI, create **two independent Render → Preview Image branches**, set device
`0` on one Render and `1` on the other, and use the same server URL. Queue a graph
that reaches both outputs; do not connect one Render's output as a dependency of
the other. Render's asynchronous entry point allows requests to overlap when
ComfyUI schedules both branches. `auto` routes to an available configured card;
it does not split a render. Actual frontend scheduling and two-card hardware
operation remain unverified; this wiring is not a throughput guarantee.

## Troubleshooting and stop conditions

| Symptom | Safe next step |
| --- | --- |
| Missing module or wrong interpreter | Check the selected environment and `pyproject.toml` extras; do not install globally or replace a working environment. |
| Native library/import/link error | Compare torch/environment and tt-metal build paths with CMake requirements above. Do not substitute a random wheel, upgrade torch or delete build/cache directories without agreement. |
| Missing model/config/shards or incompatible dtype | Confirm the approved model root/layout and BF16 path. Stop rather than auto-downloading replacements or reconstructing missing files. |
| Card busy, driver/firmware warning or permission error | Stop and ask the operator/administrator. Never kill another workload, change device permissions, flash firmware or reset the card. |
| Port in use or connection refused | Confirm the intended process, port, terminal and readiness log. Do not kill the port owner; agree on another port and update the UI URL together. |
| Health ready but first request slow/fails | First kernels/shapes can compile slowly. Inspect redacted logs; health does not validate generation. Do not retry indefinitely or reset hardware. |
| Nodes missing or picker assets stale | Verify complete folder placement, ComfyUI import logs, approved restart and browser refresh; no extra custom node pack is required. |
| Render fails/out of memory/timeout | Capture the redacted error and settings, stop queuing work and ask before changing canvas/batch/timeout or restarting. Do not promise recovery or clear caches automatically. |

Stop if prerequisites, consent, model terms or compatibility cannot be established.
Report the last verified step, exact redacted error, environment/revision and the next
approval needed. After a successful smoke test, stop; ask whether the operator wants
the services left running or a controlled shutdown. Never publish or commit as part
of installation. For AI-assisted setup, use the short prompt in the
[README](../README.md#ai-assisted-installation).
