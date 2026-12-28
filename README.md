# Kohaku-TT Image Playground

A **MOSS image-generation playground fork of Kohaku-TT**, with a local inference
server and a two-node ComfyUI bridge. Type a prompt, optionally add reference images,
and receive a decoded image in ComfyUI. Kohaku-TT supplies the native PyTorch backend
for Tenstorrent hardware; this fork adds the playground workflow, not a new backend.

**Playground v0.1.0 source-only candidate — not a published release.**
This identifies the Playground source snapshot, not the inherited `kohakutt` runtime
package, whose upstream version remains `0.1.1` in `pyproject.toml`. No Playground
PyPI release, runtime package rename, release tag or published artifact is implied.
Start with [installation → first default MOSS render](docs/playground-install.md), then use the
[ComfyUI bridge guide](comfyui/README.md) for optional features.

## Upstream credit and candidate changes

**Built on [KohakuBlueleaf/Kohaku-TT](https://github.com/KohakuBlueleaf/Kohaku-TT/tree/3662613aab747074292757f5f4095d7b1ad8ae09),
baseline `3662613aab747074292757f5f4095d7b1ad8ae09` (Apache-2.0).**
Credit to KohakuBlueleaf and upstream contributors for the device backend and MOSS example.
**SnapRef Moss technical reference: [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef/tree/17f91ee098db14f203b81faa06d39c219fc8d312),
revision `17f91ee098db14f203b81faa06d39c219fc8d312` (Apache-2.0).**
The Playground implementation uses ArcAnima's attention, rotary encoding and
reference-image behavior as technical references. The [third-party notices](THIRD_PARTY_NOTICES.md)
cover those comparisons, the VAE encoder and indirect credit to DeepGHS/imgutils
via ArcAnima's `comfyui_nodes/snapref_moss/core/matting.py`. The Playground does
not require imgutils.

**Modified fork:** BF16 checkpoint/LoRA selection, SnapRef integration, local card
routing and a ComfyUI bridge are added; inherited publication workflows are removed.
This README replaces the upstream landing page with fork-specific guidance. The
[Apache-2.0 license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) remain
applicable. The maintainer developed these changes with coding agents. See the
[release review](PUBLIC_RELEASE_REVIEW.md) for unresolved third-party provenance
questions, local test results and hardware limitations. Source licenses do not
grant rights to separately supplied models, adapters or images.

## What you can do

- Generate images from prompts with the default **MOSS-Image-Base** model; no weights
  are bundled. The [install guide](docs/playground-install.md#3-locate-the-default-moss-model-no-download-implied)
  explains the complete model layout and separate model terms.
- Select compatible DiT checkpoints from administrator-configured catalogs, with
  checkpoint and LoRA pickers in ComfyUI. Catalog presence is not compatibility proof.
- Stack up to four ordinary LoRAs on eligible bases, adjust strengths and clear the
  stack to restore the base. Optional acceleration hints are advice, not speed promises.
- Use SnapRef with one to four local ComfyUI input filenames, preserving PNG alpha.
  A separately supplied compatible adapter must be configured; none is preselected.
- Skip negative DiT work at CFG 1, or defer each worker's DiT loading with `--lazy-dit`
  (VAE loading is not deferred).
- Route independent requests to configured local card indexes `0` and/or `1`.
  Two asynchronous Render instances can target different cards; this is **independent
  inference, not model sharding or distributed multi-host inference**.

These are source-level features, not claims of validated image quality, performance
or real ComfyUI compatibility. Configuration and constraints: [bridge guide](comfyui/README.md).

## The two custom nodes

| Node shown in ComfyUI | Registered type | Purpose |
| --- | --- | --- |
| **Kohaku-TT MOSS Render (p150)** | `KohakuTTGenerate` | Prompt, sampling settings, checkpoint/LoRA selection and device selection; returns a decoded `IMAGE`. |
| **Kohaku-TT SnapRef (filenames)** | `KohakuTTSnapRef` | Packages one to four local input filenames; connect its `snapref` output to Render. |

These are the only registered custom node types. For a first render, add **Render**,
type a prompt and connect its `IMAGE` output to ComfyUI's built-in **Preview Image**
or **Save Image**. Leave checkpoint blank, LoRA empty and SnapRef unconnected to use
the startup base. No separate text-encoder or VAE Decode node is needed. For
references later, add **SnapRef**; no image, mask or bounding-box node is required.
Old workflows using removed custom node types must be rebuilt.

Original UI-format examples: [basic generation](comfyui/workflows/basic_generation.json),
[turbo LoRA](comfyui/workflows/turbo_lora.json), and
[SnapRef (filenames)](comfyui/workflows/snapref_filenames.json).
Adapter examples are intentionally muted until you select your eligible base/adapter
or reference image; follow the [selection and validation notes](comfyui/README.md#original-portable-ui-workflows).

Follow the [first-render steps](docs/playground-install.md#7-first-render) only after installing
the backend, starting the loopback server and checking readiness. The bridge is a
client of that separate process, not a standalone model loader inside ComfyUI.

## Hardware target, validation and limits

- **Target:** Linux with Tenstorrent Blackhole hardware (upstream developed on P150A),
  configured driver/firmware, a compatible native Kohaku-TT/tt-metal build and a
  complete local model. No CPU/CUDA inference fallback is offered by this workflow.
  See [prerequisites and native build](docs/playground-install.md#2-dependencies-and-native-backend).
- **Validation status:** an earlier, pre-remediation public snapshot used Python
  3.13, a cached upstream backend wheel and CPU torch 2.15 to complete one default
  MOSS 512 × 512 render on P150. This is a historical smoke test, not validation of
  the current candidate. No fresh network install, post-remediation hardware run or
  live ComfyUI verification has been performed. Native source builds, numerics,
  memory recovery and two-card behavior remain unverified.
- **Precision:** the fork's DiT path uses BF16; quantized base checkpoints and
  adapters are rejected. This does not remove unrelated upstream backend capabilities.
- **Adapters:** SnapRef and ordinary LoRA stacks are mutually exclusive. Checkpoints
  and adapters must match the supported architecture; arbitrary catalog entries are
  not guaranteed to load. No model, adapter or matting weights are shipped.
- **Local service only:** the server binds `127.0.0.1`. Keep it private. Its control
  token protects pause/resume, not general network-facing authentication; do not
  expose it through a public binding, tunnel or proxy.
- **Resource limits:** first-shape compilation can be slow; no minimum memory,
  startup time, throughput or image-quality guarantee is established here.
  See [troubleshooting and stop conditions](docs/playground-install.md#troubleshooting-and-stop-conditions).

### INT8 research note (not shipped)

Development research explored INT8 QKV weights for lower QKV weight storage, but
observed no HiFi2 latency gain. That is a development observation, not a validated
benchmark. INT8 is not shipped in this playground; no benchmarks or speedup are
promised.

## Install and use

1. Read [docs/playground-install.md](docs/playground-install.md), the canonical **fork** source-to-first-render
   guide. Reuse approved environments, native builds, models and ComfyUI when possible.
2. Follow its single-card, default-model path before adding adapters or another card.
3. Use [comfyui/README.md](comfyui/README.md) for catalogs, LoRA stacks, SnapRef,
   portable discovery roots and independent two-card configuration.

An upstream package wheel alone does not supply this unpublished fork's bridge and
features. Inherited install commands and example measurements are not a newly tested
version matrix or fork performance results.

### AI-assisted installation

Copy this prompt into your coding assistant:

```text
Help me install this candidate using docs/playground-install.md, from source checkout through
one default MOSS render in ComfyUI. Read it first; inspect source/files read-only
before proposing commands. Reuse my approved environments, tt-metal build, models
and ComfyUI. Ask before downloads, writes, system changes, starting/stopping services
or device access (even telemetry). Never request secrets, reset cards, overwrite
local work, commit or publish. Verify each stage; stop on missing prerequisites,
compatibility/permission errors or failed health/render checks and report the last
verified step and next approval needed. Do not claim unrun checks passed.
```

Source-reading map: [project metadata](pyproject.toml),
[native CMake](src/kohakutt_native/CMakeLists.txt),
[server CLI and health](examples/06_moss_image/serve.py),
[node definitions](comfyui/kohaku_tt/kohaku_tt_nodes.py).
Hardware telemetry, HTTP checks and renders require separate consent.

## Inherited upstream documentation

The following pages describe the broader **upstream Kohaku-TT backend**, not the
validated scope of this fork. Their measurements, package instructions and examples
are upstream background, not fork benchmarks or promises. In particular, the
historical `bfp8` measurements do not describe this fork's BF16 path;
use [docs/playground-install.md](docs/playground-install.md) and current CLI source for fork instructions.

| Upstream material | Topic |
| --- | --- |
| [Documentation index](docs/README.md) | Backend concepts and references |
| [Inherited installation](docs/install.md) | General wheel/source build background |
| [Quick start](docs/quick-start.md) | PyTorch device, capture and compile |
| [Examples](examples/README.md) / [MOSS example](examples/06_moss_image/README.md) | Broader backend examples and inherited MOSS background |
| [Architecture](docs/concepts/architecture.md) | Backend layers and routing |
| [Limitations](docs/reference/limitations.md) | Backend constraints |
| [Development](docs/development.md) | Code conventions and checks |

For fork scope, unresolved provenance and release checks, read
[PUBLIC_RELEASE_REVIEW.md](PUBLIC_RELEASE_REVIEW.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) instead.
