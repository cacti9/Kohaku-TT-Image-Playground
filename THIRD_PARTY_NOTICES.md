# Third-party notices and candidate provenance

This Playground **v0.1.0 source-only** review candidate retains the upstream [Apache-2.0
license](LICENSE). These credits do not change license terms, grant rights to
weights, or establish contributor authorization. No weights are distributed here.
This is an inventory of the current curated delta, not a complete dependency SBOM.

## Pinned sources and verification

- **KohakuBlueleaf and Kohaku-TT contributors** —
  [KohakuBlueleaf/Kohaku-TT](https://github.com/KohakuBlueleaf/Kohaku-TT/tree/3662613aab747074292757f5f4095d7b1ad8ae09),
  baseline `3662613aab747074292757f5f4095d7b1ad8ae09`, Apache-2.0.
  [Pinned license](https://github.com/KohakuBlueleaf/Kohaku-TT/blob/3662613aab747074292757f5f4095d7b1ad8ae09/LICENSE).
  At initial review, HEAD pointed to this baseline. The candidate `LICENSE` is byte-identical to
  that baseline's Git blob. Existing author/attribution text is retained.
- **ArcAnima and SnapRef contributors** —
  [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef/tree/17f91ee098db14f203b81faa06d39c219fc8d312),
  SnapRef Moss revision `17f91ee098db14f203b81faa06d39c219fc8d312`, Apache-2.0.
  Both the [root license](https://github.com/ArcAnima/SnapRef/blob/17f91ee098db14f203b81faa06d39c219fc8d312/LICENSE)
  and [Moss package license](https://github.com/ArcAnima/SnapRef/blob/17f91ee098db14f203b81faa06d39c219fc8d312/comfyui_nodes/snapref_moss/LICENSE)
  were checked against the pinned local Git objects. Neither tree has a NOTICE
  file at the pinned revision. The Apache appendix contains a template copyright
  field, not a verified named copyright holder; no replacement holder is invented here.
- **DeepGHS/imgutils** —
  [deepghs/imgutils](https://github.com/deepghs/imgutils/tree/cc3dea76eae5c72856aa40748e705b3a531953a4),
  revision `cc3dea76eae5c72856aa40748e705b3a531953a4`, MIT.
  The complete notice below matches the [pinned LICENSE](https://raw.githubusercontent.com/deepghs/imgutils/cc3dea76eae5c72856aa40748e705b3a531953a4/LICENSE)
  byte for byte (1,064 bytes; SHA-256 `0f843dee08fa0458ea88d276dc6e455e70a3bf95a9683b71d2efc602c57e1667`).
  ArcAnima's `core/matting.py` cites `dghs-imgutils 0.19 get_isnetis_mask`.
  The [comparison implementation](https://github.com/deepghs/imgutils/blob/cc3dea76eae5c72856aa40748e705b3a531953a4/imgutils/segment/isnetis.py)
  is from version 0.19.0; the citation does not identify the exact revision used.
  This is indirect matting-reference credit, not a runtime dependency.
- **Hugging Face Diffusers** — [v0.38.0 model sources](https://github.com/huggingface/diffusers/tree/v0.38.0/src/diffusers/models),
  Apache-2.0. The three files compared below carry the notice
  “Copyright 2025 The HuggingFace Team. All rights reserved.” Their text matched
  the installed 0.38.0 sources. See the [Apache License, Version 2.0](LICENSE).
- **ComfyUI** — [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/7eab59be245c66aeed421b7999020c748e44399a),
  comparison revision `7eab59be245c66aeed421b7999020c748e44399a`.
  The [repository license](https://github.com/Comfy-Org/ComfyUI/blob/7eab59be245c66aeed421b7999020c748e44399a/LICENSE)
  contains the GNU GPL version 3. Host API use and implementation similarities
  are separate review questions.

## Differential comparison and limits

The candidate delta was compared with the Kohaku-TT baseline, and its SnapRef
surfaces were inspected alongside the pinned ArcAnima Moss sources. Paths below
are relative to `comfyui_nodes/snapref_moss/` in that reference:

| Candidate surface | Reference inspected | Observed technical relationship / difference |
|---|---|---|
| `examples/06_moss_image/dit.py` | `core/adapter.py`, `core/lora.py`, `core/attn.py`, `core/runtime.py` (`RefCache`) | Adapter read/draw branches, additive reference-only attention, split-half rotary pairs and text-length key rotation are corresponding behaviors. Candidate uses native Kohaku-TT blocks and request-scoped groups rather than ComfyUI block replacement; rotation starts from saved zero-shift pairs to avoid cumulative rounding. |
| `examples/06_moss_image/generate.py` | `core/runtime.py` | Conditional and unconditional reference-read strengths correspond to fidelity handling; candidate integrates this into its own Euler sampler and skips the negative branch for CFG one. |
| `examples/06_moss_image/vae.py` | `core/imaging.py`, `core/matting.py` (`isnetis_mask`), `nodes.py` (`_prepare`) | Matching reference pixel budget, token grid/threshold, white compositing, explicit-mask whitening and centered resize/crop conventions; candidate adds native VAE encoding. Optional matting requires a local model. Its bilinear resize corresponds to ArcAnima's torch fallback; the pinned imgutils routine uses OpenCV. |
| `comfyui/kohaku_tt/kohaku_tt_nodes.py` | `core/imaging.py`, `nodes.py` | Reference-image and mask conventions are comparison surfaces; candidate sends filename-selected images to a separate server rather than running the reference package in ComfyUI. |

**VAE encoder.** `vae.py` names Diffusers' `Downsample2D` and ComfyUI's encode
behavior. The Diffusers comparison covered `autoencoders/autoencoder_kl_flux2.py`,
`autoencoders/vae.py` and `downsampling.py`, including the encoder blocks and
bottom/right padding before stride-2 convolution. The ComfyUI comparison covered
`comfy/sd.py`, `comfy/ldm/models/autoencoder.py` and
`comfy/ldm/modules/diffusionmodules/model.py`. These are implementation
comparisons, not just calls to a host API.

The reference encoder uses the checkpoint's FLUX.2 architecture. As in Diffusers
v0.38.0 `AutoencoderKLFlux2._encode`, the encoder and quantization convolution
produce the parameters of a diagonal Gaussian. Its mode is its mean (the first
half of the channels; see `DiagonalGaussianDistribution` in `autoencoders/vae.py`).
Using the mode avoids random sampling and matches the ComfyUI behavior above.
The next two operations invert the upstream Kohaku-TT `FluxVaeDecoder` input
transform, not the whole decoder: `pixel_unshuffle` packs each 2×2 group of
32-channel latents into 128 channels, then `(packed - running_mean) /
sqrt(running_var + epsilon)` uses the checkpoint statistics in FP32. The result
has shape `[batch, 128, height/16, width/16]` and returns to the input dtype.

**Bridge.** The earlier filename picker resembled ComfyUI's `LoadImage` listing
sequence. The current picker asks `folder_paths.get_input_directory()` for the
input root, scans that directory with Python's `os.scandir`, and applies its own
extension list rather than the host's MIME filter. Selection still uses
`folder_paths.get_annotated_filepath()` to resolve a filename. The bridge checks
the image locally before sending its bytes to the worker. This change does not
establish independent authorship of earlier versions.

A limited Python comparison found only one aligned run of three or more
stripped lines containing ASCII letters: four common imports in
`comfyui/tests/test_snapref_vae.py` and ArcAnima's `tests/test_package.py`.
This screen can miss reformatted or translated code. Comparison revisions are
not known developer inputs. How contributors or coding agents used ComfyUI
remains uncertain; these observations establish neither independent authorship
nor incorporation, license clearance or numerical parity.

## Per-file delta inventory

**B** = existing Kohaku-TT baseline file, modified here; **A** = locally curated
addition absent at that baseline; **D** = baseline file deleted in this candidate.
An A designation
is not a claim of independent or exclusively local authorship. **S** marks SnapRef
comparison surfaces described above; it is not a copying determination.
The inventory covers every changed path against the baseline, including files
untracked at initial review: **12 modified, 3 deleted, 47 added** (62 delta paths); the final candidate
has **839 files**, including 780 unchanged upstream files. These counts exclude
ignored files and Git metadata. Path completeness is not hunk-level authorship or
rights confirmation; any subsequent edit requires rechecking this inventory.
No ArcAnima source package or model is bundled. Third-party test-hunk origins also
remain subject to contributor review.

| File | Provenance and candidate change |
|---|---|
| `README.md` | B: candidate scope/source-only identity, upstream/reference credits, canonical install link and short AI-assisted installation prompt. |
| `.github/workflows/ci.yml` | B: upstream CPU profile retained; Playground CPU/JS job, expanded format/lint scope, dependency profiles and full fork-test selection. Not a publishing workflow. |
| `docs/playground-install.md` | A: canonical candidate source-to-first-render guide, renamed to avoid collision with upstream `docs/install.md`; inherited commands identified and historical versus current verification distinguished. |
| `docs/install.md`, `docs/README.md` | B: fork guide links and source-build compatibility caveats. |
| `docs/concepts/performance.md`, `docs/reference/measured.md`, `docs/reference/results.md` | B: inherited measurement context distinguished from current fork configuration/results. |
| `examples/06_moss_image/README.md` | B: BF16 CLI documentation and historical upstream measurement labels. |
| `pyproject.toml` | B: optional MOSS dependencies; Apache-2.0 metadata preserved. |
| `examples/06_moss_image/dit.py` | B, S: checkpoint/LoRA loader and SnapRef attention/cache. |
| `examples/06_moss_image/generate.py` | B, S: BF16/checkpoint selection, CFG-one skip and SnapRef sampler path. |
| `examples/06_moss_image/vae.py` | B, S: encoder, image/mask preparation and explicit-path-only optional matting; indirect imgutils credit above. |
| `.github/workflows/auto-patch-release.yml` | D: inherited automatic publication workflow removed. |
| `.github/workflows/nightly.yml` | D: inherited automatic publication workflow removed. |
| `.github/workflows/release.yml` | D: inherited publication workflow removed. |
| `PUBLIC_RELEASE_REVIEW.md` | A: scope, candidate history limitations and release gates. |
| `THIRD_PARTY_NOTICES.md` | A: pinned attribution, verified MIT notice, and reconciled provenance inventory. |
| `examples/06_moss_image/serve.py` | A, S: local worker/router, bounded catalogs/discovery, checkpoint lifecycle/recovery, LoRA and SnapRef request integration. |
| `comfyui/README.md` | A: bridge configuration, security/transport/catalog boundaries, supported adapter contracts, explicit optional matting and workflow guidance. |
| `comfyui/kohaku_tt/__init__.py` | A: node registration. |
| `comfyui/kohaku_tt/kohaku_tt_client.py` | A, S: server request/response validation including SnapRef. |
| `comfyui/kohaku_tt/kohaku_tt_catalog_policy.py` | A: shared bounded catalog validation and transport policy. |
| `comfyui/kohaku_tt/kohaku_tt_url_policy.py` | A: shared loopback URL/endpoint validation policy. |
| `comfyui/kohaku_tt/kohaku_tt_nodes.py` | A, S: rendering and filename-based references. |
| `comfyui/kohaku_tt/kohaku_tt_dit_checkpoint_proxy.py` | A: checkpoint catalog bridge. |
| `comfyui/kohaku_tt/kohaku_tt_lora_proxy.py` | A: LoRA catalog bridge. |
| `comfyui/kohaku_tt/web/dit_checkpoint_picker.js` | A: checkpoint picker UI. |
| `comfyui/kohaku_tt/web/dit_checkpoint_picker_logic.js` | A: checkpoint picker contracts. |
| `comfyui/kohaku_tt/web/lora_picker.js` | A: LoRA picker UI. |
| `comfyui/kohaku_tt/web/lora_picker_logic.js` | A: LoRA picker contracts. |
| `comfyui/tests/test_async_single_render.py` | A: asynchronous rendering tests. |
| `comfyui/tests/test_device_client.py` | A: client device tests. |
| `comfyui/tests/test_catalog_transport_regressions.py` | A: synthetic catalog/transport policy regressions. |
| `comfyui/tests/test_ui_workflows.py` | A: synthetic shipped-workflow contract checks. |
| `comfyui/workflows/basic_generation.json` | A: minimal built-in/Playground node graph and generic example prompt; no image or weight embedded. |
| `comfyui/workflows/turbo_lora.json` | A: generic ordinary-adapter example graph; no weight embedded. |
| `comfyui/workflows/snapref_filenames.json` | A, S: filename reference example graph; no reference image embedded. |
| `comfyui/tests/test_device_routing.py` | A: routing tests. |
| `comfyui/tests/test_dit_checkpoint_bridge.py` | A: checkpoint bridge tests. |
| `comfyui/tests/test_dit_checkpoint_picker_js.py` | A: picker JS contract tests. |
| `comfyui/tests/test_dit_checkpoint_proxy.py` | A: checkpoint proxy tests. |
| `comfyui/tests/test_dit_checkpoint_server.py` | A: checkpoint server tests. |
| `comfyui/tests/test_dit_picker_catalog.py` | A: checkpoint catalog tests. |
| `comfyui/tests/test_lora_picker.py` | A: LoRA picker tests. |
| `comfyui/tests/test_lora_stack_bridge.py` | A: LoRA bridge tests. |
| `comfyui/tests/test_router_shared.py` | A: router tests. |
| `comfyui/tests/test_single_render_device.py` | A: render device tests. |
| `comfyui/tests/test_snapref_bridge.py` | A, S: synthetic reference bridge tests. |
| `comfyui/tests/test_snapref_server.py` | A, S: synthetic reference request tests. |
| `comfyui/tests/test_snapref_vae.py` | A, S: synthetic encoder/image/mask tests. |
| `comfyui/tests/test_two_node_scope.py` | A: node-registration scope tests. |
| `tests/core/test_moss_cfg_one_skip.py` | A: CFG-one tests. |
| `tests/core/test_moss_checkpoint_lifecycle.py` | A: synthetic checkpoint lifecycle, preflight and recovery tests. |
| `tests/core/test_moss_distill_lora_loader.py` | A: strict loader tests with synthetic tensors. |
| `tests/core/test_moss_dit_weights.py` | A: checkpoint layout tests. |
| `tests/core/test_moss_lazy_dit.py` | A: lazy-loading tests. |
| `tests/core/test_moss_lora_playground_server.py` | A: adapter/server contract tests. |
| `tests/core/test_moss_lora_preset.py` | A: preset validation tests. |
| `tests/core/test_moss_portable_discovery.py` | A: portable-root discovery tests. |
| `tests/core/test_moss_public_scope.py` | A: candidate scope tests. |
| `tests/core/test_moss_snapref_adapter.py` | A, S: synthetic adapter validation tests. |

## Outstanding release checks

- The maintainer reports being the sole human contributor to the fork-specific
  changes, with coding-agent assistance, and confirms authority to publish their
  own work under Apache-2.0. This does not establish the origin or licensing of
  third-party material in agent-written code or tests.
- Resolve SnapRef, matting, VAE and bridge provenance, including whether any
  ComfyUI implementation material was adapted and what terms would apply.
  See [open authorization questions](PUBLIC_RELEASE_REVIEW.md#open-authorization-questions).
- Audit all dependencies and distributed artifacts for licenses/notices; this
  inventory does not replace that audit. Confirm whether any substantial third-party
  portions require additional notices. Retain the full MIT notice below and Apache
  license/modified-file notices in source and applicable distributions.
- Review optional matting model rights and other externally supplied model/adapter
  terms separately. Source-code licenses do not license weights, training data,
  user reference images or generated outputs. No model license was verified here.
- Reconcile the inventory after changes and check the actual distribution for
  unintended material. [Upstream history metadata](PUBLIC_RELEASE_REVIEW.md#baseline-and-credit)
  is not a historical source audit.

## DeepGHS/imgutils — retained full MIT notice

```text
MIT License

Copyright (c) 2023 DeepGHS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
