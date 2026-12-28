# MOSS playground ComfyUI bridge

Start with the [installation and first render guide](../docs/playground-install.md).
The custom nodes live in `kohaku_tt/`. Place that directory in ComfyUI's
`custom_nodes/` using your normal local workflow; no installation is performed here.
The server runs separately with an already installed Kohaku-TT environment.

```sh
python examples/06_moss_image/serve.py --model /path/to/model --devices 0,1 \
  --dit-checkpoint alternate=/path/to/alternate.safetensors \
  --dit-checkpoint-dir /path/to/checkpoints \
  --lora-base base --lora adapter=/path/to/adapter.safetensors --lazy-dit
```

Only administrator-configured roots are scanned. File symlinks in those roots are
trusted by default, including external cache targets; use
`--no-trust-dit-checkpoint-symlinks` and `--no-trust-lora-symlinks` for stricter
containment in their respective catalogs. Symlinked directories are never traversed.
Checkpoint IDs and adapter IDs, not client paths, cross the API boundary. Catalog
entries are candidates, not proof of model compatibility. Configuration must match
the MOSS architecture; ordinary LoRA stacks are preflighted before resident eviction.

The package registers exactly two custom node types:

- `KohakuTTGenerate` — **Kohaku-TT MOSS Render (p150)**. The appended device selector
  (`auto`, card 0, card 1) maintains legacy widget positions. Add two independent
  Render instances with devices `0` and `1` for concurrent asynchronous requests;
  each has its own prompt, checkpoint, LoRA stack or SnapRef, seed and output.
  Connect each to its own built-in Preview Image and queue both output branches;
  do not make one Render depend on the other. Both use the same loopback server
  started with `--devices 0,1`. The `render_async` entry point permits overlap,
  subject to ComfyUI scheduling; live UI/two-card behavior is not verified.
  This is independent inference, **not** sharding or distributed multi-host inference.
  For controlled ownership changes, see [pause/resume](../docs/playground-install.md#pauseresume-and-a-second-card).
- `KohakuTTSnapRef` — **Kohaku-TT SnapRef (filenames)**. Connect its `snapref` output
  to a Render instance. It packages one to four local ComfyUI input filenames.

No other custom nodes are required: type prompts directly into Render and connect
its decoded IMAGE output to ComfyUI's built-in Preview Image or Save Image. No VAE
Decode is needed. For references, upload/select files directly in SnapRef; no image,
mask or bounding-box node is required. Old workflows using removed node types must
be rebuilt with these two types; there are no hidden compatibility registrations.

## Original portable UI workflows

Load/drag one of these **UI-format JSON** files into ComfyUI (not an API prompt).
They use only the two public custom types above plus built-in Note and Preview Image:

- [Basic generation](workflows/basic_generation.json): startup checkpoint (blank),
  no adapter; edit the prompt and queue against your configured local server.
- [Turbo LoRA](workflows/turbo_lora.json): **incomplete, Render and Preview muted**.
  Refresh the catalogs; select a server-declared eligible base and your compatible
  turbo adapter, then **Add LoRA to stack**. Blank checkpoint is valid only if the
  startup default is eligible. Confirm a nonempty `ID=strength` stack and the
  adapter's recommended steps/CFG. Explicit addition to an empty stack may apply
  server-provided hints; restoration/refresh does not. The saved 28 steps/CFG 3
  are neutral defaults, **not** a turbo preset. No adapter is selected or bundled.
- [SnapRef (filenames)](workflows/snapref_filenames.json): **incomplete, Render and
  Preview muted**. Enter your configured adapter's allowlisted basename, upload or
  select `reference_1`, keep strength/weight positive, and verify compatibility with
  the startup checkpoint. Optional references remain `none`; LoRA stays empty.

For either adapter template, finish the selections **before** changing Render and
Preview to **Mode: Always** (unmute), then queue. Without a LoRA stack, or without
an active SnapRef image/strength, the source permits an unmodified baseline render;
that is **not** a successful turbo/SnapRef run. Muting prevents these intentionally
unconfigured examples from silently presenting baseline output as adapter output.
Preview uses temporary files, not output-directory saves; replace it with built-in
Save Image if desired.
No images, weights, catalog IDs, tokens or personal paths are embedded. All examples
leave checkpoint blank, device `auto`, seed control `fixed`, and the server at the
node's default loopback URL. Change that URL only for your approved local setup.

Offline checks (stdlib Python; Node.js additionally exercises the actual picker JS):

```sh
python -m unittest discover -s comfyui/tests -p test_ui_workflows.py -v
```

Checks cover source-derived widget order/ranges, the seed control slot, reciprocal
links, empty selections and disabled template state. JS hooks preserve the checkpoint
slot and omit their five nonserialized picker widgets; no catalog request is made.
The seed control is a frontend widget, not a Python input. The standard image-upload
button is likewise not serialized. Read-only comparison used local ComfyUI 0.49.2
`nodes.py` (PreviewImage) and frontend 1.62.3 source maps (`useIntWidget.ts`,
`valueControlWidgets.ts`, `useImageUploadWidget.ts`, `noteNode.ts`); those local
installations are not required by the portable checks. These are authored examples, not private workflow
exports. Static/JS-host checks do **not** establish real browser import, ComfyUI
execution, model/adapter compatibility or hardware output quality.

Shared rendering options:

- Checkpoint pickers show the server catalog. LoRA pickers append up to four distinct
  `ID=strength` lines (finite strengths in [-4, 4]); clearing the stack restores the
  unmodified base. Explicit `--lora-preset ID=STEPS` declarations override the
  conservative server-side acceleration hints described below. Clients never infer
  settings from filenames; adding to a nonempty stack does not reset sampling settings.
- CFG 1 skips negative DiT work. Mixed CFG batches retain the negative branch.
- `--lazy-dit` defers each worker's DiT until the first render, not its VAE.
- SnapRef accepts local ComfyUI filenames and preserves PNG alpha. The server
  resolves adapter **basenames only** inside `--snapref-adapter-dir`. No adapter or
  model weights are shipped. Only unquantized floating-point adapters are accepted.
  There is no preselected adapter: enter your configured adapter's basename.
  The SnapRef implementation's provenance/license still requires release review.

## Portable discovery configuration

No home/cache/model directory is searched implicitly. Supply any combination of:

| Material | Repeatable CLI root | Optional environment fallback |
| --- | --- | --- |
| DiT single-file candidates | `--dit-checkpoint-dir PATH` | `KOHAKU_TT_DIT_DIRS` |
| Ordinary LoRA candidates | `--lora-dir PATH` | `KOHAKU_TT_LORA_DIRS` |
| SnapRef basenames (one directory, not recursive) | `--snapref-adapter-dir PATH` | `KOHAKU_TT_SNAPREF_DIR` |

The first two environment values are path lists separated by the platform's path
separator (`:` on Linux). CLI roots replace the environment list for that category.
`--no-shared-model-defaults` ignores all three environment variables, not CLI roots.
`--model` is still required for the text encoder, VAE, tokenizer and base transformer.
There are no machine-specific paths or named nondefault checkpoint/adapter files.
Checkpoint selection and ordinary-LoRA eligibility are explicit generic configuration:
`--dit-checkpoint chosen=/your/checkpoint.safetensors --lora-base chosen` (with
`--lora ID=PATH` or `--lora-dir PATH`). `chosen` is your alias, not a special name.
Eligibility does not bypass the MOSS architecture/format checks below.

For example, using your own shell variables:

```sh
python examples/06_moss_image/serve.py --model "$MODEL_ROOT" \
  --dit-checkpoint-dir "$DIT_ROOT" --lora-dir "$LORA_ROOT" \
  --lora-base base --snapref-adapter-dir "$SNAPREF_ROOT" --lazy-dit
```

Explicit `--dit-checkpoint NAME=PATH` and `--lora ID=PATH` registrations remain
available. Explicit LoRAs take precedence over discovery of the same resolved file;
duplicate discovered targets are loaded once. Discovered IDs are opaque and stable
for an unchanged root/relative filename; moving a root changes its IDs. Paths do not
cross the API boundary. Root-relative labels are only presentation, never client paths.
Mark each compatible checkpoint alias with `--lora-base ALIAS`; eligibility is never
guessed from names. Use the catalog ID to opt in a discovered base. Stacks may contain
up to four registered/discovered adapters and work with eligible checkpoint switching;
SnapRef and ordinary LoRA stacks remain mutually exclusive.

Scans are startup-only and bounded: at most 32 roots, depth 8, 100,000 entries and
2,048 candidates per catalog. Headers are capped at 16 MiB; malformed/quantized
candidates are skipped with a bounded rejection reason in server stderr. Ordinary
discovery and the loader share metadata, target-name, dtype and shape checks, reading
only headers and one scalar alpha per target (never matrix payloads during discovery).
Full base compatibility and finite matrix values are checked by CPU preflight before
worker checkpoint eviction. Explicit registrations still defer validation to preflight;
they do not bypass it. Discovery is not a compatibility or output-quality guarantee.

### Supported ordinary LoRA format and troubleshooting

- Safetensors only, unquantized. Adapter metadata must contain
  `base=OpenMOSS-Team/MOSS-Image-SFT`. Optional `rank` must equal the decimal rank of
  every target. This is the existing supported architecture marker, **not** a filename,
  download instruction or automatic authorization of any base. No arbitrary metadata
  override is offered: supporting other architectures/markers requires an explicit
  compatibility policy and tests, not a silent fallback.
- Each target is exactly `diffusion_model.layers.N.proj.P`, with nonnegative decimal
  layer index `N` and `P` one of `q`, `k`, `v`, `o`, `ffn_up_gate`, `ffn_down`.
  Each needs exactly `.lora_down.weight`, `.lora_up.weight`, and `.alpha`; no other
  tensors are accepted. Other exporters' key schemes (e.g. A/B or text-encoder LoRA)
  are not automatically converted.
- Adapter down/up matrices and scalar alpha are **F32 only**; BF16/F16 adapters are
  not supported. Down is `[rank, input]`, up is `[output, rank]`, positive input/output
  dimensions and rank 1–1024. Alpha is finite (zero/negative allowed); merge scale is
  `alpha / rank * strength`. Matrices must also be finite, checked during preflight.
- The selected base must match the configured MOSS model's targets and full shapes.
  Directory bases require native unfused BF16 projection weights. Single-file bases
  may have a validated wrapper prefix/fused QKV and BF16 or F16 projection weights;
  full key/shape validation and optional RoPE-buffer validation still apply. F32
  projection merge targets, quantized weights/scales and unknown layers are rejected.
  Non-projection tensor handling is unchanged. No unsupported dtype expansion occurs.

If an adapter is missing from the picker, inspect the startup stderr rejection reason
(the shared scanner currently prefixes these messages `Skipping DiT checkpoint`, even
for ordinary LoRAs). Check metadata, exact key triples and F32 descriptors first.
An oversized/malformed header is not retried with an unrestricted reader. An explicit
`--lora ID=PATH` helps identify a failing file at preflight but cannot make an unsupported
format valid. For `unknown source target` or `invalid LoRA shapes or dtypes`, verify
adapter/base architecture and dimensions; do not just relabel metadata. For
`incompatible source tensor`, use a supported unquantized base dtype/layout. Nonfinite
alpha/matrices must be fixed at export. Check the server log for the specific cause;
clients intentionally receive a generic preflight failure without server paths.

### Optional SnapRef automatic matting

Set `SNAPREF_MOSS_ISNETIS=/your/trusted/isnetis.onnx` explicitly in the **server**
environment to use automatic foreground matting. No model directory, current directory
or ancestor is searched, and nothing is downloaded. The optional Python dependency
`onnxruntime` must be available in that environment; inference requests the CPU provider.
The file and runtime are not bundled or required for ordinary rendering/LoRA.
`--no-shared-model-defaults` controls only the three discovery-root variables above,
not this separate explicit matting setting.

With no usable explicit foreground mask or source alpha, `background=auto` falls back
to all image tokens when the runtime/model is missing or matting fails, warning once;
`background=remove` instead fails with an actionable mask/matting error. `keep` does
not attempt matting. A usable explicit mask takes precedence over source alpha, and
neither requires ONNX. A missing `SNAPREF_MOSS_ISNETIS` file is an error, not a reason
to search elsewhere. Model paths are administrator configuration, never client input.

Acceleration advice is emitted only for filenames containing a separate `turbo`,
`lightning`, `acceleration`, `distill` or `distilled` token plus a single consistent
1–100 step count (`8steps`, `8_step`, `step8`, etc.). Ordinary filenames, missing counts,
out-of-range counts and conflicting hints yield no defaults. Directory names do not
count. An explicit `--lora-preset ID=STEPS` always wins and can supply advice where
inference is deliberately silent. A hint means CFG 1 plus the stated step count; it
is optional UI advice, not an enforced server sampler setting or compatibility claim.

The service binds loopback. Keep it private; its control token protects pause/resume,
not a general network-facing authentication boundary. Do not expose it publicly.
An earlier pre-remediation public snapshot passed one default MOSS 512 × 512
P150 render with Python 3.13, a cached upstream backend wheel and CPU torch 2.15.
There has been no fresh network install, post-remediation hardware run or live
ComfyUI verification; that historical smoke test does not validate this candidate.
See [release review](../PUBLIC_RELEASE_REVIEW.md) for scope and known gaps.
