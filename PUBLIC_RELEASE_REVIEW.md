# Playground v0.1.0 source-only candidate — review required

## Baseline and credit

This review covers a curated feature delta on upstream Kohaku-TT baseline
`3662613aab747074292757f5f4095d7b1ad8ae09` (`0.1.1`). Upstream license, author credits and available baseline history are preserved;
the landing README is fork-specific, with upstream credit and documentation links. The Apache-2.0
`LICENSE` continues to apply to upstream material; this document does not establish
rights to third-party adaptations or weights. Local author identity is unchanged.

At initial review, the shallow checkout had one reachable commit: the pinned
baseline was both HEAD and the shallow boundary. Separately, [public upstream commit metadata](https://api.github.com/repos/KohakuBlueleaf/Kohaku-TT/commits?sha=3662613aab747074292757f5f4095d7b1ad8ae09&per_page=100&page=1)
across three pages traces a linear chain of **211 commits**, including that tip,
its parent `ac81ff2b102719f6d7c263f7feef0d559dd9c754` and the
[root](https://github.com/KohakuBlueleaf/Kohaku-TT/tree/d8c24f5a83561e1f021bb086828335a771ef98ee).
The reported tip tree matches the local Git tree. Path histories show only the
root commit for `LICENSE` and `examples/06_moss_image/vae.py`, and no changes
for a root `NOTICE`. The root license matches the baseline and candidate byte
for byte. This checks metadata and selected files, not commit signatures,
every historical file or contributor rights.

## Release identity (not a package release)

**Playground v0.1.0** labels this proposed source snapshot only. It is not the
upstream runtime's version: `pyproject.toml` still declares `name = "kohakutt"`,
`version = "0.1.1"`, and the `kohakutt` import and `ktt` command remain unchanged.
No Playground PyPI publication, upstream runtime renaming, tag, wheel, sdist or
other released artifact is authorized or produced by this review. Upstream install
instructions and historical `0.1.0` measurements do not identify this candidate.

## Curated feature scope

- MOSS checkpoint selection: native shards and prefixed/fused single files; opaque
  allowlisted aliases, bounded explicit-root catalogs and ComfyUI checkpoint picker.
- Ordinary LoRA stacking: up to four adapters, strict preflight, FP32 accumulation
  before BF16 rounding, worker-local residency identities and clear-stack restore.
- CFG 1 negative-pass omission and lazy per-worker DiT loading.
- Independent routing on local card indexes 0/1, round-robin legacy requests,
  explicit device echo validation and independent asynchronous render nodes.
- ComfyUI bridge, checkpoint/LoRA picker assets, and filename-based SnapRef inputs.
- Synthetic CPU tests; no bundled weights, external runtime fixtures, personal
  prompts/images, machine-specific launchers or additional named model presets.

The inference additions use BF16 weights/activations (small modulation tensors may
remain FP32 as upstream requires). Quantized base checkpoints and adapters are
rejected, not silently interpreted. Existing unrelated upstream backend capabilities
are retained; this is not a claim that all baseline source is BF16-only.

The three inherited publication workflows (`release`, `nightly`, `auto-patch-release`)
are deleted in this delta. CI is retained. This review does not authorize publication.

## Provenance release gate

The checkpoint/routing/bridge additions were selected from the local feature
worktree, including required previously untracked LoRA and CPU-test files, without
importing feature history. Local presence and passing tests are not legal clearance.
Prominent credits and modified-upstream-file notices are included; the
[third-party notices and per-file inventory](THIRD_PARTY_NOTICES.md) identify
Kohaku-TT, ArcAnima/SnapRef Moss, DeepGHS/imgutils, Diffusers v0.38.0 and ComfyUI.
The retained MIT notice exactly matches the pinned DeepGHS license. ArcAnima's
matting reference does not establish which imgutils revision was consulted.
The [source comparisons](THIRD_PARTY_NOTICES.md#differential-comparison-and-limits)
distinguish ComfyUI API use from the encoder's behavior and implementation.
The current filename picker scans the input directory with Python's `os.scandir`.
Earlier development tests used ArcAnima's runtime for comparison. Neither that
external test harness nor its dependencies, weights or reference images are bundled.

**Maintainer confirmation.** The maintainer reports being the only human
contributor to the fork-specific changes, working with coding agents, and confirms
authority to publish their own contributions under Apache-2.0. That confirmation
does not cover third-party material. The available records do not establish
whether the agents adapted external implementation code or only matched its
behavior. The remaining provenance questions below require review before
publication; neither the tests nor the source comparisons settle them.

## Candidate inventory and offline evidence

The complete Git-visible delta against the pinned baseline is **62 paths: 12
modified, 3 deleted and 47 additions**. The source candidate contains
**839 files: 780 unchanged upstream files plus 59 changed/additional files**.
The [per-file inventory](THIRD_PARTY_NOTICES.md#per-file-delta-inventory) includes
the retained CI modification, catalog/URL policy modules,
transport/workflow/lifecycle tests and all three JSON workflows. Latest install,
model-format, explicit optional matting and measurement caveats are included.
All 12 modified baseline files have prominent modification notices; inherited
license text is byte-identical to the pinned baseline. No release workflow remains.

The offline inventory covered all source files, including then-untracked files
that `git diff` omitted. No binary/model/image/archive files
or symlinks were found; workflow JSON embeds no images/weights. No credential or
private-workstation-path findings remain after manual classification: two URL
scanner matches are synthetic rejection fixtures (values withheld here), and an
unchanged upstream NumPy-executor docstring uses “oracle” for numerical reference,
not excluded research. No excluded private research checkout, quantized feature
code, external SnapRef package or fixture was identified in the delta. Existing
upstream `experiments/` and unrelated backend/quantization capabilities are retained,
not newly imported research. Pattern/manual review is not a proof that no secret
or rights issue exists; author review is still required.

**Do not archive this working directory wholesale.** Only the reconciled source
inventory is in scope. Exclude ignored runtime logs, caches, repository metadata
and local review artifacts. Recheck the inventory after changes and inspect any
future distribution separately. No artifact packaging was performed.

## Open authorization questions

1. Does any SnapRef, matting or test code incorporate third-party material
   requiring permission or notices beyond those already recorded?
2. Did the VAE or bridge adapt ComfyUI, Diffusers or other implementation code
   in a way that creates additional licensing or notice obligations?

Model, adapter and reference-image permissions are separate from source rights.

## Follow-up boundaries

- The [canonical candidate install guide](docs/playground-install.md) covers cached
  wheel versus source builds, uv, fuser/psmisc, SFPI, the default model layout,
  loopback serving, health, first render, pause/resume and independent two-card
  wiring. README contains the only short AI-assisted install prompt.
- An earlier pre-remediation public snapshot passed one default MOSS 512 × 512
  P150 render using Python 3.13, a cached upstream backend wheel and CPU torch 2.15.
  No fresh network install, post-remediation hardware run or live ComfyUI verification
  has been performed. This historical result is not current-candidate validation.
  Documentation remediation used static checks only: no install, network, device
  probe, service or render. Native source builds remain unverified.
- Opt-in portable CLI/environment roots for DiT, ordinary LoRAs
  and SnapRef, preserving explicit registrations and base eligibility. No workstation
  folders or pinned caches are inferred. Conservative acceleration filename step
  hints are optional and explicit presets override them; ordinary/conflicting names
  supply no defaults. `--no-shared-model-defaults` disables environment fallbacks.
  See `comfyui/README.md` for configuration, scan bounds and symlink policies.
- ComfyUI registration is limited to `KohakuTTGenerate` (MOSS Render) and
  `KohakuTTSnapRef` (filenames). Dual-card workflows use independent asynchronous
  Render instances. Generic checkpoint/LoRA pickers and backend routing remain;
  synthetic workflows need no other custom nodes. No cross-host/distributed inference.
- Hardware numerics, memory eviction/recovery, card identity/routing and real
  ComfyUI browser behavior remain experimental. No additional hardware or browser
  validation is planned or required for this source preview.
- After the picker change, the local Playground CPU suite had **255 passed, 2 skipped**. The passes
  include all 12 previously omitted HTTP tests using mocked workers on numeric
  loopback (`127.0.0.1`). Two full-ComfyUI tests skipped because the required
  ComfyUI source was unavailable. This was not hosted CI or live UI verification.
  Broader optional-integration testing also recorded **39 unresolved failures**:
  25 decoder-cache API failures with the installed transformers and 14 native-op
  rewrite-count failures without the required `torch.ops.ktt` operators. Those
  were reproduced against the earlier baseline; preserving the upstream minimal
  CI dependency profile does not fix or validate these optional integrations.
