# MOSS-Image on tt

> Modified from Kohaku-TT baseline `3662613aab747074292757f5f4095d7b1ad8ae09`:
> BF16 CLI, Playground links and historical measurement labels added. See
> [third-party notices](../../THIRD_PARTY_NOTICES.md).

For this fork's server and ComfyUI workflow, start with the
[playground install guide](../../docs/playground-install.md). The CLI below uses
BF16 only; quantized checkpoints/adapters are not supported by the fork's DiT path.
The historical performance observations below belong to upstream, not current
fork benchmarks or validation. No weights are bundled.

Text-to-image with [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base),
written as plain PyTorch modules and run on a Tenstorrent card: a Qwen3.5 text encoder
(gated DeltaNet + attention layers), a 42-block DiT sampled with Euler flow matching and
classifier-free guidance, and the FLUX.2 VAE decoder. No model library is used for compute
(the tokenizer comes from `transformers`); every op is an aten op with a tt kernel.

```bash
# one image
python examples/06_moss_image/generate.py --model /path/to/MOSS-Image-Base \
    --prompt "a lighthouse on a rocky coast at sunset" --size 1024 --out out.png

# a sweep: every prompt file x cfg x seed, one process per chip
for chip in 0 1; do
    TT_VISIBLE_DEVICES=$chip python examples/06_moss_image/generate.py \
        --model /path/to/MOSS-Image-Base --prompts prompts/ --negative negative.txt \
        --cfgs 3 4.5 6 --seeds 0 1 --shard $chip/2 --out-dir images/ &
done; wait
```

`--model` is the checkpoint directory in the Hugging Face layout (`text_encoder/`,
`transformer/`, `vae/`, `tokenizer/`). A prompt file sets its image size with a first
line `WxH` or a `canvas=WxH` anywhere in the text; otherwise `--size` / `--width` /
`--height` apply.

The models load once. The text encoder encodes every prompt (and the negative prompt)
in one batch and is freed; then the DiT and the VAE load. Each prompt's (cfg, seed) jobs
sample as one batch, and every image is decoded and saved as soon as its batch is done:
a PNG, its latent (`.pt`) and its settings (`.json`).

| option | default | meaning |
|---|---|---|
| `--prompts DIR` | | every `*.txt` in DIR is a prompt |
| `--negative TEXT_OR_FILE` | empty | the negative prompt |
| `--cfgs`, `--seeds` | 3.0, 0 | guidance scales and seeds; every combination runs |
| `--steps` | 28 | sampler steps |
| `--batch` | all | most (cfg, seed) rows per DiT batch |
| `--weights` | `bf16` | Only `bf16` is accepted by this fork |
| `--te-device` | `tt` | `cpu`: run the text encoder in fp32 on the host |
| `--text-cache FILE` | | text states read from FILE when it holds every prompt, else written there after encoding (shards of a sweep share one) |
| `--shard i/n` | `0/1` | this process's share of the jobs |
| `--fidelity`, `--approx`, `--attention` | HiFi2, off, exact | numerics scope for the run ([numerics](../../docs/concepts/numerics.md)) |
| `--compile` | off | the DiT trunk through `torch.compile` |

## Files

| file | contents |
|---|---|
| `text_encoder.py` | Qwen3.5 text model: gated attention (GQA, qk-norm, partial RoPE), gated DeltaNet (causal conv, chunked delta rule with a triangular solve), SiLU MLP |
| `dit.py` | MOSS DiT: text refinement blocks, joint image + text blocks with shared modulation, qk-RMSNorm, 4-axis RoPE, SiTU FFN |
| `vae.py` | FLUX.2 VAE decoder: batch-norm de-normalization, 2 x 2 unpatchify, ResNet / attention / upsample blocks |
| `generate.py` | the pipeline: encode, sample, decode, save |
| `serve.py` | loopback server, shared CPU text encoder and independent card workers |

## Precision

| part | weights | activations | math inside ops |
|---|---|---|---|
| text encoder (CLI default `--te-device tt`) | bf16 | bf16 | fp32 vector math |
| DiT | bf16 (small modulation tensors may remain fp32) | bf16 (residual stream included) | fp32 inside `ktt.rms_norm`, `ktt.rotary` and the fused SiTU / gated-residual chains |
| VAE | bf16 | bf16 | fp32 group norm |

The server runs its shared text encoder on CPU in BF16, unlike the CLI's
`--te-device cpu` option, which uses FP32. Ordinary LoRA
source matrices must be F32; see the [adapter requirements](../../comfyui/README.md#supported-ordinary-lora-format-and-troubleshooting)
before selecting adapters. BF16 inference is not permission to relabel unsupported
adapter metadata or dtypes.

Matmuls accumulate in fp32 at HiFi2. Historical upstream numerical observations are
in [performance](../../docs/concepts/performance.md).

## Historical upstream speed (one P150A)

These inherited measurements include the former bfp8 configuration and were not
rerun for this BF16 fork. Do not use them to predict current latency or quality.

| | time |
|---|---|
| DiT forward, 1360 x 768, 1615 text tokens | 0.652 s |
| CFG step (cond + uncond), 1024 x 1024, 300 text tokens | 1.18 s (0.935 s before; to be revisited) |
| CFG step, 1360 x 768, 1615 text tokens | 1.104 s |
| VAE decode, 1312 x 800 (repeat size / first decode at a size) | 1.1 s / about 1 min |
| text encoder, 5 prompts up to 1615 tokens (tt) | about 1 min |

The first decode at a new image size pays TT-NN's host setup for new shapes
([TT-NN known issues](../../docs/reference/ttnn-known-issues.md)); later images of that size decode
warm.

## Historical upstream guidance

These are inherited qualitative observations, not a validated fork quality claim.

The DiT in bf16 carries a noise floor of a few percent per forward (any rounding
difference moves the velocity by 4.5% on the CPU in bf16, 12% on tt), and
classifier-free guidance scales it with the guidance scale
([performance](../../docs/concepts/performance.md)). cfg 1.5-4.5 with an empty negative
prompt gives clean images; higher scales and long negative prompts show oversaturation.
