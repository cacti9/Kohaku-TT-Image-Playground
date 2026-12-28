"""The MOSS DiT loader (examples/06_moss_image/dit.py) reads either key layout: an
official diffusers transformer/ dir, and a wrapper-prefixed single file with q / k / v
already fused into one weight (a ComfyUI-style export). Both must give the same model,
and the official one must give it exactly as it always did."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file

DIT = Path(__file__).parents[2] / "examples/06_moss_image/dit.py"
CONFIG = {
    "dim": 32,
    "ffn_dim": 64,
    "num_heads": 4,
    "num_layers": 2,
    "text_dim": 48,
    "freq_dim": 16,
    "latent_channels": 8,
    "rope_base": 10000.0,
}
# load_dit keeps the modulation path in fp32; everything else lands in bf16.
FP32 = ("time_embedding.", "shared_block_modulation.", "video_head_modulation.")


def _dit():
    spec = importlib.util.spec_from_file_location("moss_dit", DIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dit = _dit()


def source_state():
    """Every weight of a tiny DiT, named as the official checkpoint names them."""
    torch.manual_seed(0)
    model = dit.MossDiT(**CONFIG)
    return {k: v.clone() for k, v in model.state_dict().items()}


def cast(state):
    """A state dict as load_weights leaves it: fp32 under FP32, bf16 elsewhere."""
    return {
        k: v.to(torch.float32 if k.startswith(FP32) else torch.bfloat16)
        for k, v in state.items()
    }


def comfy_state(state, prefix="model.diffusion_model."):
    """The same weights as a ComfyUI export: every key prefixed, q / k / v fused."""
    out = {}
    for name, value in state.items():
        if name.endswith(".proj.q.weight"):
            head = name[: -len("q.weight")]
            out[prefix + head + "qkv.weight"] = torch.cat(
                [state[head + c + ".weight"] for c in ("q", "k", "v")]
            )
        else:
            out[prefix + name] = value
    return out


def expected(state):
    """What a load leaves behind: q / k / v in one fused projection, and the fused FFN
    up / gate split into hidden and gate."""
    out = cast(state)
    for name in [n for n in state if n.endswith(".proj.q.weight")]:
        head = name[: -len("q.weight")]
        out[head + "qkv.weight"] = cast(
            {"x": torch.cat([state[head + c + ".weight"] for c in ("q", "k", "v")])}
        )["x"]
        for c in ("q", "k", "v"):
            out.pop(head + c + ".weight")
    for name in [n for n in state if n.endswith(".proj.ffn_up_gate.weight")]:
        head = name[: -len("ffn_up_gate.weight")]
        hidden, gate = out[name].chunk(2, 0)
        out[head + "ffn_hidden.weight"] = hidden
        out[head + "ffn_gate.weight"] = gate
        out.pop(name)
    return out


def check(got, want):
    """`got` holds exactly `want`'s names, each with an identical value."""
    assert set(got) == set(want), set(got) ^ set(want)
    for name in want:
        assert got[name].dtype == want[name].dtype, name
        assert torch.equal(got[name], want[name]), name


@pytest.fixture
def root(tmp_path):
    """A model root: transformer/config.json and the official shards, split in two."""
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps(CONFIG))
    state = source_state()
    names = sorted(state)
    half = len(names) // 2
    for part, shard in enumerate((names[:half], names[half:])):
        save_file(
            {n: state[n] for n in shard},
            tmp_path / "transformer" / f"p{part}.safetensors",
        )
    return tmp_path


def test_official_dir_is_unchanged(root):
    """The layout --model already points at: no prefix, split q / k / v."""
    check(
        dit.load_dit(root / "transformer", torch.device("cpu")).state_dict(),
        expected(source_state()),
    )


def test_new_load_dit_matches_the_old_one(root):
    """The default path still does exactly what it did before: meta build, stream, fuse,
    split, same keep_fp32 prefixes."""
    with torch.device("meta"):
        model = dit.MossDiT(**CONFIG)
    model.rope = dit.RoPE(
        model.layers[0].proj["q"].weight.shape[0] // model.layers[0].heads, 10000.0
    )
    dit.load_weights(model, root / "transformer", "cpu", torch.bfloat16, keep_fp32=FP32)
    for layer in model.layers:
        layer.fuse_qkv()
        layer.split_ffn()
    check(
        model.state_dict(),
        dit.load_dit(root / "transformer", torch.device("cpu")).state_dict(),
    )


def test_comfy_file_by_flag(root):
    """--checkpoint FILE: prefixed, qkv-fused; config.json comes from --model."""
    path = root / "example.safetensors"
    save_file(comfy_state(source_state()), path)
    check(
        dit.load_dit(root / "transformer", "cpu", checkpoint=path).state_dict(),
        expected(source_state()),
    )


def test_comfy_file_without_the_flag(root):
    """The same file reached through --model alone: the layout comes off the header."""
    for name in ("p0.safetensors", "p1.safetensors"):
        (root / "transformer" / name).unlink()
    save_file(comfy_state(source_state()), root / "transformer" / "example.safetensors")
    check(
        dit.load_dit(root / "transformer", torch.device("cpu")).state_dict(),
        expected(source_state()),
    )


def test_prefixed_but_split(root):
    """A wrapper prefix with q / k / v still split: fuse afterwards as usual."""
    path = root / "Prefixed.safetensors"
    save_file(
        {"model.diffusion_model." + k: v for k, v in source_state().items()}, path
    )
    check(
        dit.load_dit(root / "transformer", "cpu", checkpoint=path).state_dict(),
        expected(source_state()),
    )


def test_layout_detected(root):
    names = set(dit.MossDiT(**CONFIG).state_dict())
    assert dit.checkpoint_layout(dit.weight_files(root / "transformer"), names) == (
        "",
        False,
    )
    path = root / "example.safetensors"
    save_file(comfy_state(source_state()), path)
    assert dit.checkpoint_layout(dit.weight_files(path), names) == (
        "model.diffusion_model.",
        True,
    )
    path = root / "Prefixed.safetensors"
    save_file(
        {"model.diffusion_model." + k: v for k, v in source_state().items()}, path
    )
    assert dit.checkpoint_layout(dit.weight_files(path), names) == (
        "model.diffusion_model.",
        False,
    )


def test_foreign_checkpoint(root):
    """Weights of another model fail on the header, not 460 meta tensors later."""
    save_file(
        {"unet.blocks.0.attn.q.weight": torch.zeros(4, 4)}, root / "other.safetensors"
    )
    with pytest.raises(ValueError, match=r"none of its 1 keys names this model"):
        dit.load_dit(root / "transformer", "cpu", checkpoint=root / "other.safetensors")


def test_missing_checkpoint(root):
    with pytest.raises(ValueError, match="no safetensors checkpoint at"):
        dit.weight_files(root / "transformer" / "sub")
    with pytest.raises(ValueError, match="no safetensors checkpoint at"):
        dit.weight_files(root / "gone.safetensors")
    with pytest.raises(ValueError, match="missing checkpoint file"):
        dit.weight_files([root / "gone.safetensors"])
