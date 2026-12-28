"""CPU-only contract tests for native SFT load-time LoRA merging."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file

spec = importlib.util.spec_from_file_location(
    "moss_lora_dit", Path(__file__).parents[2] / "examples/06_moss_image/dit.py"
)
dit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dit)
CONFIG = dict(
    dim=32,
    ffn_dim=64,
    num_heads=4,
    num_layers=2,
    text_dim=48,
    freq_dim=16,
    latent_channels=8,
    rope_base=10000.0,
)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "transformer"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(CONFIG))
    torch.manual_seed(11)
    model = dit.MossDiT(**CONFIG)
    state = {
        k: v.detach().bfloat16() if ".proj." in k else v.detach().clone()
        for k, v in model.state_dict().items()
    }
    save_file(state, root / "model.safetensors")
    return root, state


def adapter(path, state, names, *, alpha=2.14, rank=2, metadata=None):
    data = {}
    for idx, name in enumerate(names):
        rows, cols = state[name].shape
        stem = "diffusion_model." + name.removesuffix(".weight")
        data[stem + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)
        data[stem + ".lora_down.weight"] = torch.full((rank, cols), 0.125 * (idx + 1))
        data[stem + ".lora_up.weight"] = torch.full((rows, rank), 0.25)
    save_file(
        data,
        path,
        metadata=metadata
        or {"base": "OpenMOSS-Team/MOSS-Image-SFT", "rank": str(rank)},
    )


def expected(base, contributions):
    out = base.float()
    for strength, alpha, rank, idx in contributions:
        down = torch.full((rank, base.shape[1]), 0.125 * (idx + 1))
        up = torch.full((base.shape[0], rank), 0.25)
        out.addmm_(up, down, alpha=strength * alpha / rank)
    return out.bfloat16()


def test_two_adapters_merge_once_before_fusion_and_do_not_accumulate(source, tmp_path):
    root, state = source
    names = [f"layers.0.proj.{p}.weight" for p in ("q", "k", "v", "ffn_up_gate")]
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    adapter(a, state, names)
    adapter(b, state, names)
    alpha = float(torch.tensor(2.14, dtype=torch.float32))
    want = [
        expected(state[n], [(1, alpha, 2, i), (0.5, alpha, 2, i)])
        for i, n in enumerate(names)
    ]
    merged = dit.load_dit(root, "cpu", lora_stack=[(a, 1.0), (b, 0.5)])
    assert torch.equal(merged.layers[0].proj["qkv"].weight, torch.cat(want[:3]))
    hidden, gate = want[3].chunk(2)
    assert torch.equal(merged.layers[0].proj["ffn_hidden"].weight, hidden)
    assert torch.equal(merged.layers[0].proj["ffn_gate"].weight, gate)
    assert merged.state_dict()["time_embedding.0.weight"].dtype == torch.float32
    again = dit.load_dit(root, "cpu", lora_stack=[(a, 1.0), (b, 0.5)])
    assert torch.equal(
        merged.layers[0].proj["qkv"].weight, again.layers[0].proj["qkv"].weight
    )
    changed = dit.load_dit(root, "cpu", lora_stack=[(a, 0.5)])
    assert torch.equal(
        changed.layers[0].proj["qkv"].weight,
        torch.cat(
            [expected(state[n], [(0.5, alpha, 2, i)]) for i, n in enumerate(names[:3])]
        ),
    )
    clean = dit.load_dit(root, "cpu")
    assert torch.equal(
        clean.layers[0].proj["qkv"].weight, torch.cat([state[n] for n in names[:3]])
    )
    assert not torch.equal(
        clean.layers[0].proj["qkv"].weight, merged.layers[0].proj["qkv"].weight
    )


@pytest.mark.parametrize(
    "problem",
    [
        "nan_alpha",
        "bad_shape",
        "unknown",
        "extra_key",
        "missing_key",
        "bad_dtype",
        "bad_rank",
        "bad_metadata",
        "bad_strength",
    ],
)
def test_reject_invalid_adapter_before_loading(source, tmp_path, problem):
    root, state = source
    path = tmp_path / "bad.safetensors"
    stem = "diffusion_model.layers.0.proj.q"
    down = torch.ones((2, 32))
    up = torch.ones((32, 2))
    if problem == "bad_shape":
        up = torch.ones((31, 2))
    if problem == "unknown":
        stem = "diffusion_model.layers.99.proj.q"
    data = {
        stem + ".alpha": torch.tensor(float("nan") if problem == "nan_alpha" else 2.0),
        stem + ".lora_down.weight": down,
        stem + ".lora_up.weight": up,
    }
    if problem == "extra_key":
        data["unexpected"] = torch.tensor(1.0)
    if problem == "missing_key":
        del data[stem + ".lora_up.weight"]
    if problem == "bad_dtype":
        data[stem + ".lora_down.weight"] = down.bfloat16()
    meta = {
        "base": (
            "wrong" if problem == "bad_metadata" else "OpenMOSS-Team/MOSS-Image-SFT"
        ),
        "rank": "3" if problem == "bad_rank" else "2",
    }
    save_file(data, path, metadata=meta)
    with pytest.raises(ValueError):
        dit.load_dit(
            root,
            "cpu",
            lora_stack=[(path, float("inf") if problem == "bad_strength" else 1.0)],
        )


def test_reject_unsupported_modes_and_non_native_checkpoint(source, tmp_path):
    root, state = source
    path = tmp_path / "adapter.safetensors"
    adapter(path, state, ["layers.0.proj.q.weight"])
    stack = [(path, 1.0)]
    with pytest.raises(ValueError, match="standard BF16"):
        dit.load_dit(root, "cpu", dtype=torch.float32, lora_stack=stack)
    with pytest.raises(ValueError, match="unknown DiT mode"):
        dit.load_dit(root, "cpu", mode="unsupported", lora_stack=stack)
    fused = {}
    for name, value in state.items():
        if name.endswith(".proj.q.weight"):
            prefix = name.removesuffix("q.weight")
            fused[prefix + "qkv.weight"] = torch.cat(
                [state[prefix + part + ".weight"] for part in ("q", "k", "v")]
            )
        elif not name.endswith((".proj.k.weight", ".proj.v.weight")):
            fused[name] = value
    fused_path = tmp_path / "fused.safetensors"
    save_file(fused, fused_path)
    merged = dit.load_dit(root, "cpu", checkpoint=fused_path, lora_stack=stack)
    alpha = float(torch.tensor(2.14))
    assert torch.equal(
        merged.layers[0].proj["qkv"].weight,
        torch.cat(
            [
                expected(state["layers.0.proj.q.weight"], [(1.0, alpha, 2, 0)]),
                state["layers.0.proj.k.weight"],
                state["layers.0.proj.v.weight"],
            ]
        ),
    )


def test_prefixed_single_file_fused_stack_and_structure(source, tmp_path):
    root, state = source
    names = [
        f"layers.0.proj.{p}.weight" for p in ("q", "k", "v", "ffn_up_gate", "ffn_down")
    ]
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    adapter(a, state, names)
    adapter(b, state, names)
    fused = {}
    for name, value in state.items():
        if name.endswith(".proj.q.weight"):
            prefix = name.removesuffix("q.weight")
            fused[prefix + "qkv.weight"] = torch.cat(
                [state[prefix + p + ".weight"] for p in "qkv"]
            )
        elif not name.endswith((".proj.k.weight", ".proj.v.weight")):
            fused[name] = value
    path = tmp_path / "base.safetensors"
    save_file({"model.diffusion_model." + k: v for k, v in fused.items()}, path)
    stack = [(a, 1.0), (b, -0.5)]
    merged = dit.load_dit(root, "cpu", checkpoint=path, lora_stack=stack)
    alpha = float(torch.tensor(2.14))
    want = [
        expected(state[n], [(1.0, alpha, 2, i), (-0.5, alpha, 2, i)])
        for i, n in enumerate(names)
    ]
    assert torch.equal(merged.layers[0].proj["qkv"].weight, torch.cat(want[:3]))
    assert torch.equal(merged.layers[0].proj["ffn_down"].weight, want[4])
    assert torch.equal(merged.layers[0].proj["ffn_hidden"].weight, want[3].chunk(2)[0])
    clean = dit.load_dit(root, "cpu", checkpoint=path)
    assert torch.equal(
        clean.layers[0].proj["qkv"].weight, fused["layers.0.proj.qkv.weight"]
    )
    del fused["layers.1.norm1.weight"]
    save_file({"model.diffusion_model." + k: v for k, v in fused.items()}, path)
    with pytest.raises(ValueError, match="missing or unexpected"):
        dit.load_dit(root, "cpu", checkpoint=path, lora_stack=stack)


def test_fp16_single_file_accumulates_before_bf16_rounding(source, tmp_path):
    root, state = source
    state = {name: value.half() for name, value in state.items()}
    name = "layers.0.proj.q.weight"
    state[name].fill_(1.00390625)  # exact FP16, halfway between adjacent BF16 values
    fused = {}
    for key, value in state.items():
        if key.endswith(".proj.q.weight"):
            prefix = key.removesuffix("q.weight")
            fused[prefix + "qkv.weight"] = torch.cat(
                [state[prefix + p + ".weight"] for p in "qkv"]
            )
        elif not key.endswith((".proj.k.weight", ".proj.v.weight")):
            fused[key] = value
    path = tmp_path / "fp16.safetensors"
    save_file({"model.diffusion_model." + k: v for k, v in fused.items()}, path)
    lora = tmp_path / "adapter.safetensors"
    stem = "diffusion_model.layers.0.proj.q"
    save_file(
        {
            stem + ".alpha": torch.tensor(1.0),
            stem + ".lora_down.weight": torch.full((1, 32), 0.001),
            stem + ".lora_up.weight": torch.ones((32, 1)),
        },
        lora,
        metadata={"base": "OpenMOSS-Team/MOSS-Image-SFT", "rank": "1"},
    )
    merged = dit.load_dit(root, "cpu", checkpoint=path, lora_stack=[(lora, 1.0)])
    expected_q = (state[name].float() + 0.001).bfloat16()
    premature = (state[name].bfloat16().float() + 0.001).bfloat16()
    assert not torch.equal(expected_q, premature)
    assert torch.equal(merged.layers[0].proj["qkv"].weight[:32], expected_q)
    clean = dit.load_dit(root, "cpu", checkpoint=path)
    assert torch.equal(
        clean.layers[0].proj["qkv"].weight, fused["layers.0.proj.qkv.weight"].bfloat16()
    )
    # The legacy directory path remains BF16-only for adapter target matrices.
    native = tmp_path / "native"
    native.mkdir()
    save_file(state, native / "weights.safetensors")
    with pytest.raises(ValueError, match="incompatible source tensor"):
        dit.validate_lora_stack(
            [(lora, 1.0)], dit.weight_files(native), dit.MossDiT(**CONFIG).state_dict()
        )


@pytest.mark.parametrize("problem", [None, "value", "dtype", "shape", "extra"])
def test_single_file_nonpersistent_rope_requires_exact_match(source, tmp_path, problem):
    root, state = source
    path = tmp_path / "base.safetensors"
    lora = tmp_path / "adapter.safetensors"
    adapter(lora, state, ["layers.0.proj.q.weight"])
    bands = dit.RoPE(CONFIG["dim"] // CONFIG["num_heads"], 10000.0).bands
    if problem == "value":
        bands = bands.clone()
        bands[0] = torch.nextafter(bands[0], torch.tensor(float("inf")))
    elif problem == "dtype":
        bands = bands.half()
    elif problem == "shape":
        bands = bands[:-1]
    data = {"model.diffusion_model." + key: value for key, value in state.items()}
    data["model.diffusion_model.rope.bands"] = bands
    if problem == "extra":
        data["model.diffusion_model.rope.other"] = torch.ones(1)
    save_file(data, path)
    if problem:
        with pytest.raises(ValueError, match="rope.bands|missing or unexpected"):
            dit.load_dit(root, "cpu", checkpoint=path, lora_stack=[(lora, 1.0)])
    else:
        merged = dit.load_dit(root, "cpu", checkpoint=path, lora_stack=[(lora, 1.0)])
        assert torch.equal(merged.rope.bands, bands)


def test_nonfinite_matrix_rejected(source, tmp_path):
    root, state = source
    path = tmp_path / "nan.safetensors"
    stem = "diffusion_model.layers.0.proj.q"
    save_file(
        {
            stem + ".alpha": torch.tensor(2.0),
            stem + ".lora_down.weight": torch.full((2, 32), float("nan")),
            stem + ".lora_up.weight": torch.ones((32, 2)),
        },
        path,
        metadata={"base": "OpenMOSS-Team/MOSS-Image-SFT", "rank": "2"},
    )
    with pytest.raises(ValueError, match="nonfinite LoRA matrix"):
        dit.load_dit(root, "cpu", lora_stack=[(path, 1.0)])


@pytest.mark.parametrize(
    "defect,reason",
    [
        ("valid", None),
        ("no-rank", None),
        ("missing-base", "identify the SFT base"),
        ("wrong-base", "identify the SFT base"),
        ("rank", "rank metadata"),
        ("target", "unsupported LoRA target"),
        ("missing-up", "incomplete LoRA keys"),
        ("extra", "incomplete LoRA keys"),
        ("f16", "shapes or dtypes"),
        ("bf16", "shapes or dtypes"),
        ("vector-alpha", "shapes or dtypes"),
        ("nan-alpha", "nonfinite LoRA alpha"),
        ("infinite-alpha", "nonfinite LoRA alpha"),
        ("rank-shape", "shapes or dtypes"),
        ("zero-input", "shapes or dtypes"),
    ],
)
def test_discovery_and_loader_share_adapter_contract(
    source, tmp_path, monkeypatch, defect, reason
):
    import sys

    from safetensors import safe_open

    server_spec = importlib.util.spec_from_file_location(
        "contract_server", Path(__file__).parents[2] / "examples/06_moss_image/serve.py"
    )
    server = importlib.util.module_from_spec(server_spec)
    server_spec.loader.exec_module(server)
    monkeypatch.setitem(sys.modules, "dit", dit)
    root, state = source
    path = tmp_path / "generic-adapter.safetensors"
    adapter(path, state, ["layers.0.proj.q.weight"])
    with safe_open(path, "pt", device="cpu") as tensors:
        keys = tensors.keys()
        data = {key: tensors.get_tensor(key) for key in keys}
        meta = tensors.metadata()
    stem = "diffusion_model.layers.0.proj.q"
    if defect == "missing-base":
        meta.pop("base")
    elif defect == "wrong-base":
        meta["base"] = "unapproved-architecture"
    elif defect == "rank":
        meta["rank"] = "3"
    elif defect == "no-rank":
        meta.pop("rank")
    elif defect == "target":
        data = {
            key.replace(".proj.q", ".proj.unknown"): val for key, val in data.items()
        }
    elif defect == "missing-up":
        data.pop(stem + ".lora_up.weight")
    elif defect == "extra":
        data["unrelated.weight"] = torch.zeros(1)
    elif defect in ("f16", "bf16"):
        dtype = torch.float16 if defect == "f16" else torch.bfloat16
        data[stem + ".lora_down.weight"] = data[stem + ".lora_down.weight"].to(dtype)
    elif defect == "vector-alpha":
        data[stem + ".alpha"] = torch.ones(1)
    elif defect in ("nan-alpha", "infinite-alpha"):
        data[stem + ".alpha"] = torch.tensor(
            float("nan") if defect == "nan-alpha" else float("inf")
        )
    elif defect == "rank-shape":
        data[stem + ".lora_up.weight"] = torch.ones(32, 3)
    elif defect == "zero-input":
        data[stem + ".lora_down.weight"] = torch.zeros(2, 0)
    save_file(data, path, metadata=meta)
    if reason is None:
        assert server.inspect_lora_adapter(path) == "standard"
        assert dit.validate_lora_stack([(path, -0.5)], root, state)
    else:
        with pytest.raises(ValueError, match=reason):
            server.inspect_lora_adapter(path)
        with pytest.raises(ValueError, match=reason):
            dit.validate_lora_stack([(path, 1)], root, state)


@pytest.mark.parametrize("defect", ["base-shape", "nan-matrix", "unknown-layer"])
def test_discovery_does_not_claim_base_or_matrix_compatibility(
    source, tmp_path, monkeypatch, defect
):
    import sys

    from safetensors import safe_open

    server_spec = importlib.util.spec_from_file_location(
        "preflight_server",
        Path(__file__).parents[2] / "examples/06_moss_image/serve.py",
    )
    server = importlib.util.module_from_spec(server_spec)
    server_spec.loader.exec_module(server)
    monkeypatch.setitem(sys.modules, "dit", dit)
    root, state = source
    path = tmp_path / "adapter.safetensors"
    adapter(path, state, ["layers.0.proj.q.weight"])
    with safe_open(path, "pt", device="cpu") as tensors:
        keys = tensors.keys()
        data = {key: tensors.get_tensor(key) for key in keys}
        meta = tensors.metadata()
    stem = "diffusion_model.layers.0.proj.q"
    if defect == "base-shape":
        data[stem + ".lora_down.weight"] = torch.ones(2, 33)
    elif defect == "nan-matrix":
        data[stem + ".lora_down.weight"][0, 0] = float("nan")
    else:
        data = {key.replace("layers.0", "layers.999"): val for key, val in data.items()}
    save_file(data, path, metadata=meta)
    assert server.inspect_lora_adapter(path) == "standard"
    with pytest.raises(ValueError):
        dit.validate_lora_stack([(path, 1)], root, state)
