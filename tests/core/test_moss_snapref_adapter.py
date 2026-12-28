"""Synthetic adapter-loader checks, independent of external packs and model weights."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file

spec = importlib.util.spec_from_file_location(
    "public_snapref_dit", Path(__file__).parents[2] / "examples/06_moss_image/dit.py"
)
dit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dit)


def adapter_file(path, dtype=torch.bfloat16):
    tensors = {"lam": torch.ones(1, 2), "role": torch.zeros(8)}
    for side, targets in [
        ("read", dit.SNAPREF_READ_TARGETS),
        ("draw", dit.SNAPREF_DRAW_TARGETS),
    ]:
        for target in targets:
            tensors[f"{side}.layers.0.{target}.A"] = torch.ones(2, 8).to(dtype)
            tensors[f"{side}.layers.0.{target}.B"] = torch.ones(8, 2).to(dtype)
    meta = dict(
        format=dit.SNAPREF_FORMATS[0],
        wiring="TA",
        layers=1,
        rank=2,
        alpha=2,
        dim=8,
        heads=2,
    )
    save_file(tensors, path, metadata={"snapref": json.dumps(meta)})
    return path


def test_bf16_adapter_loads_without_external_assets(tmp_path):
    adapter = dit.load_snapref_adapter(
        adapter_file(tmp_path / "adapter.safetensors"), "cpu"
    )
    assert adapter.rank == 2 and adapter.layers == 1
    assert adapter.read[0]["q"][0].dtype == torch.bfloat16
    assert adapter.lora_scale == 1


def test_integer_adapter_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unquantized"):
        dit.load_snapref_adapter(
            adapter_file(tmp_path / "adapter.safetensors", torch.int16), "cpu"
        )
