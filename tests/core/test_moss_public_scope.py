"""CPU checks for explicit-only, unquantized public configuration."""

import importlib.util
import struct
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file

path = Path(__file__).parents[2] / "examples/06_moss_image/serve.py"
spec = importlib.util.spec_from_file_location("moss_public_scope_server", path)
serve = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = serve
spec.loader.exec_module(serve)


def test_explicit_only_defaults_and_no_adapters(tmp_path):
    args = serve.build_arg_parser().parse_args([])
    before = vars(args).copy()
    serve.apply_shared_model_defaults(args, home=tmp_path)
    assert vars(args) == before
    assert serve.configure_lora_defaults(args, {}, []) == (frozenset(), {})
    with pytest.raises(SystemExit):
        serve.build_arg_parser().parse_args(["--dit-mode", "unsupported"])


def test_unquantized_catalog_and_quantized_rejection(tmp_path):
    model = tmp_path / "model.safetensors"
    save_file({"test.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, model)
    assert serve.inspect_tensor_file(model) == "standard"
    save_file({"test.weight": torch.zeros(2, 2, dtype=torch.int16)}, model)
    # The catalog must not advertise unsupported integer payloads as BF16.
    with pytest.raises(ValueError, match="unquantized"):
        serve.inspect_tensor_file(model)


def test_bounded_header_is_rejected_before_tensor_loading(tmp_path):
    model = tmp_path / "model.safetensors"
    model.write_bytes(struct.pack("<Q", serve.DIT_HEADER_MAX_BYTES + 1))
    with pytest.raises(ValueError, match="header"):
        serve.inspect_tensor_file(model)
