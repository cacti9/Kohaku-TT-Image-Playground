"""Offline administrator preset validation and catalog publication."""

import http.client
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "comfyui/tests"))
from test_dit_checkpoint_server import FakeEncoder, FakeRouter, running_server, serve


def test_presets_validate_against_registered_ids():
    adapters = {"lodestone": Path("/unused")}
    assert serve.parse_lora_presets([], adapters) == {}
    assert serve.parse_lora_presets(["lodestone=8"], adapters) == {"lodestone": 8}
    for specs in [
        ["unknown=8"],
        ["lodestone=0"],
        ["lodestone=101"],
        ["lodestone=-1"],
        ["lodestone=1.0"],
        ["lodestone=true"],
        ["lodestone=8=9"],
        ["lodestone=8", "lodestone=4"],
        ["lodestone"],
    ]:
        with pytest.raises(ValueError, match="invalid --lora-preset"):
            serve.parse_lora_presets(specs, adapters)
    args = serve.build_arg_parser().parse_args(["--lora-preset", "lodestone=8"])
    assert args.lora_preset == ["lodestone=8"]


def test_catalog_publishes_only_bounded_optional_preset(tmp_path):
    router = FakeRouter({})
    router.lora_adapters = {
        "lodestone": tmp_path / "lora_latest.safetensors",
        "legacy": tmp_path / "legacy.safetensors",
    }
    router.lora_bases = {"sft"}
    router.lora_presets = {"lodestone": 8, "legacy": True}
    with running_server(router, FakeEncoder(), {}) as port:
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/v1/loras")
        response = conn.getresponse()
        body = json.loads(response.read())
        conn.close()
    assert response.status == 200
    assert body["adapters"] == ["lodestone", "legacy"]
    assert body["options"] == [
        {
            "id": "lodestone",
            "label": "lora_latest.safetensors",
            "acceleration_steps": 8,
        },
        {"id": "legacy", "label": "legacy.safetensors"},
    ]
