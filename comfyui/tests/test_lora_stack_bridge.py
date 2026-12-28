"""CPU tests for the single MOSS Render node's manual ordinary LoRA stack."""

import asyncio
import base64
import io
import json
import os
import sys
from unittest import mock

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kohaku_tt"))
import kohaku_tt_client as client
import kohaku_tt_nodes as nodes


def png():
    out = io.BytesIO()
    Image.new("RGB", (2, 2)).save(out, format="PNG")
    return out.getvalue()


STACK = [{"id": "distill", "strength": 1.0}, {"id": "style_2", "strength": -0.5}]


def reply(**overrides):
    data = {
        "device": 1,
        "dit_checkpoint": "sft",
        "lora_stack": STACK,
        "data": [{"seed": 17, "b64_json": base64.b64encode(png()).decode()}],
    }
    data.update(overrides)
    return data


def test_schema_append_only_and_serialized_old_and_new_workflows():
    schema = nodes.KohakuTTGenerate.INPUT_TYPES()
    assert list(schema["required"]) == [
        "server",
        "prompt",
        "width",
        "height",
        "steps",
        "guidance_scale",
        "seed",
        "batch",
        "negative_prompt",
    ]
    assert list(schema["optional"]) == [
        "timeout_s",
        "snapref",
        "dit_checkpoint",
        "device",
        "lora_stack",
    ]
    assert schema["optional"]["lora_stack"][1]["default"] == ""
    old = {
        "class_type": "KohakuTTGenerate",
        "inputs": {
            "server": "http://127.0.0.1:8003",
            "prompt": "old",
            "width": 256,
            "height": 256,
            "steps": 4,
            "guidance_scale": 1.0,
            "seed": 17,
            "batch": 1,
            "dit_checkpoint": "sft",
            "device": "1",
        },
    }
    new = json.loads(json.dumps(old))
    new["inputs"]["lora_stack"] = "distill=1.0\nstyle_2=-0.5"
    for workflow, expected in [(old, None), (new, STACK)]:
        workflow = json.loads(json.dumps(workflow))
        mock_result = {
            "images": [png()],
            "seeds": [17],
            "dit_checkpoint": "sft",
            "device": 1,
            "lora_stack": STACK,
        }
        with mock.patch.object(
            nodes.client, "generate", return_value=mock_result
        ) as generate:
            output = asyncio.run(
                nodes.KohakuTTGenerate().render_async(**workflow["inputs"])
            )
        assert generate.call_args.kwargs.get("lora_stack") == expected
        assert generate.call_args.kwargs["device"] == 1
        info = json.loads(output[3])
        assert ("lora_stack" in info) == (expected is not None)
        if expected is not None:
            assert info["lora_stack"] == expected


def test_serialized_positional_saved_values_keep_previous_device_position():
    # snapref is a socket rather than a widget; the render signature nevertheless
    # receives it in this position. The new widget is appended after device.
    old_values = [
        "http://127.0.0.1:8003",
        "hi",
        256,
        256,
        4,
        1.0,
        17,
        1,
        "",
        900,
        None,
        "sft",
        "1",
    ]
    response = {
        "images": [png()],
        "seeds": [17],
        "dit_checkpoint": "sft",
        "device": 1,
        "lora_stack": STACK,
    }
    for values, expected in (
        (old_values, None),
        (old_values + ["distill=1\nstyle_2=-.5"], STACK),
    ):
        restored = json.loads(json.dumps(values))
        with mock.patch.object(
            nodes.client, "generate", return_value=response
        ) as generate:
            nodes.KohakuTTGenerate().render(*restored)
        assert generate.call_args.kwargs["device"] == 1
        assert generate.call_args.kwargs["dit_checkpoint"] == "sft"
        assert generate.call_args.kwargs.get("lora_stack") == expected


def test_parse_and_payload_order_and_legacy_omission():
    assert client.parse_lora_stack(" \n distill = 1 \n\nstyle_2 = -0.5\n") == STACK
    assert client.parse_lora_stack("") == []
    payload = client.prepare_generate_payload(
        "hi", width=256, height=256, dit_checkpoint="sft", device=1, lora_stack=STACK
    )
    assert (
        payload["lora_stack"] == STACK
        and payload["device"] == 1
        and payload["dit_checkpoint"] == "sft"
    )
    for stack in (None, []):
        assert "lora_stack" not in client.prepare_generate_payload(
            "hi", width=256, height=256, lora_stack=stack
        )


@pytest.mark.parametrize(
    "text",
    [
        "x",
        "x=",
        "x=nan",
        "x=inf",
        "x=4.1",
        "x=1\nx=2",
        "../x=1",
        "x/y=1",
        "x=1=2",
        "\n".join(f"id{i}=1" for i in range(5)),
    ],
)
def test_bad_stack_text_fails_before_request(text):
    with mock.patch.object(nodes.client, "generate") as generate:
        with pytest.raises(ValueError):
            nodes.KohakuTTGenerate().render(
                "http://127.0.0.1:8003", "hi", 256, 256, 4, 1.0, 17, 1, lora_stack=text
            )
        generate.assert_not_called()


def test_snapref_mix_and_direct_client_validation():
    with mock.patch.object(client, "request_json") as request:
        with pytest.raises(ValueError, match="SnapRef"):
            client.generate(
                "http://127.0.0.1:8003",
                "hi",
                width=256,
                height=256,
                snapref={},
                lora_stack=STACK,
            )
        with pytest.raises(ValueError):
            client.generate(
                "http://127.0.0.1:8003",
                "hi",
                width=256,
                height=256,
                lora_stack=[{"id": "x", "strength": True}],
            )
        request.assert_not_called()


def test_client_forwards_and_requires_matching_server_echo():
    with mock.patch.object(client, "request_json", return_value=reply()) as request:
        result = client.generate(
            "http://127.0.0.1:8003",
            "hi",
            width=256,
            height=256,
            steps=4,
            cfg=1,
            dit_checkpoint="sft",
            device=1,
            lora_stack=STACK,
        )
    assert request.call_args.args[2]["lora_stack"] == STACK
    assert result["images"] == [png()]
    responses = [
        reply(lora_stack=None),
        reply(lora_stack=[]),
        reply(lora_stack=list(reversed(STACK))),
        reply(dit_checkpoint="base"),
        reply(lora_stack=[{"id": "distill", "strength": True}]),
    ]
    no_echo = reply()
    del no_echo["lora_stack"]
    responses.append(no_echo)
    for bad in responses:
        with mock.patch.object(client, "request_json", return_value=bad) as request:
            with pytest.raises(client.TTServerError, match="did not confirm"):
                client.generate(
                    "http://127.0.0.1:8003",
                    "hi",
                    width=256,
                    height=256,
                    dit_checkpoint="sft",
                    device=1,
                    lora_stack=STACK,
                )
            request.assert_called_once()


def test_server_rejection_never_falls_back():
    error = client.TTServerError(400, "unknown LoRA ID")
    with mock.patch.object(client, "request_json", side_effect=error) as request:
        with pytest.raises(client.TTServerError, match="unknown LoRA ID"):
            client.generate(
                "http://127.0.0.1:8003",
                "hi",
                width=256,
                height=256,
                dit_checkpoint="sft",
                lora_stack=STACK,
            )
        request.assert_called_once()
