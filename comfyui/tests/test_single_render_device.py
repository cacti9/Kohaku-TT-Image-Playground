"""CPU-only tests for the single render node's optional card selector.

Everything here stays off the cards: the real client request path is exercised against a
mocked transport, so local validation, the wire payload, and the returned-card guard are
all checked without a server.
"""

import base64
import io
import json
import os
import sys
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kohaku_tt")
)
import kohaku_tt_client as client
import kohaku_tt_nodes as nodes


def _png_bytes():
    image = Image.new("RGB", (2, 2), (10, 20, 30))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _wire_response(device=0, checkpoint=None, seeds=(3,)):
    response = {
        "created": 1,
        "elapsed_s": 0.2,
        "data": [
            {"seed": seed, "b64_json": base64.b64encode(_png_bytes()).decode()}
            for seed in seeds
        ],
    }
    if device is not None:
        response["device"] = device
    if checkpoint is not None:
        response["dit_checkpoint"] = checkpoint
    return response


def _render(*args, **kwargs):
    """Queue the render node; return outputs and wire payload from mocked transport."""
    with mock.patch.object(nodes.client, "request_json") as request:
        request.return_value = _wire_response(
            device=kwargs.pop("reported_device", 0),
            checkpoint=kwargs.pop("reported_checkpoint", None),
            seeds=kwargs.pop("seeds", (3,)),
        )
        outputs = nodes.KohakuTTGenerate().render(*args, **kwargs)
    return outputs, request.call_args.args[2]


SERVER = "http://127.0.0.1:8003"
BASE_ARGS = (SERVER, "a lighthouse on a rocky coast at sunset", 256, 256, 28, 3.0, 3, 1)


class SingleRenderSchemaTests(unittest.TestCase):
    def test_card_selector_is_appended_after_the_existing_optional_inputs(self):
        schema = nodes.KohakuTTGenerate.INPUT_TYPES()
        self.assertEqual(
            list(schema["required"]),
            [
                "server",
                "prompt",
                "width",
                "height",
                "steps",
                "guidance_scale",
                "seed",
                "batch",
                "negative_prompt",
            ],
        )
        self.assertEqual(
            list(schema["optional"]),
            ["timeout_s", "snapref", "dit_checkpoint", "device", "lora_stack"],
        )
        selector = schema["optional"]["device"]
        self.assertEqual(selector[0], ["auto", "0", "1"])
        self.assertEqual(selector[1]["default"], "auto")
        self.assertIn("tooltip", selector[1])
        # Earlier inputs keep their type, position, and defaults.
        self.assertEqual(schema["optional"]["timeout_s"][0], "INT")
        self.assertEqual(schema["optional"]["snapref"][0], nodes.SNAPREF_SOCKET)
        self.assertEqual(schema["optional"]["dit_checkpoint"][0], "STRING")
        self.assertEqual(schema["optional"]["dit_checkpoint"][1]["default"], "")


class SingleRenderCardSelectionTests(unittest.TestCase):
    def test_saved_workflow_without_the_widget_keeps_round_robin_unchanged(self):
        # An older graph calls render with exactly the previous arguments.
        outputs, payload = _render(*BASE_ARGS)
        self.assertNotIn("device", payload)
        self.assertEqual(tuple(outputs[0].shape), (1, 2, 2, 3))
        info = json.loads(outputs[3])
        self.assertIsNone(info["requested_device"])
        self.assertEqual(info["device"], 0)

    def test_auto_selection_omits_the_device_field_and_never_rejects_the_answer(self):
        outputs, payload = _render(*BASE_ARGS, device="auto", reported_device=1)
        self.assertNotIn("device", payload)
        info = json.loads(outputs[3])
        self.assertIsNone(info["requested_device"])
        self.assertEqual(info["device"], 1)

        # A stale server that reports no card at all is still accepted for auto.
        outputs, payload = _render(*BASE_ARGS, device="auto", reported_device=None)
        self.assertNotIn("device", payload)
        self.assertIsNone(json.loads(outputs[3])["device"])

    def test_explicit_cards_send_an_int_and_report_requested_and_answered_card(self):
        for selection, card in (("0", 0), ("1", 1)):
            with self.subTest(selection=selection):
                outputs, payload = _render(
                    *BASE_ARGS,
                    device=selection,
                    reported_device=card,
                    reported_checkpoint="editorial",
                )
                self.assertIs(type(payload["device"]), int)
                self.assertEqual(payload["device"], card)
                info = json.loads(outputs[3])
                self.assertEqual(info["requested_device"], card)
                self.assertEqual(info["device"], card)
                self.assertEqual(info["dit_checkpoint"], "editorial")

    def test_explicit_card_keeps_batch_and_other_optional_inputs_intact(self):
        snapref = {
            "adapter": "adapter.safetensors",
            "refs": [
                {"image_b64": base64.b64encode(_png_bytes()).decode(), "weight": 1.0}
            ],
        }
        outputs, payload = _render(
            SERVER,
            "a lighthouse",
            256,
            256,
            28,
            3.0,
            3,
            2,
            negative_prompt="boats",
            timeout_s=120,
            snapref=snapref,
            dit_checkpoint="editorial",
            device="1",
            reported_device=1,
            reported_checkpoint="editorial",
            seeds=(3, 4),
        )
        self.assertEqual(payload["n"], 2)
        self.assertEqual(payload["seed"], 3)
        self.assertEqual(payload["negative_prompt"], "boats")
        self.assertEqual(payload["dit_checkpoint"], "editorial")
        self.assertIn("snapref", payload)
        self.assertEqual(payload["device"], 1)
        self.assertEqual(outputs[1], 3)
        self.assertEqual(outputs[2], "3, 4")
        self.assertEqual(tuple(outputs[0].shape), (2, 2, 2, 3))
        info = json.loads(outputs[3])
        self.assertEqual(info["requested_device"], 1)
        self.assertEqual(info["seeds"], [3, 4])

    def test_invalid_selections_fail_locally_before_any_request(self):
        for selection in (
            "2",
            "-1",
            "10",
            "card0",
            "both",
            "0 1",
            "Auto",
            True,
            2,
            -1,
            0.5,
        ):
            with self.subTest(selection=selection):
                with (
                    mock.patch.object(nodes.client, "request_json") as request,
                    self.assertRaises(ValueError),
                ):
                    nodes.KohakuTTGenerate().render(*BASE_ARGS, device=selection)
                request.assert_not_called()

    def test_explicit_card_mismatch_or_missing_report_is_rejected(self):
        for reported in (1, None, "0"):
            with self.subTest(reported=reported):
                with mock.patch.object(nodes.client, "request_json") as request:
                    request.return_value = _wire_response(device=reported)
                    with self.assertRaisesRegex(
                        client.TTServerError,
                        "requested card 0.*explicit device routing",
                    ):
                        nodes.KohakuTTGenerate().render(*BASE_ARGS, device="0")
                self.assertEqual(request.call_args.args[2]["device"], 0)


if __name__ == "__main__":
    unittest.main()
