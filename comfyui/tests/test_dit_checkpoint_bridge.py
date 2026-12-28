"""CPU-only contract tests for the optional DiT checkpoint ComfyUI bridge."""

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


class DiTCheckpointClientTests(unittest.TestCase):
    def test_alias_validation_accepts_ascii_names_and_omits_blank_values(self):
        for alias in ("base", "default", "MOSS-v2", "editorial.v1", "x_2"):
            with self.subTest(alias=alias):
                self.assertEqual(client.validate_dit_checkpoint(alias), alias)
        self.assertEqual(client.validate_dit_checkpoint(None), None)
        self.assertEqual(client.validate_dit_checkpoint(""), None)
        self.assertEqual(client.validate_dit_checkpoint(" \t\n"), None)

    def test_alias_validation_rejects_paths_unicode_bad_prefixes_and_overlength(self):
        for alias in (
            "../model",
            "C:\\models\\dit",
            "model/name",
            "moss café",
            "_hidden",
            ".hidden",
            "-invalid",
            "a" * 65,
        ):
            with (
                self.subTest(alias=alias),
                self.assertRaisesRegex(ValueError, "dit_checkpoint"),
            ):
                client.validate_dit_checkpoint(alias)
        with self.assertRaisesRegex(ValueError, "alias string"):
            client.validate_dit_checkpoint(42)

    def test_legacy_generate_call_omits_checkpoint_field(self):
        response = {
            "data": [{"seed": 0, "b64_json": base64.b64encode(_png_bytes()).decode()}]
        }
        with mock.patch.object(
            client, "request_json", return_value=response
        ) as request:
            # Existing calls that do not know about DiT selection remain valid.
            client.generate("http://127.0.0.1:8003", "legacy", width=256, height=256)
        payload = request.call_args.args[2]
        self.assertNotIn("dit_checkpoint", payload)

    def test_generate_forwards_only_a_valid_optional_alias(self):
        response = {
            "dit_checkpoint": "editorial",
            "data": [{"seed": 5, "b64_json": base64.b64encode(_png_bytes()).decode()}],
        }
        with mock.patch.object(
            client, "request_json", return_value=response
        ) as request:
            result = client.generate(
                "http://127.0.0.1:8003",
                "selected",
                width=256,
                height=256,
                dit_checkpoint="editorial",
            )
        self.assertEqual(request.call_args.args[2]["dit_checkpoint"], "editorial")
        self.assertEqual(result["dit_checkpoint"], "editorial")

        with mock.patch.object(
            client, "request_json", return_value=response
        ) as request:
            client.generate(
                "http://127.0.0.1:8003",
                "blank",
                width=256,
                height=256,
                dit_checkpoint="  ",
            )
        self.assertNotIn("dit_checkpoint", request.call_args.args[2])

        with (
            mock.patch.object(client, "request_json") as request,
            self.assertRaisesRegex(ValueError, "ASCII alias"),
        ):
            client.generate(
                "http://127.0.0.1:8003",
                "bad",
                width=256,
                height=256,
                dit_checkpoint="/tmp/model.safetensors",
            )
        request.assert_not_called()

    def test_checkpoint_listing_uses_read_only_endpoint(self):
        listing = {
            "default": "default",
            "checkpoints": ["default", "base", "editorial"],
        }
        with mock.patch.object(client, "request_json", return_value=listing) as request:
            self.assertEqual(client.dit_checkpoints("http://127.0.0.1:8003"), listing)
        request.assert_called_once_with(
            "http://127.0.0.1:8003", "/v1/dit-checkpoints", None, timeout=30
        )


class DiTCheckpointNodeTests(unittest.TestCase):
    def test_generate_input_is_append_only_and_preserves_existing_widgets(self):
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
        self.assertEqual(schema["optional"]["dit_checkpoint"][0], "STRING")
        self.assertEqual(schema["optional"]["dit_checkpoint"][1]["default"], "")

    def test_old_render_call_still_works_and_empty_selection_is_omitted(self):
        response = {
            "images": [_png_bytes()],
            "seeds": [7],
            "device": 1,
            "elapsed_s": 0.25,
            "created": 123,
        }
        with mock.patch.object(
            nodes.client, "generate", return_value=response
        ) as generate:
            output = nodes.KohakuTTGenerate().render(
                "http://127.0.0.1:8003", "legacy", 256, 256, 28, 3.0, 7, 1
            )
        self.assertEqual(generate.call_args.kwargs["dit_checkpoint"], "")
        self.assertEqual(tuple(output[0].shape), (1, 2, 2, 3))
        info = json.loads(output[3])
        self.assertEqual(info["device"], 1)
        self.assertIsNone(info["dit_checkpoint"])

    def test_render_forwards_selection_and_reports_server_echo_in_run_info(self):
        response = {
            "images": [_png_bytes()],
            "seeds": [11],
            "device": 0,
            "elapsed_s": 0.5,
            "created": 124,
            "dit_checkpoint": "editorial",
        }
        with mock.patch.object(
            nodes.client, "generate", return_value=response
        ) as generate:
            output = nodes.KohakuTTGenerate().render(
                "http://127.0.0.1:8003",
                "selected",
                256,
                256,
                28,
                3.0,
                11,
                1,
                dit_checkpoint="editorial",
            )
        self.assertEqual(generate.call_args.kwargs["dit_checkpoint"], "editorial")
        info = json.loads(output[3])
        self.assertEqual(info["device"], 0)
        self.assertEqual(info["dit_checkpoint"], "editorial")


if __name__ == "__main__":
    unittest.main()
