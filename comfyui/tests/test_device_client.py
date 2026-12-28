"""Shared CPU-only explicit card routing client contracts (no transport)."""

import base64
import io
import os
import sys
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kohaku_tt")
)
import kohaku_tt_client as client


def _png_bytes(color=(20, 40, 60), size=(2, 2)):
    image = Image.new("RGB", size, color)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _wire_response(device=0, checkpoint="default", color=(20, 40, 60), size=(2, 2)):
    return {
        "device": device,
        "dit_checkpoint": checkpoint,
        "elapsed_s": 0.25,
        "created": 123,
        "data": [
            {"seed": 9, "b64_json": base64.b64encode(_png_bytes(color, size)).decode()}
        ],
    }


class DeviceClientTests(unittest.TestCase):
    def test_legacy_call_omits_device_and_explicit_card_is_forwarded(self):
        with mock.patch.object(
            client, "request_json", return_value=_wire_response()
        ) as request:
            # Existing positional arguments and calls without device remain compatible.
            client.generate(
                "http://127.0.0.1:8003", "legacy", "", 256, 256, 28, 9, 1, 3.0
            )
        self.assertNotIn("device", request.call_args.args[2])

        with mock.patch.object(
            client, "request_json", return_value=_wire_response(device=1)
        ) as request:
            result = client.generate(
                "http://127.0.0.1:8003",
                "targeted",
                width=256,
                height=256,
                seed=9,
                device=1,
            )
        self.assertEqual(request.call_args.args[2]["device"], 1)
        self.assertEqual(result["device"], 1)

    def test_auto_selection_is_omitted_and_explicit_card_validation_is_local(self):
        auto_payload = client.prepare_generate_payload(
            "auto", width=256, height=256, device=None
        )
        self.assertNotIn("device", auto_payload)
        with (
            mock.patch.object(client, "request_json") as request,
            self.assertRaisesRegex(ValueError, "device must be 0, 1, or None"),
        ):
            client.generate(
                "http://127.0.0.1:8003", "invalid", width=256, height=256, device=2
            )
        request.assert_not_called()

    def test_targeted_request_rejects_wrong_or_missing_response_card(self):
        for reported_device in (1, None):
            with self.subTest(reported_device=reported_device):
                response = _wire_response(device=1)
                if reported_device is None:
                    response.pop("device")
                else:
                    response["device"] = reported_device
                with (
                    mock.patch.object(client, "request_json", return_value=response),
                    self.assertRaisesRegex(
                        client.TTServerError,
                        "requested card 0.*explicit device routing",
                    ),
                ):
                    client.generate(
                        "http://127.0.0.1:8003",
                        "targeted",
                        width=256,
                        height=256,
                        device=0,
                    )


if __name__ == "__main__":
    unittest.main()
