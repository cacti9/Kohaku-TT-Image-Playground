"""CPU-only contract tests for the ComfyUI-to-playground SnapRef bridge."""

import base64
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kohaku_tt")
)
import kohaku_tt_client as client
import kohaku_tt_nodes as nodes


def _png_bytes(mode="RGB", color=(10, 20, 30)):
    image = Image.new(mode, (2, 2), color)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class SnapRefClientTests(unittest.TestCase):
    def test_generate_adds_top_level_snapref_and_keeps_response_contract(self):
        snapref = {
            "adapter": "snapref_moss_v1_pre1.safetensors",
            "strength": 1.0,
            "fidelity": 0.75,
            "background": "auto",
            "attention": "pytorch",
            "refs": [
                {
                    "image_b64": base64.b64encode(b"synthetic image bytes").decode(),
                    "weight": 1.0,
                }
            ],
        }
        reply_png = _png_bytes()
        response = {
            "data": [{"seed": 17, "b64_json": base64.b64encode(reply_png).decode()}],
            "device": 0,
        }
        with mock.patch.object(
            client, "request_json", return_value=response
        ) as request:
            result = client.generate(
                "http://127.0.0.1:8003",
                "a portrait",
                width=256,
                height=256,
                seed=17,
                snapref=snapref,
            )
        sent = request.call_args.args[2]
        self.assertEqual(sent["snapref"], snapref)
        self.assertEqual(sent["size"], "256x256")
        self.assertEqual(result["images"], [reply_png])
        self.assertEqual(result["seeds"], [17])

    def test_existing_generate_payload_omits_snapref_when_unconnected(self):
        response = {
            "data": [{"seed": 0, "b64_json": base64.b64encode(_png_bytes()).decode()}]
        }
        with mock.patch.object(
            client, "request_json", return_value=response
        ) as request:
            client.generate("http://127.0.0.1:8003", "unchanged", width=256, height=256)
        self.assertNotIn("snapref", request.call_args.args[2])

    def test_client_rejects_paths_bad_regions_and_invalid_masks(self):
        good_image = base64.b64encode(b"image").decode()
        payload = {
            "adapter": "../adapter.safetensors",
            "refs": [{"image_b64": good_image}],
        }
        with self.assertRaisesRegex(ValueError, "not a path"):
            client.validate_snapref(payload)

        payload["adapter"] = "adapter.safetensors"
        payload["refs"][0]["region"] = {"x": 0, "y": 0, "width": 0, "height": 4}
        with self.assertRaisesRegex(ValueError, "must be positive"):
            client.validate_snapref(payload)

        payload["refs"][0].pop("region")
        payload["refs"][0]["mask_b64"] = "not base64!"
        with self.assertRaisesRegex(ValueError, "valid base64"):
            client.validate_snapref(payload)

    def test_client_rejects_mixed_global_and_region_references(self):
        image = base64.b64encode(b"image").decode()
        payload = {
            "adapter": "adapter.safetensors",
            "refs": [
                {
                    "image_b64": image,
                    "region": {"x": 1, "y": 2, "width": 3, "height": 4},
                },
                {"image_b64": image},
            ],
        }
        with self.assertRaisesRegex(ValueError, "cannot be mixed"):
            client.validate_snapref(payload)


class SnapRefNodeTests(unittest.TestCase):
    def test_socket_names_and_stable_widget_order_and_defaults(self):
        simple = nodes.KohakuTTSnapRef.INPUT_TYPES()
        self.assertEqual(
            list(simple["required"]), ["adapter", "reference_1", "strength", "fidelity"]
        )
        self.assertEqual(
            list(simple["optional"]),
            [
                "weight_1",
                "reference_2",
                "weight_2",
                "reference_3",
                "weight_3",
                "reference_4",
                "weight_4",
            ],
        )
        self.assertEqual(simple["required"]["adapter"][1]["default"], "")
        self.assertEqual(simple["required"]["strength"][1]["default"], 1.0)
        self.assertEqual(simple["required"]["fidelity"][1]["default"], 1.0)
        self.assertEqual(simple["optional"]["weight_1"][1]["default"], 1.0)

        self.assertEqual(nodes.SNAPREF_SOCKET, "KOHAKU_TT_SNAPREF")
        self.assertEqual(nodes.KohakuTTSnapRef.RETURN_TYPES, ("KOHAKU_TT_SNAPREF",))
        generate_optional = nodes.KohakuTTGenerate.INPUT_TYPES()["optional"]
        self.assertEqual(generate_optional["snapref"][0], "KOHAKU_TT_SNAPREF")

    def test_generate_node_forwards_optional_socket_without_changing_image_outputs(
        self,
    ):
        png = _png_bytes()
        snapref = {"adapter": "adapter.safetensors", "refs": []}
        response = {
            "images": [png],
            "seeds": [23],
            "device": 0,
            "elapsed_s": 0.1,
            "created": 1,
        }
        with mock.patch.object(
            nodes.client, "generate", return_value=response
        ) as generate:
            result = nodes.KohakuTTGenerate().render(
                "http://127.0.0.1:8003",
                "test",
                256,
                256,
                28,
                3.0,
                23,
                1,
                snapref=snapref,
            )
        self.assertEqual(generate.call_args.kwargs["snapref"], snapref)
        self.assertEqual(result[1], 23)
        self.assertEqual(tuple(result[0].shape), (1, 2, 2, 3))

    def test_filename_selector_needs_only_input_root_and_filters_top_level(self):
        with tempfile.TemporaryDirectory() as input_dir:
            for name in (
                "portrait.webp",
                "detail.PNG",
                "ignored.gif",
                "notes.txt",
            ):
                with open(os.path.join(input_dir, name), "wb") as handle:
                    handle.write(b"synthetic")
            os.mkdir(os.path.join(input_dir, "directory.png"))

            with open(os.path.join(input_dir, "directory.png", "nested.jpg"), "wb"):
                pass
            folder_paths = mock.Mock(spec_set=["get_input_directory"])
            folder_paths.get_input_directory.return_value = input_dir
            with mock.patch.dict(sys.modules, {"folder_paths": folder_paths}):
                options = nodes.KohakuTTSnapRef.INPUT_TYPES()["required"][
                    "reference_1"
                ][0]

        self.assertEqual(options, ["none", "detail.PNG", "portrait.webp"])

    def test_filename_selector_keeps_none_when_input_directory_is_missing(self):
        folder_paths = mock.Mock(spec_set=["get_input_directory"])
        with tempfile.TemporaryDirectory() as root:
            folder_paths.get_input_directory.return_value = os.path.join(root, "absent")
            with mock.patch.dict(sys.modules, {"folder_paths": folder_paths}):
                self.assertEqual(nodes._input_image_names(), ["none"])

    def test_filename_reference_is_local_only_and_preserves_png_alpha(self):
        image = Image.new("RGBA", (2, 2), (10, 20, 30, 90))
        output = io.BytesIO()
        image.save(output, format="PNG")
        raw = output.getvalue()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "reference.png")
            with open(path, "wb") as handle:
                handle.write(raw)
            with mock.patch.object(nodes, "_reference_file_path", return_value=path):
                result = nodes.KohakuTTSnapRef().build(
                    "snapref_moss_v1_pre1.safetensors", "reference.png", 1.0, 1.0
                )
        payload = result[0]
        self.assertNotIn("reference.png", repr(payload))
        decoded = base64.b64decode(payload["refs"][0]["image_b64"])
        self.assertEqual(decoded, raw)
        with Image.open(io.BytesIO(decoded)) as restored:
            self.assertEqual(restored.mode, "RGBA")
            self.assertEqual(restored.getpixel((0, 0))[3], 90)


if __name__ == "__main__":
    unittest.main()
