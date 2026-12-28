"""Exact public nodes and synthetic workflows; no other custom nodes/runtime."""

import asyncio
import base64
import importlib.util
import inspect
import io
import json
import re
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "kohaku_tt"
sys.path.insert(0, str(ROOT))
import kohaku_tt_client as client  # noqa: E402
import kohaku_tt_nodes as nodes  # noqa: E402


def render_inputs(device="auto", seed=10, **extra):
    return dict(
        server="http://127.0.0.1:8003",
        prompt="synthetic portrait",
        width=256,
        height=256,
        steps=2,
        guidance_scale=1.0,
        seed=seed,
        batch=1,
        negative_prompt="",
        device=device,
        **extra,
    )


async def execute_workflow(graph):
    """Small schema/link runner, not real ComfyUI/browser validation."""
    tasks = {}

    async def execute(node_id):
        entry = graph[node_id]
        cls = nodes.NODE_CLASS_MAPPINGS[entry["class_type"]]
        schema = cls.INPUT_TYPES()
        values = dict(entry["inputs"])
        assert set(schema["required"]) <= values.keys()
        assert values.keys() <= (
            schema["required"].keys() | schema.get("optional", {}).keys()
        )
        for name, value in list(values.items()):
            if isinstance(value, list):
                source_id, slot = value
                source = nodes.NODE_CLASS_MAPPINGS[graph[source_id]["class_type"]]
                expected = (schema.get("optional", {}) | schema["required"])[name][0]
                assert source.RETURN_TYPES[slot] == expected
                values[name] = (await task(source_id))[slot]
        method = getattr(cls(), cls.FUNCTION)
        return (
            await method(**values)
            if inspect.iscoroutinefunction(method)
            else method(**values)
        )

    def task(node_id):
        if node_id not in tasks:
            tasks[node_id] = asyncio.create_task(execute(node_id))
        return tasks[node_id]

    return dict(zip(graph, await asyncio.gather(*(task(key) for key in graph))))


class TwoNodeScopeTests(unittest.TestCase):
    def test_package_exports_exactly_two_node_types_and_no_hidden_classes(self):
        # Import the real entry without installing ComfyUI or starting its service.
        spec = importlib.util.spec_from_file_location(
            "t026_public_package", ROOT / "__init__.py"
        )
        package = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"server": types.ModuleType("server")}):
            spec.loader.exec_module(package)
        expected = {
            "KohakuTTGenerate": nodes.KohakuTTGenerate,
            "KohakuTTSnapRef": nodes.KohakuTTSnapRef,
        }
        self.assertEqual(package.NODE_CLASS_MAPPINGS, expected)
        self.assertEqual(
            package.NODE_DISPLAY_NAME_MAPPINGS,
            {
                "KohakuTTGenerate": "Kohaku-TT MOSS Render (p150)",
                "KohakuTTSnapRef": "Kohaku-TT SnapRef (filenames)",
            },
        )
        self.assertEqual(
            {
                name
                for name, cls in vars(nodes).items()
                if inspect.isclass(cls) and cls.__module__ == nodes.__name__
            },
            set(expected),
        )
        self.assertEqual(package.WEB_DIRECTORY, "./web")
        self.assertEqual(
            {p.name for p in (ROOT / "web").glob("*.js")},
            {
                "dit_checkpoint_picker.js",
                "dit_checkpoint_picker_logic.js",
                "lora_picker.js",
                "lora_picker_logic.js",
            },
        )
        for picker in ("dit_checkpoint_picker.js", "lora_picker.js"):
            text = (ROOT / "web" / picker).read_text()
            self.assertEqual(
                set(re.findall(r"KohakuTT\w+", text)), {"KohakuTTGenerate"}
            )

    def test_plain_workflow_uses_no_other_custom_nodes_and_keeps_auto_omission(self):
        graph = {"1": {"class_type": "KohakuTTGenerate", "inputs": render_inputs()}}
        with mock.patch.object(
            client, "request_json", return_value=self.reply(0, 10)
        ) as request:
            result = asyncio.run(execute_workflow(json.loads(json.dumps(graph))))
        self.assertNotIn("device", request.call_args.args[2])
        self.assertNotIn("snapref", request.call_args.args[2])
        self.assertEqual(tuple(result["1"][0].shape), (1, 2, 2, 3))

    @staticmethod
    def reply(device, seed):
        output = io.BytesIO()
        Image.new("RGB", (2, 2), (device * 100, 20, 30)).save(output, format="PNG")
        return {
            "device": device,
            "dit_checkpoint": "base",
            "data": [
                {"seed": seed, "b64_json": base64.b64encode(output.getvalue()).decode()}
            ],
        }

    def test_independent_dual_render_with_filename_snapref_and_lora_workflow(self):
        # Only our two types appear. One branch uses filename SnapRef, the other LoRA.
        graph = {
            "ref": {
                "class_type": "KohakuTTSnapRef",
                "inputs": dict(
                    adapter="synthetic.safetensors",
                    reference_1="reference.png",
                    strength=1.0,
                    fidelity=0.75,
                ),
            },
            "left": {
                "class_type": "KohakuTTGenerate",
                "inputs": render_inputs(
                    "0", 17, dit_checkpoint="base", snapref=["ref", 0]
                ),
            },
            "right": {
                "class_type": "KohakuTTGenerate",
                "inputs": render_inputs(
                    "1", 29, dit_checkpoint="base", lora_stack="style=0.5"
                ),
            },
        }
        barrier = threading.Barrier(2)
        payloads = {}

        def transport(server, path, payload, **kwargs):
            payloads[payload["device"]] = payload
            barrier.wait(
                timeout=5
            )  # Both independent async Render requests must be in flight.
            reply = self.reply(payload["device"], payload["seed"])
            if "lora_stack" in payload:
                reply["lora_stack"] = payload["lora_stack"]
            return reply

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.png"
            Image.new("RGBA", (2, 2), (10, 20, 30, 90)).save(path)
            folder_paths = types.ModuleType("folder_paths")
            folder_paths.get_input_directory = lambda: directory
            folder_paths.filter_files_content_types = lambda files, kinds: files
            folder_paths.get_annotated_filepath = lambda name: str(
                Path(directory) / name
            )
            with (
                mock.patch.dict(sys.modules, {"folder_paths": folder_paths}),
                mock.patch.object(client, "request_json", side_effect=transport),
            ):
                outputs = asyncio.run(execute_workflow(json.loads(json.dumps(graph))))
            self.assertEqual(
                base64.b64decode(payloads[0]["snapref"]["refs"][0]["image_b64"]),
                path.read_bytes(),
            )
        self.assertEqual(set(payloads), {0, 1})
        self.assertNotIn("reference.png", repr(payloads))
        self.assertNotIn("lora_stack", payloads[0])
        self.assertNotIn("snapref", payloads[1])
        self.assertEqual(payloads[1]["lora_stack"], [{"id": "style", "strength": 0.5}])
        for key, device, seed in (("left", 0, 17), ("right", 1, 29)):
            self.assertEqual(outputs[key][1], seed)
            info = json.loads(outputs[key][3])
            self.assertEqual(info["requested_device"], device)
            self.assertEqual(info["device"], device)
            self.assertEqual(info["dit_checkpoint"], "base")
