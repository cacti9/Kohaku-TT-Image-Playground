"""CPU-only tests for the ordinary MOSS render node's asynchronous ComfyUI entry point.

The node keeps its original synchronous ``render`` method and schema. ComfyUI 0.49.2
calls ``render_async``, schedules it as a pending task, and can stage another ready
branch while its HTTP request awaits a worker thread. These tests
use mocked transports and no playground server, card, listener, or restart.
"""

import asyncio
import base64
import contextlib
import inspect
import io
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kohaku_tt")
)
import kohaku_tt_client as client
import kohaku_tt_nodes as nodes

SERVER = "http://127.0.0.1:8099"


def _png_bytes(color=(10, 20, 30), size=(2, 2)):
    image = Image.new("RGB", size, color)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _wire_response(
    device=0, seed=10, color=(10, 20, 30), size=(2, 2), checkpoint="default"
):
    return {
        "created": 1,
        "elapsed_s": 0.01,
        "device": device,
        "dit_checkpoint": checkpoint,
        "data": [
            {
                "seed": seed,
                "b64_json": base64.b64encode(_png_bytes(color, size)).decode(),
            }
        ],
    }


def _render_inputs(
    device="auto", seed=10, prompt="ordinary render branch", **overrides
):
    values = {
        "server": SERVER,
        "prompt": prompt,
        "width": 256,
        "height": 256,
        "steps": 2,
        "guidance_scale": 3.0,
        "seed": seed,
        "batch": 1,
        "negative_prompt": "avoid drift",
        "timeout_s": 30,
        "dit_checkpoint": "default",
        "device": device,
    }
    values.update(overrides)
    return values


def _base_args(**overrides):
    values = _render_inputs(**overrides)
    return (
        values["server"],
        values["prompt"],
        values["width"],
        values["height"],
        values["steps"],
        values["guidance_scale"],
        values["seed"],
        values["batch"],
    )


def _comfy_root():
    override = os.environ.get("COMFYUI_0_49_2_ROOT") or os.environ.get("COMFYUI_ROOT")
    if not override:
        return None
    root = Path(override)
    try:
        if (root / "execution.py").is_file() and (
            root / "comfyui_version.py"
        ).is_file():
            return root
    except OSError:
        return None
    return None


@contextlib.contextmanager
def installed_comfy_execution():
    """Import the pinned installed execution engine without changing server state."""
    root = _comfy_root()
    if root is None:
        raise unittest.SkipTest("ComfyUI 0.49.2 source is unavailable")

    saved_argv = sys.argv[:]
    saved_path = sys.path[:]
    device_env = ("CUDA_VISIBLE_DEVICES", "TT_VISIBLE_DEVICES")
    saved_env = {name: os.environ.get(name) for name in device_env}
    # Keep CPU-only guarantees even when this test is launched without shell overrides.
    # Comfy parses --cpu when importing comfy.cli_args; clear both device visibility
    # variables before that import and throughout real execution tests.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TT_VISIBLE_DEVICES"] = ""
    sys.argv = ["comfyui-0.49.2-test", "--cpu"]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    execution = comfy_nodes = original = None
    try:
        import comfyui_version

        if comfyui_version.__version__ != "0.49.2":
            raise unittest.SkipTest(
                f"expected ComfyUI 0.49.2, found {comfyui_version.__version__}"
            )
        import comfy.options

        comfy.options.enable_args_parsing()
        import comfy.cli_args as comfy_cli_args

        if not comfy_cli_args.args.cpu:
            raise AssertionError("ComfyUI did not parse the required --cpu option")
        if any(os.environ.get(name) != "" for name in device_env):
            raise AssertionError(
                "ComfyUI execution test must hide CUDA and Tenstorrent devices"
            )
        import execution
        import nodes as comfy_nodes

        if (
            Path(getattr(execution, "__file__", "")).resolve()
            != (root / "execution.py").resolve()
        ):
            raise unittest.SkipTest(
                "a different ComfyUI execution module is already loaded"
            )
        if not inspect.iscoroutinefunction(getattr(execution, "get_output_data", None)):
            raise unittest.SkipTest(
                "loaded ComfyUI execution does not expose the coroutine scheduler"
            )

        original = comfy_nodes.NODE_CLASS_MAPPINGS.get("KohakuTTGenerate", mock.DEFAULT)
        comfy_nodes.NODE_CLASS_MAPPINGS["KohakuTTGenerate"] = nodes.KohakuTTGenerate
        yield execution, comfy_nodes
    except unittest.SkipTest:
        raise
    except ImportError as exc:
        raise unittest.SkipTest(
            f"ComfyUI 0.49.2 runtime dependencies are unavailable: {exc}"
        ) from exc
    except Exception as exc:
        raise AssertionError(
            f"CPU-only ComfyUI 0.49.2 execution import failed: {exc}"
        ) from exc
    finally:
        if comfy_nodes is not None and original is not None:
            if original is mock.DEFAULT:
                comfy_nodes.NODE_CLASS_MAPPINGS.pop("KohakuTTGenerate", None)
            else:
                comfy_nodes.NODE_CLASS_MAPPINGS["KohakuTTGenerate"] = original
        sys.argv = saved_argv
        sys.path[:] = saved_path
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _comfy_two_branch_prompt():
    return {
        "51": {
            "class_type": "KohakuTTGenerate",
            "inputs": _render_inputs("0", 10, "branch A"),
        },
        "52": {
            "class_type": "KohakuTTGenerate",
            "inputs": _render_inputs("1", 11, "branch B"),
        },
    }, ["51", "52"]


class AsyncRenderContractTests(unittest.TestCase):
    def test_saved_graph_schema_and_sockets_remain_unchanged(self):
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
        self.assertEqual(schema["optional"]["snapref"][0], nodes.SNAPREF_SOCKET)
        self.assertEqual(
            nodes.KohakuTTGenerate.RETURN_TYPES, ("IMAGE", "INT", "STRING", "STRING")
        )
        self.assertEqual(
            nodes.KohakuTTGenerate.RETURN_NAMES, ("images", "seed", "seeds", "run info")
        )
        self.assertEqual(len(nodes.KohakuTTGenerate.OUTPUT_TOOLTIPS), 4)
        self.assertIn("KohakuTTGenerate", nodes.NODE_CLASS_MAPPINGS)

        # The async entry preserves the synchronous compatibility method.
        self.assertEqual(nodes.KohakuTTGenerate.FUNCTION, "render_async")
        self.assertFalse(inspect.iscoroutinefunction(nodes.KohakuTTGenerate.render))
        self.assertTrue(
            inspect.iscoroutinefunction(nodes.KohakuTTGenerate.render_async)
        )

    def test_saved_graph_with_old_positional_call_still_returns_one_legacy_request(
        self,
    ):
        with mock.patch.object(
            nodes.client, "request_json", return_value=_wire_response(device=1)
        ) as request:
            outputs = nodes.KohakuTTGenerate().render(*_base_args())
        self.assertEqual(request.call_count, 1)
        payload = request.call_args.args[2]
        self.assertNotIn("device", payload)
        self.assertEqual(tuple(outputs[0].shape), (1, 2, 2, 3))
        self.assertEqual(outputs[1], 10)
        self.assertEqual(json.loads(outputs[3])["requested_device"], None)
        self.assertEqual(json.loads(outputs[3])["device"], 1)

    def test_async_entry_preserves_keyword_defaults_and_explicit_card(self):
        with mock.patch.object(
            nodes.client, "request_json", return_value=_wire_response(device=1)
        ) as request:
            outputs = asyncio.run(
                nodes.KohakuTTGenerate().render_async(
                    **_render_inputs(device="1", seed=10)
                )
            )
        payload = request.call_args.args[2]
        self.assertEqual(payload["device"], 1)
        self.assertEqual(payload["seed"], 10)
        self.assertEqual(tuple(outputs[0].shape), (1, 2, 2, 3))
        info = json.loads(outputs[3])
        self.assertEqual(info["requested_device"], 1)
        self.assertEqual(info["device"], 1)


class SingleRenderEventLoopTests(unittest.TestCase):
    def test_two_async_invocations_overlap_in_one_event_loop_and_keep_independent_payloads(  # noqa: E501
        self,
    ):
        barrier = threading.Barrier(2)
        payloads = []
        payloads_lock = threading.Lock()

        def fake_request(base_url, path, payload, timeout):
            barrier.wait(timeout=5)
            with payloads_lock:
                payloads.append(dict(payload))
            device = payload["device"]
            if device == 0:
                return _wire_response(
                    device, seed=payload["seed"], color=(255, 0, 0), size=(2, 3)
                )
            return _wire_response(
                device, seed=payload["seed"], color=(0, 0, 255), size=(4, 3)
            )

        async def run():
            node_a = nodes.KohakuTTGenerate()
            node_b = nodes.KohakuTTGenerate()
            return await asyncio.gather(
                node_a.render_async(**_render_inputs("0", 10, "branch A")),
                node_b.render_async(**_render_inputs("1", 11, "branch B")),
            )

        request = mock.Mock(side_effect=fake_request)
        with mock.patch.object(nodes.client, "request_json", request):
            result_a, result_b = asyncio.run(run())

        self.assertFalse(barrier.broken)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(
            sorted((payload["device"], payload["seed"]) for payload in payloads),
            [(0, 10), (1, 11)],
        )
        self.assertEqual(tuple(result_a[0].shape), (1, 3, 2, 3))
        self.assertEqual(tuple(result_b[0].shape), (1, 3, 4, 3))
        self.assertGreater(
            float(result_a[0][0, 0, 0, 0]), float(result_a[0][0, 0, 0, 2])
        )
        self.assertGreater(
            float(result_b[0][0, 0, 0, 2]), float(result_b[0][0, 0, 0, 0])
        )
        self.assertEqual(json.loads(result_a[3])["requested_device"], 0)
        self.assertEqual(json.loads(result_b[3])["requested_device"], 1)

    def test_async_error_propagates_while_the_other_single_render_is_already_in_flight(
        self,
    ):
        barrier = threading.Barrier(2)
        request = mock.Mock()

        def fake_request(base_url, path, payload, timeout):
            barrier.wait(timeout=5)
            if payload["device"] == 0:
                raise client.TTServerError(503, "paused card")
            return _wire_response(payload["device"], seed=payload["seed"])

        request.side_effect = fake_request

        async def run():
            node_a = nodes.KohakuTTGenerate()
            node_b = nodes.KohakuTTGenerate()
            return await asyncio.gather(
                node_a.render_async(**_render_inputs("0", 10, "failing branch")),
                node_b.render_async(**_render_inputs("1", 11, "succeeding branch")),
                return_exceptions=True,
            )

        with mock.patch.object(nodes.client, "request_json", request):
            result_a, result_b = asyncio.run(run())

        self.assertFalse(barrier.broken)
        self.assertEqual(request.call_count, 2)
        self.assertIsInstance(result_a, client.TTServerError)
        self.assertIn("paused card", str(result_a))
        self.assertIsInstance(result_b, tuple)
        self.assertEqual(tuple(result_b[0].shape), (1, 2, 2, 3))


class ActualComfy049ExecutionTests(unittest.TestCase):
    def test_pinned_execution_schedules_two_ordinary_render_nodes_concurrently(self):
        with installed_comfy_execution() as (execution, _comfy_nodes):
            barrier = threading.Barrier(2)
            payloads = []
            payloads_lock = threading.Lock()

            def fake_request(base_url, path, payload, timeout):
                barrier.wait(timeout=5)
                with payloads_lock:
                    payloads.append(dict(payload))
                device = payload["device"]
                color = (255, 0, 0) if device == 0 else (0, 0, 255)
                size = (2, 3) if device == 0 else (4, 3)
                return _wire_response(
                    device, seed=payload["seed"], color=color, size=size
                )

            request = mock.Mock(side_effect=fake_request)
            prompt, output_nodes = _comfy_two_branch_prompt()
            server = mock.Mock()
            server.client_id = "test-client"
            executor = execution.PromptExecutor(
                server=server,
                cache_type=execution.CacheType.NONE,
                cache_args={"ram": 0.0, "ram_inactive": 0.0},
            )
            with mock.patch.object(nodes.client, "request_json", request):
                run = executor.execute(
                    prompt,
                    "two-render-branches",
                    {"client_id": "test-client"},
                    output_nodes,
                )

            self.assertFalse(barrier.broken)
            self.assertTrue(run.success)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(
                sorted((payload["device"], payload["seed"]) for payload in payloads),
                [(0, 10), (1, 11)],
            )
            self.assertEqual(run.pending_async_nodes, {})
            events = [call.args[0] for call in server.send_sync.call_args_list]
            self.assertIn("execution_success", events)
            self.assertNotIn("execution_error", events)

    def test_pinned_execution_propagates_one_render_error_after_both_requests_were_sent(
        self,
    ):
        with installed_comfy_execution() as (execution, _comfy_nodes):
            barrier = threading.Barrier(2)
            requests = []
            requests_lock = threading.Lock()

            def fake_request(base_url, path, payload, timeout):
                barrier.wait(timeout=5)
                with requests_lock:
                    requests.append(dict(payload))
                if payload["device"] == 0:
                    raise client.TTServerError(503, "paused card")
                return _wire_response(payload["device"], seed=payload["seed"])

            request = mock.Mock(side_effect=fake_request)
            prompt, output_nodes = _comfy_two_branch_prompt()
            server = mock.Mock()
            server.client_id = "test-client"
            executor = execution.PromptExecutor(
                server=server,
                cache_type=execution.CacheType.NONE,
                cache_args={"ram": 0.0, "ram_inactive": 0.0},
            )
            with (
                mock.patch.object(nodes.client, "request_json", request),
                mock.patch("logging.exception"),
                mock.patch("logging.error"),
            ):
                run = executor.execute(
                    prompt, "render-error", {"client_id": "test-client"}, output_nodes
                )

            self.assertFalse(barrier.broken)
            self.assertFalse(run.success)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(
                sorted((payload["device"], payload["seed"]) for payload in requests),
                [(0, 10), (1, 11)],
            )
            error_events = [
                call.args[1]
                for call in server.send_sync.call_args_list
                if call.args[0] == "execution_error"
            ]
            self.assertEqual(len(error_events), 1)
            self.assertIn("paused card", error_events[0]["exception_message"])
            self.assertNotIn("dit_checkpoint", error_events[0]["exception_message"])


if __name__ == "__main__":
    unittest.main()
