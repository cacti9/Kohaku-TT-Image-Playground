"""CPU-only coverage for the MOSS server's SnapRef request path."""

import base64
import http.client
import io
import json
import sys
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples" / "06_moss_image")
)
import serve


def png_bytes(mode="RGB", color=None):
    image = Image.new(mode, (2, 2), color or (20, 40, 60))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class FakeEncoder:
    def pair(self, positive, negative):
        return (positive, negative)


class FakeRouter:
    def __init__(self, result=None, error=None):
        self.result, self.error = result or {"ok": True}, error
        self.jobs = []

    def health(self):
        return {"0": "ready"}

    def dispatch(self, job):
        self.jobs.append(job)
        if self.error is not None:
            raise self.error
        return self.result


@contextmanager
def running_server(router, adapter_dir=None):
    state = {"encoder": FakeEncoder()}
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        serve.make_handler(router, state, (0,), "test-token", adapter_dir),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def post(port, path, request, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        body = request if isinstance(request, bytes) else json.dumps(request).encode()
        connection.request(
            "POST",
            path,
            body=body,
            headers=headers or {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_existing_clients_keep_health_and_dispatch_contract():
    router = FakeRouter()
    with running_server(router) as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/health")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read()) == {
            "status": "ok",
            "devices": {"0": "ready"},
        }
        connection.close()

        status, body = post(port, "/v1/images/generations", {"prompt": "old client"})
    assert status == 200 and body == {"ok": True}
    job_args, embeddings, snapref = router.jobs[0]
    assert job_args == ((1024, 1024), 28, 0, 1, 3.0)
    assert embeddings == ("old client", "")
    assert snapref is None


def test_snapref_request_over_32k_is_validated_on_cpu_and_masks_stay_foreground_white(
    tmp_path,
):
    adapter_dir = tmp_path / "adapters"
    adapter_dir.mkdir()
    (adapter_dir / "ref.safetensors").touch()
    image = base64.b64encode(png_bytes("RGBA", (20, 40, 60, 90))).decode("ascii")
    mask = base64.b64encode(png_bytes("L", 255)).decode("ascii")
    request = {
        "prompt": "reference test",
        "size": "256x256",
        "extra_ignored_field": "x" * 40_000,
        "snapref": {
            "adapter": "ref.safetensors",
            "refs": [{"image_b64": image, "mask_b64": mask, "weight": 0.75}],
        },
    }
    router = FakeRouter()
    with running_server(router, adapter_dir) as port:
        status, _ = post(port, "/v1/images/generations", request)
    assert status == 200
    snapref = router.jobs[0][2]
    assert snapref["pictures"][0]["image"].mode == "RGBA"
    assert snapref["pictures"][0]["image"].getpixel((0, 0))[3] == 90
    assert snapref["pictures"][0]["mask"].mode == "L"
    assert snapref["pictures"][0]["mask"].getpixel((0, 0)) == 255
    assert snapref["canvas"] == (256, 256)


def test_bad_or_disabled_snapref_rejected_before_dispatch(tmp_path):
    encoded = base64.b64encode(png_bytes()).decode("ascii")
    active = {
        "prompt": "test",
        "snapref": {
            "adapter": "a.safetensors",
            "refs": [{"image_b64": encoded}],
        },
    }
    router = FakeRouter()
    with running_server(router) as port:
        status, body = post(port, "/v1/images/generations", active)
    assert status == 400 and "disabled" in body["error"]
    assert not router.jobs

    bad = {"prompt": "test", "snapref": {"unexpected": True}}
    with running_server(router, tmp_path) as port:
        status, _ = post(port, "/v1/images/generations", bad)
    assert status == 400
    assert not router.jobs

    adapter_dir = tmp_path / "allow"
    adapter_dir.mkdir()
    (adapter_dir / "a.safetensors").touch()
    broken_image = {
        "prompt": "test",
        "snapref": {
            "adapter": "a.safetensors",
            "refs": [
                {
                    "image_b64": base64.b64encode(b"not an image").decode("ascii"),
                }
            ],
        },
    }
    with running_server(router, adapter_dir) as port:
        status, body = post(port, "/v1/images/generations", broken_image)
    assert status == 400 and "readable PNG" in body["error"]
    assert not router.jobs


def test_adapter_is_filename_allowlisted_and_trusted_symlink_is_accepted(tmp_path):
    adapter_dir = tmp_path / "adapters"
    adapter_dir.mkdir()
    target = tmp_path / "weights.safetensors"
    target.touch()
    (adapter_dir / "allowed.safetensors").symlink_to(target)
    encoded = base64.b64encode(png_bytes()).decode("ascii")
    request = {"adapter": "allowed.safetensors", "refs": [{"image_b64": encoded}]}
    parsed = serve.snapref_args(request, adapter_dir, (256, 256))
    assert parsed["adapter_path"] == adapter_dir / "allowed.safetensors"

    for name in ("../weights.safetensors", str(target), "missing.safetensors"):
        with pytest.raises(serve.InvalidSnapRef):
            serve.snapref_args({**request, "adapter": name}, adapter_dir, (256, 256))


def test_request_body_size_is_bounded_before_reading():
    too_large = type(
        "Request",
        (),
        {
            "headers": {"Content-Length": str(serve.MAX_REQUEST_BYTES + 1)},
            "rfile": Mock(),
        },
    )()
    with pytest.raises(ValueError, match="request size"):
        serve.read_json_request(too_large)
    too_large.rfile.read.assert_not_called()

    chunked = type(
        "Request",
        (),
        {
            "headers": {"Content-Length": "2", "Transfer-Encoding": "chunked"},
            "rfile": io.BytesIO(b"{}"),
        },
    )()
    with pytest.raises(ValueError, match="transfer-encoded"):
        serve.read_json_request(chunked)


def test_encoder_value_error_is_recoverable_and_device_fault_is_not():
    class Worker:
        def __init__(self, first_error):
            self.first_error, self.calls, self.closed = first_error, 0, False

        def run(self, job):
            self.calls += 1
            if self.first_error is not None:
                error, self.first_error = self.first_error, None
                raise error
            return {"ok": True}

        def close(self):
            self.closed = True

    router = serve.Router((0,), Path("unused"))
    worker = Worker(serve.InvalidSnapRef("bad reference image"))
    router.workers[0] = worker
    router.paused.clear()
    with pytest.raises(serve.InvalidSnapRef, match="bad reference"):
        router.dispatch(None)
    assert router.health() == {"0": "ready"}
    assert router.dispatch(None) == {"ok": True}
    assert worker.calls == 2 and not worker.closed

    router = serve.Router((0,), Path("unused"))
    worker = Worker(RuntimeError("device failure"))
    router.workers[0] = worker
    router.paused.clear()
    with pytest.raises(RuntimeError, match="device failure"):
        router.dispatch(None)
    assert worker.closed
    assert router.health() == {"0": "paused"}


def test_worker_preparation_is_lazy_bounded_and_preserves_foreground_mask(tmp_path):
    adapter = tmp_path / "adapter.safetensors"
    image = serve._picture(png_bytes(), "image")
    mask = serve._picture(png_bytes("L", 255), "mask", mask=True)
    payload = {
        "adapter_path": adapter,
        "pictures": [{"image": image, "mask": mask, "weight": 1.25, "region": None}],
        "background": "keep",
        "strength": 0.8,
        "fidelity": 0.6,
        "canvas": (256, 256),
        "grow": 2.0,
        "feather": 1.0,
        "attention": "model",
    }
    calls = {"adapter": [], "encoder": 0, "image": [], "prepare": []}

    def load_adapter(path, device):
        calls["adapter"].append((path, device))
        return f"adapter:{path.name}"

    def load_encoder(root, device, *, dtype):
        calls["encoder"] += 1
        return "encoder"

    def prepare_image(encoder, rgb, foreground_mask, *, background):
        calls["image"].append(
            (
                rgb.mode,
                foreground_mask.mode,
                foreground_mask.getpixel((0, 0)),
                background,
            )
        )
        return "latent", "cpu-keep"

    def prepare(dit, model, refs, size, **kwargs):
        calls["prepare"].append((dit, model, refs, size, kwargs))
        return "conditioning"

    state = {"adapter_path": None, "adapter": None, "encoder": None}
    assert (
        serve.prepare_worker_snapref(
            None,
            "dit",
            (256, 256),
            "device",
            "dtype",
            tmp_path / "vae",
            state,
            load_adapter=load_adapter,
            prepare_snapref=prepare,
            load_encoder=load_encoder,
            prepare_image=prepare_image,
        )
        is None
    )
    assert calls == {"adapter": [], "encoder": 0, "image": [], "prepare": []}
    result = serve.prepare_worker_snapref(
        payload,
        "dit",
        (256, 256),
        "device",
        "dtype",
        tmp_path / "vae",
        state,
        load_adapter=load_adapter,
        prepare_snapref=prepare,
        load_encoder=load_encoder,
        prepare_image=prepare_image,
    )
    assert result == "conditioning"
    serve.prepare_worker_snapref(
        payload,
        "dit",
        (256, 256),
        "device",
        "dtype",
        tmp_path / "vae",
        state,
        load_adapter=load_adapter,
        prepare_snapref=prepare,
        load_encoder=load_encoder,
        prepare_image=prepare_image,
    )
    assert len(calls["adapter"]) == calls["encoder"] == 1
    assert calls["image"] == [("RGB", "L", 255, "keep")] * 2
    _, _, refs, size, kwargs = calls["prepare"][0]
    assert refs == [
        {"latent": "latent", "keep": "cpu-keep", "weight": 1.25, "region": None}
    ]
    assert size == (256, 256)
    assert kwargs == {
        "strength": 0.8,
        "fidelity": 0.6,
        "canvas": (256, 256),
        "grow": 2.0,
        "feather": 1.0,
        "attention": "model",
    }
    second_payload = {**payload, "adapter_path": tmp_path / "another.safetensors"}
    serve.prepare_worker_snapref(
        second_payload,
        "dit",
        (256, 256),
        "device",
        "dtype",
        tmp_path / "vae",
        state,
        load_adapter=load_adapter,
        prepare_snapref=prepare,
        load_encoder=load_encoder,
        prepare_image=prepare_image,
    )
    assert len(calls["adapter"]) == 2 and calls["encoder"] == 1
    assert state["adapter_path"] == second_payload["adapter_path"]
    assert set(state) == {"adapter_path", "adapter", "encoder"}


def test_encoder_value_error_becomes_a_recoverable_request_rejection(tmp_path):
    payload = {
        "adapter_path": tmp_path / "adapter.safetensors",
        "pictures": [],
        "background": "auto",
        "strength": 1.0,
        "fidelity": 1.0,
        "canvas": (256, 256),
        "grow": 0.0,
        "feather": 0.0,
        "attention": "model",
    }
    state = {"adapter_path": None, "adapter": None, "encoder": "encoder"}
    with pytest.raises(serve.InvalidSnapRef, match="unsupported image"):
        serve.prepare_worker_snapref(
            {
                **payload,
                "pictures": [
                    {
                        "image": Image.new("RGB", (1, 1)),
                        "mask": None,
                        "weight": 1.0,
                        "region": None,
                    }
                ],
            },
            "dit",
            (256, 256),
            "device",
            "dtype",
            tmp_path / "vae",
            state,
            load_adapter=lambda path, device: "adapter",
            prepare_snapref=lambda *args, **kwargs: None,
            load_encoder=lambda *args, **kwargs: None,
            prepare_image=lambda *args, **kwargs: (_ for _ in ()).throw(
                ValueError("unsupported image")
            ),
        )


def test_worker_client_rejection_maps_to_http_400_without_hiding_faults():
    router = FakeRouter(error=serve.InvalidSnapRef("encoder rejected image"))
    with running_server(router) as port:
        status, body = post(port, "/v1/images/generations", {"prompt": "test"})
    assert status == 400 and "encoder rejected" in body["error"]
    assert len(router.jobs) == 1

    router.error = RuntimeError("card failed")
    with running_server(router) as port:
        status, body = post(port, "/v1/images/generations", {"prompt": "test"})
    assert status == 500 and body["error"] == "generation failed; see server log"
