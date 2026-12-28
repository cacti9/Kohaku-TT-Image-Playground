"""Offline tests for ordinary LoRA allowlisting, routing and residency."""

import base64
import http.client
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "comfyui" / "tests"))
import test_snapref_server
from test_dit_checkpoint_server import FakeEncoder, post, serve


@pytest.fixture
def registered(tmp_path):
    root = tmp_path / "sft"
    root.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    one, two = (
        tmp_path / "adapter-one.safetensors",
        tmp_path / "adapter-two.safetensors",
    )
    one.touch()
    two.touch()
    paths = {"default": base, "sft": root}
    bases, adapters = serve.register_loras(["sft"], [f"one={one}", f"two={two}"], paths)
    return paths, bases, adapters


def test_registration_requires_explicit_nonambiguous_ids_and_base(registered):
    paths, bases, adapters = registered
    assert bases == {"sft"}
    assert set(adapters) == {"one", "two"}
    with pytest.raises(ValueError):
        serve.register_loras(["sft"], [], paths)
    with pytest.raises(ValueError):
        serve.register_loras(["unknown"], [f"one={adapters['one']}"], paths)
    with pytest.raises(ValueError):
        serve.register_loras(
            ["sft"], [f"one={adapters['one']}", f"alias={adapters['one']}"], paths
        )
    with pytest.raises(ValueError):
        serve.register_loras(["sft", "sft"], [f"one={adapters['one']}"], paths)
    assert serve.register_loras([], [], paths) == (frozenset(), {})


def test_residency_preflight_reuse_switch_clear_and_failure(
    registered, tmp_path, monkeypatch
):
    monkeypatch.setattr(serve, "inspect_dit_checkpoint", lambda *a: "standard")
    paths, bases, adapters = registered
    state = {"dit": object(), "checkpoint_identity": paths["default"].resolve()}
    events = []

    def preflight(root, target, stack):
        assert state["dit"] is not None
        events.append(("validate", stack))

    def load(root, device, **kwargs):
        assert state["dit"] is None
        events.append(("load", kwargs))
        return object()

    def switch(stack, check=preflight):
        return serve.switch_worker_checkpoint(
            state,
            "sft",
            paths,
            tmp_path,
            "cpu",
            {},
            synchronize=lambda _: None,
            collect=lambda: None,
            load_dit=load,
            lora_stack=stack,
            preflight=check,
        )

    first = (("one", 1.0, adapters["one"]), ("two", 0.5, adapters["two"]))
    assert switch(first)
    assert events[-1][1]["lora_stack"] == [
        (adapters["one"], 1.0),
        (adapters["two"], 0.5),
    ]
    resident = state["dit"]
    assert not switch(first) and state["dit"] is resident
    changed = (("one", 0.5, adapters["one"]), ("two", 0.5, adapters["two"]))

    def bad(*args):
        raise ValueError("private internal detail")

    with pytest.raises(serve.InvalidLoRA, match="see server log"):
        switch(changed, bad)
    assert state["dit"] is resident
    assert switch(changed) and state["dit"] is not resident
    assert switch(())
    assert "lora_stack" not in events[-1][1]
    assert state["checkpoint_identity"] == paths["sft"].resolve()
    assert not switch(())


def test_preflight_core_with_synthetic_headers(tmp_path):
    pytest.importorskip("safetensors")
    import dit
    import torch
    from safetensors.torch import save_file

    cfg = dict(
        dim=32,
        ffn_dim=64,
        num_heads=4,
        num_layers=2,
        text_dim=48,
        freq_dim=16,
        latent_channels=8,
        rope_base=10000.0,
    )
    root = tmp_path / "root"
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "config.json").write_text(json.dumps(cfg))
    model = dit.MossDiT(**cfg)
    state = {
        key: value.detach().bfloat16() for key, value in model.state_dict().items()
    }
    shard_dir = tmp_path / "sft"
    shard_dir.mkdir()
    save_file(state, shard_dir / "weights.safetensors")
    path = tmp_path / "lora.safetensors"
    stem = "diffusion_model.layers.0.proj.q"
    save_file(
        {
            stem + ".alpha": torch.tensor(2.0),
            stem + ".lora_down.weight": torch.ones((2, 32)),
            stem + ".lora_up.weight": torch.ones((32, 2)),
        },
        path,
        metadata={"base": "OpenMOSS-Team/MOSS-Image-SFT", "rank": "2"},
    )
    serve.preflight_lora_checkpoint(root, shard_dir, (("one", 1.0, path),))
    fused = {}
    for name, value in state.items():
        if name.endswith(".proj.q.weight"):
            prefix = name.removesuffix("q.weight")
            fused[prefix + "qkv.weight"] = torch.cat(
                [state[prefix + p + ".weight"] for p in "qkv"]
            )
        elif not name.endswith((".proj.k.weight", ".proj.v.weight")):
            fused[name] = value
    single = tmp_path / "base.safetensors"
    save_file({"model.diffusion_model." + k: v for k, v in fused.items()}, single)
    assert serve.register_loras(["single"], [f"one={path}"], {"single": single})[0] == {
        "single"
    }
    serve.preflight_lora_checkpoint(root, single, (("one", 1.0, path),))
    save_file(
        {"model.diffusion_model." + k: v.half() for k, v in fused.items()}, single
    )
    serve.preflight_lora_checkpoint(root, single, (("one", 1.0, path),))
    del fused["layers.0.norm1.weight"]
    save_file({"model.diffusion_model." + k: v for k, v in fused.items()}, single)
    resident_state = {"dit": object(), "checkpoint_identity": Path("/old")}
    resident = resident_state["dit"]
    with pytest.raises(serve.InvalidLoRA):
        serve.switch_worker_checkpoint(
            resident_state,
            "single",
            {"single": single},
            root,
            "cpu",
            {},
            synchronize=lambda _: None,
            collect=lambda: None,
            load_dit=lambda *a, **k: pytest.fail("must not load"),
            lora_stack=(("one", 1.0, path),),
        )
    assert resident_state["dit"] is resident
    save_file(
        {
            stem + ".alpha": torch.tensor(float("nan")),
            stem + ".lora_down.weight": torch.ones((2, 32)),
            stem + ".lora_up.weight": torch.ones((32, 2)),
        },
        path,
        metadata={"base": "OpenMOSS-Team/MOSS-Image-SFT", "rank": "2"},
    )
    state = {"dit": object(), "checkpoint_identity": Path("/old")}
    resident = state["dit"]
    with pytest.raises(serve.InvalidLoRA):
        serve.switch_worker_checkpoint(
            state,
            "sft",
            {"sft": shard_dir},
            root,
            "cpu",
            {},
            synchronize=lambda _: None,
            collect=lambda: None,
            load_dit=lambda *a, **k: pytest.fail("must not load"),
            lora_stack=(("one", 1.0, path),),
        )
    assert state["dit"] is resident


def test_two_cards_independent_and_result_reports_stack(registered, tmp_path):
    paths, bases, adapters = registered
    router = serve.Router(
        (0, 1),
        tmp_path,
        dit_checkpoints=paths,
        lora_bases=bases,
        lora_adapters=adapters,
    )

    class Worker:
        def __init__(self):
            self.jobs = []

        def run(self, job):
            self.jobs.append(job)
            return {"ok": True}

    a, b = Worker(), Worker()
    router.workers = {0: a, 1: b}
    router.paused.clear()
    job = ((256, 256), (), None)
    stack = (("one", 1.0), ("two", 0.5))
    result = router.dispatch_checkpoint(job, "sft", device=1, lora_stack=stack)
    assert not a.jobs and b.jobs[0][4] == stack
    assert result["lora_stack"] == [
        {"id": "one", "strength": 1.0},
        {"id": "two", "strength": 0.5},
    ]
    assert router.dispatch_checkpoint(job, "default", device=0)["lora_stack"] == []


def test_http_handler_without_socket_catalog_and_rejection(registered):
    """Exercise real HTTP parsing/replies without binding or starting a worker."""
    paths, bases, adapters = registered

    class Router:
        dit_checkpoints = paths
        lora_bases = bases
        lora_adapters = adapters
        lora_labels = {"one": "display-one.safetensors"}
        dit_mode = "standard"

        def __init__(self):
            self.jobs = []

        def dispatch_checkpoint(self, job, alias, **kwargs):
            self.jobs.append((job, alias, kwargs))
            return {"ok": True}

    class MemorySocket:
        def __init__(self, raw):
            self.raw, self.response = raw, bytearray()

        def makefile(self, *args):
            return io.BytesIO(self.raw)

        def sendall(self, data):
            self.response.extend(data)

    router, encoder = Router(), FakeEncoder()
    handler = serve.make_handler(
        router, {"encoder": encoder}, (0,), "unused", None, paths
    )

    def request(method, path, payload=None):
        body = b"" if payload is None else json.dumps(payload).encode()
        raw = (
            f"{method} {path} HTTP/1.0\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode() + body
        connection = MemorySocket(raw)
        handler(connection, ("127.0.0.1", 1), None)
        headers, reply = bytes(connection.response).split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), json.loads(reply), reply

    status, catalog, raw = request("GET", "/v1/loras")
    assert status == 200
    assert catalog["options"] == [
        {"id": "one", "label": "display-one.safetensors"},
        {"id": "two", "label": "adapter-two.safetensors"},
    ]
    assert str(adapters["two"]).encode() not in raw
    for bad in (
        {"dit_checkpoint": "default", "lora_stack": [{"id": "one", "strength": 1}]},
        {"dit_checkpoint": "sft", "lora_stack": [{"id": "../one", "strength": 1}]},
        {"dit_checkpoint": "sft", "lora_stack": [{"id": "one", "strength": True}]},
        {"dit_checkpoint": "unknown"},
    ):
        assert (
            request("POST", "/v1/images/generations", {"prompt": "test", **bad})[0]
            == 400
        )
    assert not encoder.calls and not router.jobs
    assert (
        request(
            "POST",
            "/v1/images/generations",
            {
                "prompt": "test",
                "dit_checkpoint": "sft",
                "lora_stack": [{"id": "two", "strength": -0.5}],
            },
        )[0]
        == 200
    )
    assert router.jobs[0][2]["lora_stack"] == (("two", -0.5),)


def test_http_catalog_and_rejection_before_encoding(registered, tmp_path, monkeypatch):
    paths, bases, adapters = registered

    class Router:
        dit_checkpoints = paths
        lora_bases = bases
        lora_adapters = adapters
        dit_mode = "standard"

        def __init__(self):
            self.jobs = []

        def health(self):
            return {"0": "ready"}

        def dispatch_checkpoint(self, job, alias, **kw):
            self.jobs.append((job, alias, kw))
            return {"ok": True}

    router, encoder = Router(), FakeEncoder()
    router.lora_labels = {"one": "display-one.safetensors"}
    monkeypatch.setattr(test_snapref_server, "FakeEncoder", lambda: encoder)
    adapter = tmp_path / "reference.safetensors"
    adapter.touch()
    image = base64.b64encode(test_snapref_server.png_bytes()).decode("ascii")
    with test_snapref_server.running_server(router, adapter_dir=tmp_path) as port:
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/v1/loras")
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200
        assert json.loads(body)["adapters"] == ["one", "two"]
        assert json.loads(body)["options"] == [
            {"id": "one", "label": "display-one.safetensors"},
            {"id": "two", "label": "adapter-two.safetensors"},
        ]
        assert str(adapters["one"]).encode() not in body
        conn.close()
        invalid = [
            {"dit_checkpoint": "default", "lora_stack": [{"id": "one", "strength": 1}]},
            {"dit_checkpoint": "sft", "lora_stack": [{"id": "../one", "strength": 1}]},
            {
                "dit_checkpoint": "sft",
                "lora_stack": [{"id": "one", "strength": 1, "path": "/tmp/x"}],
            },
            {"dit_checkpoint": "sft", "lora_stack": [{"id": "one", "strength": True}]},
            {"dit_checkpoint": "sft", "lora_stack": [{"id": "one", "strength": 5}]},
            {"dit_checkpoint": "sft", "lora_stack": [{"id": "one", "strength": 1}] * 2},
            {"dit_checkpoint": "unknown", "lora_stack": [{"id": "one", "strength": 1}]},
        ]
        for body in invalid:
            assert post(port, {"prompt": "test", **body})[0] == 400
        request = {
            "prompt": "test",
            "dit_checkpoint": "sft",
            "lora_stack": [{"id": "one", "strength": 1}],
        }
        active = {"adapter": adapter.name, "refs": [{"image_b64": image}]}
        status, reply = post(port, {**request, "snapref": active})
        assert status == 400
        assert "cannot be combined with SnapRef" in reply["error"]
        assert not encoder.calls and not router.jobs
        assert (
            post(
                port,
                {
                    "prompt": "test",
                    "dit_checkpoint": "sft",
                    "lora_stack": [
                        {"id": "one", "strength": 1},
                        {"id": "two", "strength": -0.5},
                    ],
                },
            )[0]
            == 200
        )
        assert post(port, {**request, "snapref": {}})[0] == 200
    assert router.jobs[0][2]["lora_stack"] == (("one", 1.0), ("two", -0.5))
    assert router.jobs[1][0][2] is None
    assert router.jobs[1][2]["lora_stack"] == (("one", 1.0),)
