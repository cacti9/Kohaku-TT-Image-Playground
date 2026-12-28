"""Synthetic offline checkpoint lifecycle regressions.

No sockets, processes or hardware.
"""

import base64
import importlib.util
import io
import json
import signal
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

HERE = Path(__file__).parents[2] / "examples/06_moss_image"
spec = importlib.util.spec_from_file_location(
    "checkpoint_lifecycle_server", HERE / "serve.py"
)
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("dit", HERE / "dit.py")
    dit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dit)
    monkeypatch.setitem(sys.modules, "dit", dit)
    config = dict(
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
    (root / "transformer" / "config.json").write_text(json.dumps(config))
    model = dit.MossDiT(**config)
    state = {k: v.detach().bfloat16() for k, v in model.state_dict().items()}
    path = tmp_path / "good.safetensors"
    save_file(state, path)
    return root, path, state


def test_real_schema_discovery_and_plain_preflight(checkpoint, tmp_path):
    root, good, weights = checkpoint
    bad = tmp_path / "adapter.safetensors"
    save_file({"adapter.weight": torch.ones(2, 2)}, bad)
    paths, _ = serve.build_dit_checkpoint_catalog({}, [tmp_path], model_root=root)
    assert good in paths.values() and bad not in paths.values()
    resident = object()
    state = {"dit": resident, "checkpoint_identity": Path("/old")}
    events = []
    kwargs = dict(
        synchronize=lambda _: events.append("sync"),
        collect=lambda: events.append("gc"),
        load_dit=lambda *a, **k: events.append("load") or object(),
    )
    for payload in (
        {"unrelated.weight": torch.ones(1)},
        {k: v for k, v in weights.items() if k != "layers.0.norm1.weight"},
        dict(weights, **{"layers.0.norm1.weight": torch.ones(1)}),
    ):
        save_file(payload, bad)
        with pytest.raises(serve.InvalidDiTCheckpoint):
            serve.switch_worker_checkpoint(
                state, "bad", {"bad": bad}, root, None, {}, **kwargs
            )
        assert state["dit"] is resident and not events
    assert serve.switch_worker_checkpoint(
        state, "good", {"good": good}, root, None, {}, **kwargs
    )
    assert events == ["sync", "gc", "sync", "load"]
    assert not serve.switch_worker_checkpoint(
        state, "same", {"same": good}, root, None, {}, **kwargs
    )


def test_native_shards_and_fused_wrapper(checkpoint, tmp_path):
    root, good, weights = checkpoint
    from dit import MossDiT

    config = json.loads((root / "transformer/config.json").read_text())
    model = MossDiT(**config)
    model.load_state_dict(weights)
    for layer in model.layers:
        layer.fuse_qkv()
    fused = tmp_path / "fused.safetensors"
    save_file(
        {
            "model.diffusion_model." + k: v.detach().bfloat16()
            for k, v in model.state_dict().items()
        },
        fused,
    )
    assert serve.inspect_dit_checkpoint(fused, root) == "standard"
    shards = tmp_path / "shards"
    shards.mkdir()
    keys = list(weights)
    save_file(
        {k: weights[k] for k in keys[: len(keys) // 2]}, shards / "one.safetensors"
    )
    save_file(
        {k: weights[k] for k in keys[len(keys) // 2 :]}, shards / "two.safetensors"
    )
    assert serve.inspect_dit_checkpoint(shards, root) == "standard"
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for shard in shards.iterdir():
        (snapshot / shard.name).symlink_to(shard)
    assert serve.inspect_dit_checkpoint(snapshot, root) == "standard"
    save_file({keys[0]: weights[keys[0]]}, shards / "duplicate.safetensors")
    with pytest.raises(ValueError, match="duplicate"):
        serve.inspect_dit_checkpoint(shards, root)


@pytest.mark.parametrize("lazy", [False, True])
def test_worker_survives_invalid_then_good(checkpoint, tmp_path, monkeypatch, lazy):
    root, good, _ = checkpoint
    bad = tmp_path / "bad.safetensors"
    save_file({"vae.weight": torch.ones(1)}, bad)
    loads = []
    generate = types.SimpleNamespace(
        Image=None,
        torch=None,
        sample=None,
        kohakutt=types.SimpleNamespace(
            device=lambda _: "cpu", synchronize=lambda _: None
        ),
        load_vae=lambda *a: object(),
        load_dit=lambda *a, **k: loads.append(k) or object(),
    )
    monkeypatch.setitem(sys.modules, "generate", generate)
    monkeypatch.setattr(serve, "device_bdf", lambda _: "bdf")
    monkeypatch.setattr(serve, "verify_open_card", lambda _: None)
    monkeypatch.setattr(serve, "_run_card_job", lambda *a, **k: {"ok": True})

    class Conn:
        closed = False
        jobs = iter([(None, None, None, "bad"), (None, None, None, "default"), None])
        messages = []

        def recv(self):
            return next(self.jobs)

        def send(self, value):
            self.messages.append(value)

        def close(self):
            self.closed = True

    conn = Conn()
    serve.card_main(0, "bdf", root, {"default": good, "bad": bad}, conn, lazy_dit=lazy)
    assert conn.closed and len(loads) == 1
    assert conn.messages[0] == "ready"
    assert conn.messages[1]["client_error_type"] == "InvalidDiTCheckpoint"
    assert conn.messages[2] == {"ok": True}


def test_router_recoverable_and_close_failure_quarantine(tmp_path, monkeypatch):
    router = serve.Router([0], tmp_path)

    class Worker:
        fail_close = True

        def run(self, job):
            raise serve.InvalidDiTCheckpoint("bad")

        def close(self, graceful=False):
            if self.fail_close:
                raise RuntimeError("still alive")

    worker = Worker()
    router.workers[0] = worker
    router.paused.clear()
    with pytest.raises(serve.InvalidDiTCheckpoint):
        router.dispatch(())
    assert router.workers[0] is worker and not router.paused and not router.busy
    monkeypatch.setattr(serve, "ensure_idle", lambda _: None)
    with pytest.raises(RuntimeError):
        router.pause(0)
    created = []
    monkeypatch.setattr(
        serve, "CardProcess", lambda *a: created.append(True) or Worker()
    )
    with pytest.raises(RuntimeError):
        router.resume(0)
    assert not created and router.workers[0] is worker and router.paused == {0}
    worker.fail_close = False
    router.resume(0)
    assert created and router.workers[0] is not worker and not router.paused


@pytest.mark.parametrize(
    "snapref", [{}, {"strength": 0, "refs": [{}]}, {"refs": [{"weight": 0}]}]
)
def test_inactive_snapref_and_http_checkpoint_400(monkeypatch, tmp_path, snapref):
    class Router:
        lora_bases = {"default"}
        lora_adapters = {"one": tmp_path / "lora"}
        dit_mode = "standard"

        def dispatch_checkpoint(self, job, alias, **kw):
            assert job[2] is None and kw["lora_stack"] == (("one", 1.0),)
            raise serve.InvalidDiTCheckpoint("bad checkpoint")

    encoded = []
    encoder = types.SimpleNamespace(pair=lambda *a: encoded.append(True) or ())
    handler = serve.make_handler(
        Router(), {"encoder": encoder}, [0], "token", None, {"default": tmp_path}
    )
    request = dict(
        prompt="hello",
        size="256x256",
        snapref=snapref,
        lora_stack=[{"id": "one", "strength": 1}],
    )
    obj = object.__new__(handler)
    obj.path = "/v1/images/generations"
    payload = json.dumps(request).encode()
    obj.headers = {"Content-Length": str(len(payload))}
    obj.rfile = io.BytesIO(payload)
    replies = []
    obj.reply = lambda *a: replies.append(a)
    obj.do_POST()
    assert encoded and replies == [(400, {"error": "bad checkpoint"})]


@pytest.mark.parametrize("failure", ["malformed", "metadata", "shape", "backend"])
def test_snapref_worker_error_boundary(tmp_path, checkpoint, failure):
    adapter = tmp_path / "ref.safetensors"
    adapter.write_bytes(b"broken")
    if failure == "metadata":
        meta = dict(
            format="snapref-moss/1",
            wiring="TA",
            layers=1,
            rank=1,
            heads=None,
            dim=32,
            alpha=1,
        )
        save_file({}, adapter, metadata={"snapref": json.dumps(meta)})
    image = io.BytesIO()
    Image.new("RGB", (2, 2)).save(image, format="PNG")
    snapref = {
        "adapter": adapter.name,
        "refs": [{"image_b64": base64.b64encode(image.getvalue()).decode()}],
    }
    dit = sys.modules["dit"]
    prepare = Mock(
        side_effect=(
            RuntimeError("device fault")
            if failure == "backend"
            else ValueError("SnapRef adapter/model shape mismatch")
        )
    )

    def run(job):
        if job[2] is None:
            return {"ok": True}
        return serve.prepare_worker_snapref(
            job[2],
            object(),
            (256, 256),
            "cpu",
            torch.float32,
            tmp_path,
            {},
            load_adapter=(
                dit.load_snapref_adapter
                if failure in ("malformed", "metadata")
                else Mock()
            ),
            load_encoder=Mock(),
            prepare_image=Mock(return_value=(None, None)),
            prepare_snapref=prepare,
        )

    router = serve.Router((0,), tmp_path)
    worker = Mock()
    worker.run.side_effect = run
    router.workers[0] = worker
    router.paused.clear()
    handler = serve.make_handler(router, {"encoder": Mock()}, [0], "token", tmp_path)
    obj = object.__new__(handler)
    obj.path = "/v1/images/generations"
    payload = json.dumps(dict(prompt="test", size="256x256", snapref=snapref)).encode()
    obj.headers = {"Content-Length": str(len(payload))}
    obj.rfile = io.BytesIO(payload)
    obj.reply = Mock()
    obj.log_error = Mock()
    obj.do_POST()
    worker.run.assert_called_once()
    status = obj.reply.call_args.args[0]
    if failure == "backend":
        assert status == 500 and router.health() == {"0": "paused"}
        worker.close.assert_called_once()
    else:
        assert status == 400 and router.health() == {"0": "ready"}
        worker.close.assert_not_called()
        assert router.dispatch((None, None, None)) == {"ok": True}
    assert prepare.called == (failure in ("shape", "backend"))


@pytest.mark.parametrize("replacement", [b"", b"sec", b"secret\nextra", b"secret\n"])
def test_control_token_preserves_modified_or_replaced_file(tmp_path, replacement):
    path = tmp_path / "token"
    with serve.control_token_file(path, "secret"):
        assert path.read_bytes() == b"secret\n"
        if replacement == b"secret\n":
            path.unlink()  # same content, different owner
        path.write_bytes(replacement)
    assert path.read_bytes() == replacement


def test_control_token_short_write_cleans_only_staging(tmp_path, monkeypatch):
    path = tmp_path / "token"
    path.write_bytes(b"other")
    write = serve.os.write
    monkeypatch.setattr(serve.os, "write", lambda fd, data: write(fd, data[:2]))
    with (
        pytest.raises(OSError, match="short control token write"),
        serve.control_token_file(path, "secret"),
    ):
        pytest.fail("partial token published")
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == b"other"


@pytest.mark.parametrize(
    "failure", ["encoder", "second_worker", "bind", "token", "sigterm", "serve"]
)
def test_partial_startup_cleanup_and_readiness(monkeypatch, tmp_path, failure):
    token = tmp_path / "control.token"
    events = []

    class Router:
        def __init__(self, *a, **k):
            pass

        def resume(self, card):
            events.append(("resume", card))
            if failure == "second_worker" and card == 1:
                raise RuntimeError("startup")

        def close(self):
            events.append("workers_closed")

    def encoder(*a):
        events.append("encoder")
        if failure == "encoder":
            raise RuntimeError("encoder")

    class Server:
        def __init__(self, *a):
            events.append("listen")
            assert events[:3] == ["encoder", ("resume", 0), ("resume", 1)]
            if failure == "bind":
                raise RuntimeError("bind")

        def serve_forever(self):
            assert token.exists()
            if failure == "sigterm":
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            raise RuntimeError("serve")

        def server_close(self):
            events.append("server_closed")

    monkeypatch.setattr(serve, "Router", Router)
    monkeypatch.setattr(serve, "PromptEncoder", encoder)
    monkeypatch.setattr(serve, "ThreadingHTTPServer", Server)
    monkeypatch.setattr(serve, "ensure_idle", lambda _: None)
    monkeypatch.setattr(serve, "make_handler", lambda *a: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "serve",
            "--model",
            str(tmp_path),
            "--devices",
            "0,1",
            "--control-file",
            str(token),
        ],
    )
    if failure == "token":
        monkeypatch.setattr(
            serve.os, "fchmod", lambda *a: (_ for _ in ()).throw(OSError("token"))
        )
    previous = signal.getsignal(signal.SIGTERM)
    if failure == "sigterm":
        assert serve.main() == 0
    else:
        with pytest.raises((RuntimeError, OSError)):
            serve.main()
    assert "workers_closed" in events and not token.exists()
    assert signal.getsignal(signal.SIGTERM) == previous
    if failure in ("encoder", "second_worker"):
        assert "listen" not in events
    if failure in ("token", "sigterm", "serve"):
        assert "server_closed" in events


def test_checkpoint_validation_never_reads_tensor_payload(checkpoint, monkeypatch):
    root, good, _ = checkpoint
    import dit
    import safetensors

    original = safetensors.safe_open

    class HeaderOnly:
        def __init__(self, *a, **k):
            self.source = original(*a, **k)

        def __enter__(self):
            self.source.__enter__()
            return self

        def __exit__(self, *a):
            return self.source.__exit__(*a)

        def keys(self):
            return self.source.keys()

        def get_slice(self, key):
            return self.source.get_slice(key)

        def get_tensor(self, key):
            pytest.fail("preflight must not read tensor payload")

    monkeypatch.setattr(safetensors, "safe_open", HeaderOnly)
    monkeypatch.setattr(dit, "safe_open", HeaderOnly)
    assert serve.inspect_dit_checkpoint(good, root) == "standard"


def test_process_handshake_cleanup_and_typed_client_errors(tmp_path, monkeypatch):
    events = []

    class Conn:
        response = "not ready"

        def close(self):
            events.append("pipe_closed")

        def poll(self, timeout):
            return True

        def recv(self):
            return self.response

        def send(self, job):
            pass

    parent, child = Conn(), Conn()

    class Process:
        pid = 123
        alive = True

        def start(self):
            events.append("start")

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.alive = False
            events.append("terminate")

        def join(self, timeout):
            events.append("join")

    process = Process()
    context = types.SimpleNamespace(
        Pipe=lambda: (parent, child), Process=lambda **kw: process
    )
    monkeypatch.setattr(serve.mp, "get_context", lambda mode: context)
    monkeypatch.setattr(serve, "device_bdf", lambda _: "bdf")
    monkeypatch.setattr(serve, "ensure_idle", lambda _: None)
    with pytest.raises(RuntimeError, match="ready"):
        serve.CardProcess(0, tmp_path, {})
    assert "terminate" in events and events.count("pipe_closed") >= 2
    worker = object.__new__(serve.CardProcess)
    worker.card, worker.conn = 0, parent
    parent.response = {
        "client_error": "bad",
        "client_error_type": "InvalidDiTCheckpoint",
    }
    with pytest.raises(serve.InvalidDiTCheckpoint):
        worker.run(())
    parent.response = {"error": "fatal backend failure"}
    with pytest.raises(RuntimeError, match="fatal backend"):
        worker.run(())


def test_shutdown_continues_after_one_worker_close_fails(tmp_path, monkeypatch):
    router = serve.Router([0, 1], tmp_path)
    events = []

    def pause(card):
        events.append(card)
        if card == 0:
            raise OSError("failed close")

    monkeypatch.setattr(router, "pause", pause)
    router.close()
    assert router.stopping and events == [0, 1]
