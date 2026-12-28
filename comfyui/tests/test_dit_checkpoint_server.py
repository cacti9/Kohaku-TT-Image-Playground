"""CPU-only tests for server-side DiT checkpoint aliases and worker lifecycle."""

import gc
import http.client
import json
import sys
import threading
import types
import weakref
from contextlib import contextmanager, nullcontext
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples" / "06_moss_image")
)
import serve


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def pair(self, positive, negative):
        self.calls.append((positive, negative))
        return positive, negative


class FakeRouter:
    def __init__(self, checkpoints, error=None):
        self.dit_checkpoints = checkpoints
        self.error = error
        self.jobs = []

    def health(self):
        return {"0": "ready"}

    def dispatch_checkpoint(self, job, alias):
        self.jobs.append((job, alias))
        if self.error:
            raise self.error
        return {"ok": True, "dit_checkpoint": alias}


@contextmanager
def running_server(router, encoder, checkpoints):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        serve.make_handler(
            router, {"encoder": encoder}, (0,), "test-token", None, checkpoints
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def post(port, payload):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(
            "POST",
            "/v1/images/generations",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_alias_syntax_reserved_names_and_normalized_paths(tmp_path):
    model = tmp_path / "model"
    base = model / "transformer"
    base.mkdir(parents=True)
    startup = tmp_path / "startup.safetensors"
    named = tmp_path / "named.safetensors"
    startup.touch()
    named.touch()

    paths = serve.build_dit_checkpoint_paths(model, startup, [f"style={named}"])
    assert list(paths) == ["default", "base", "style"]
    assert paths["default"] == startup.resolve()
    assert paths["base"] == base.resolve()
    assert paths["style"] == named.resolve()
    same = serve.build_dit_checkpoint_paths(model, base)
    assert serve.checkpoint_path_identity(
        same["default"]
    ) == serve.checkpoint_path_identity(same["base"])

    for name in ("", "_leading", "bad/name", "éclair", "x" * 65, "has space"):
        with pytest.raises(serve.InvalidDiTCheckpoint):
            serve.validate_dit_checkpoint_alias(name)
    for spec in (
        "default=/tmp/override",
        "base=/tmp/override",
        "bad name=/tmp/x",
        "ok=",
        "missing-separator",
    ):
        with pytest.raises(ValueError):
            serve.build_dit_checkpoint_paths(model, specs=[spec])
    with pytest.raises(ValueError, match="duplicate"):
        serve.build_dit_checkpoint_paths(
            model, specs=[f"style={named}", f"style={startup}"]
        )
    assert serve.validate_dit_checkpoint_alias("A._-9") == "A._-9"


def test_alias_catalog_has_only_names_and_unknown_alias_precedes_prompt_encoding(
    tmp_path,
):
    paths = serve.build_dit_checkpoint_paths(
        tmp_path, specs=["artist=/trusted/administrator/path"]
    )
    encoder = FakeEncoder()
    router = FakeRouter(paths)
    with running_server(router, encoder, paths) as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/v1/dit-checkpoints")
        response = connection.getresponse()
        body = response.read()
        assert response.status == 200
        assert json.loads(body) == {
            "default": "default",
            "checkpoints": ["default", "base", "artist"],
            "options": [
                {"id": "default", "label": "Default"},
                {"id": "base", "label": "Base"},
                {"id": "artist", "label": "artist"},
            ],
        }
        assert b"/trusted/administrator/path" not in body
        connection.close()

        status, result = post(
            port, {"prompt": "unknown alias", "dit_checkpoint": "not-configured"}
        )
    assert status == 400 and "unknown DiT checkpoint alias" in result["error"]
    assert not encoder.calls and not router.jobs


def test_omitted_and_blank_alias_resolve_to_startup_default(tmp_path):
    paths = serve.build_dit_checkpoint_paths(
        tmp_path, specs=["alternate=/trusted/model.safetensors"]
    )
    encoder, router = FakeEncoder(), FakeRouter(paths)
    with running_server(router, encoder, paths) as port:
        for request in (
            {"prompt": "omitted"},
            {"prompt": "blank", "dit_checkpoint": "  "},
        ):
            status, result = post(port, request)
            assert status == 200
            assert result["dit_checkpoint"] == "default"
    assert [alias for _, alias in router.jobs] == ["default", "default"]
    assert len(encoder.calls) == 2


def test_router_dispatch_keeps_round_robin_and_returns_selected_alias(tmp_path):
    paths = serve.build_dit_checkpoint_paths(
        tmp_path, specs=["alternate=/trusted/model.safetensors"]
    )

    class Worker:
        def __init__(self, card):
            self.card, self.jobs = card, []

        def run(self, job):
            self.jobs.append(job)
            return {"device": self.card}

    router = serve.Router((0, 1), tmp_path, dit_checkpoints=paths)
    workers = {0: Worker(0), 1: Worker(1)}
    router.workers.update(workers)
    router.paused.clear()

    responses = [
        router.dispatch_checkpoint(((256, 256), (), None), alias)
        for alias in ("default", "alternate", "alternate")
    ]
    assert [response["device"] for response in responses] == [0, 1, 0]
    assert [response["dit_checkpoint"] for response in responses] == [
        "default",
        "alternate",
        "alternate",
    ]
    assert workers[0].jobs[0][-1] == "default"
    assert workers[1].jobs[0][-1] == "alternate"


def test_switch_releases_before_reload_skips_identical_path_and_preserves_compatible_state(  # noqa: E501
    tmp_path, monkeypatch
):
    monkeypatch.setattr(serve, "inspect_dit_checkpoint", lambda *a: "standard")
    old_path, new_path = tmp_path / "old", tmp_path / "new"
    old_path.touch()
    new_path.touch()
    paths = {
        "default": old_path.resolve(),
        "base": new_path.resolve(),
        "same": old_path.resolve(),
    }
    events = []

    class Model:
        def __del__(self):
            events.append("released")

    state = {"dit": Model(), "checkpoint_identity": old_path.resolve()}
    old_ref = weakref.ref(state["dit"])
    snapref_state = {
        "adapter_path": "cached.safetensors",
        "adapter": object(),
        "encoder": object(),
    }
    adapter, encoder = snapref_state["adapter"], snapref_state["encoder"]
    monkeypatch.setattr(serve, "snapref_adapter_compatible", lambda dit, value: True)

    def synchronize(_device):
        events.append("sync")

    def collect():
        events.append("collect")
        gc.collect()

    def load(root, device, *, checkpoint):
        assert old_ref() is None
        events.append("load")
        return Model()

    assert not serve.switch_worker_checkpoint(
        state,
        "same",
        paths,
        tmp_path,
        "cpu",
        snapref_state,
        synchronize=synchronize,
        collect=collect,
        load_dit=load,
    )
    assert events == []
    assert serve.switch_worker_checkpoint(
        state,
        "base",
        paths,
        tmp_path,
        "cpu",
        snapref_state,
        synchronize=synchronize,
        collect=collect,
        load_dit=load,
    )
    assert events.index("released") < events.index("load")
    assert events == ["sync", "released", "collect", "sync", "load"]
    assert snapref_state["adapter"] is adapter and snapref_state["encoder"] is encoder
    assert state["checkpoint_identity"] == new_path.resolve()


def test_switch_clears_incompatible_adapter_and_failed_load_leaves_no_old_model(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(serve, "inspect_dit_checkpoint", lambda *a: "standard")
    old_path, new_path = tmp_path / "old", tmp_path / "new"
    old_path.touch()
    new_path.touch()
    paths = {"default": old_path.resolve(), "new": new_path.resolve()}
    state = {"dit": object(), "checkpoint_identity": old_path.resolve()}
    snapref_state = {
        "adapter_path": "adapter.safetensors",
        "adapter": object(),
        "encoder": object(),
    }
    encoder = snapref_state["encoder"]
    monkeypatch.setattr(serve, "snapref_adapter_compatible", lambda dit, value: False)
    serve.switch_worker_checkpoint(
        state,
        "new",
        paths,
        tmp_path,
        "cpu",
        snapref_state,
        synchronize=lambda _device: None,
        collect=gc.collect,
        load_dit=lambda *args, **kwargs: object(),
    )
    assert snapref_state == {"adapter_path": None, "adapter": None, "encoder": encoder}

    failed_state = {"dit": object(), "checkpoint_identity": old_path.resolve()}
    with pytest.raises(RuntimeError, match="load failure"):
        serve.switch_worker_checkpoint(
            failed_state,
            "new",
            paths,
            tmp_path,
            "cpu",
            {"adapter": None},
            synchronize=lambda _device: None,
            collect=gc.collect,
            load_dit=lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("load failure")
            ),
        )
    assert failed_state == {"dit": None, "checkpoint_identity": None}


def test_previous_job_snapref_context_and_bound_dit_method_are_not_retained(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(serve, "inspect_dit_checkpoint", lambda *a: "standard")

    class Tensor:
        def reshape(self, *_shape):
            return self

        def to(self, _device):
            return self

    class FakeTorch:
        bfloat16 = object()
        uint8 = object()

        @staticmethod
        def frombuffer(*_args, **_kwargs):
            return Tensor()

        @staticmethod
        def no_grad():
            return nullcontext()

    class FakeKohaku:
        @staticmethod
        def numerics():
            return nullcontext()

    class Model:
        def joint(self):
            return None

    class Context:
        pass

    refs = {}

    def prepare(*_args, **_kwargs):
        context = Context()
        refs["context"] = weakref.ref(context)
        return context

    def sample(*args, **kwargs):
        refs["model"] = weakref.ref(args[0])
        refs["bound_method_owner"] = weakref.ref(args[-2].__self__)
        refs["snapref"] = weakref.ref(kwargs["snapref"])
        return []

    dit_module, vae_module = types.ModuleType("dit"), types.ModuleType("vae")
    dit_module.load_snapref_adapter = lambda *_args: None
    dit_module.prepare_snapref = lambda *_args, **_kwargs: None
    vae_module.load_vae_encoder = lambda *_args, **_kwargs: None
    vae_module.prepare_snapref_image = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "dit", dit_module)
    monkeypatch.setitem(sys.modules, "vae", vae_module)
    monkeypatch.setattr(serve, "prepare_worker_snapref", prepare)

    checkpoint = tmp_path / "next"
    checkpoint.touch()
    state = {"dit": Model(), "checkpoint_identity": (tmp_path / "old").resolve()}
    old_ref = weakref.ref(state["dit"])
    job_snapref = {"request": "reference"}
    serve._run_card_job(
        ((256, 256), 1, 0, 0, 3.0),
        (((1,), b"x"), ((1,), b"y")),
        job_snapref,
        state["dit"],
        None,
        tmp_path,
        "cpu",
        0,
        {"adapter_path": None, "adapter": None, "encoder": None},
        Image=None,
        kohakutt=FakeKohaku(),
        sample=sample,
        torch=FakeTorch(),
    )
    assert refs["context"]() is None and refs["snapref"]() is None
    assert refs["bound_method_owner"]() is not None

    def load(*_args, **_kwargs):
        assert refs["context"]() is None and refs["bound_method_owner"]() is None
        assert old_ref() is None
        return Model()

    serve.switch_worker_checkpoint(
        state,
        "next",
        {"next": checkpoint.resolve()},
        tmp_path,
        "cpu",
        {"adapter": None},
        synchronize=lambda _device: None,
        collect=gc.collect,
        load_dit=load,
    )


def test_worker_load_failure_uses_existing_pause_behavior(tmp_path):
    class BrokenWorker:
        closed = False

        def run(self, _job):
            raise RuntimeError("checkpoint load failed")

        def close(self):
            self.closed = True

    router = serve.Router((0,), tmp_path)
    worker = BrokenWorker()
    router.workers[0] = worker
    router.paused.clear()
    with pytest.raises(RuntimeError, match="checkpoint load failed"):
        router.dispatch_checkpoint(((), (), None), "default")
    assert worker.closed and router.health() == {"0": "paused"}


def test_prompt_encoder_lru_cache_still_reuses_embeddings():
    class Encoded:
        shape = (1, 2)

        def bfloat16(self):
            return self

        def contiguous(self):
            return self

        def view(self, _dtype):
            return self

        def numpy(self):
            return self

        def tobytes(self):
            return b"embedding"

    class FakeTorch:
        uint8 = object()

        @staticmethod
        def no_grad():
            return nullcontext()

    calls = []
    encoder = serve.PromptEncoder.__new__(serve.PromptEncoder)
    encoder.torch = FakeTorch()
    encoder.encode = lambda *_args: (calls.append("encode") or [Encoded()])
    encoder.tokenizer, encoder.encoder = "tokenizer", "encoder"
    encoder.lock = threading.Lock()
    serve.PromptEncoder.embedding.cache_clear()
    try:
        assert encoder.pair("cached", "cached")[0] == ((1, 2), b"embedding")
        encoder.pair("cached", "cached")
        assert calls == ["encode"]
    finally:
        serve.PromptEncoder.embedding.cache_clear()
