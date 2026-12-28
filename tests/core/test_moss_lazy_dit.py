"""CPU-only coverage for lazy worker startup and checkpoint selection."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "moss_lazy_serve", Path(__file__).parents[2] / "examples/06_moss_image/serve.py"
)
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


@pytest.mark.parametrize("lazy", [False, True])
def test_worker_startup_and_reuse(monkeypatch, tmp_path, lazy):
    monkeypatch.setattr(serve, "inspect_dit_checkpoint", lambda *a: "standard")
    calls = []
    kohaku = types.SimpleNamespace(device=lambda _: "cpu", synchronize=lambda _: None)

    def load_dit(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    generate = types.SimpleNamespace(
        Image=None,
        kohakutt=kohaku,
        load_dit=load_dit,
        load_vae=lambda *_: "vae",
        sample=None,
        torch=None,
    )
    monkeypatch.setitem(sys.modules, "generate", generate)
    monkeypatch.setattr(serve, "device_bdf", lambda _: "bdf")
    monkeypatch.setattr(serve, "verify_open_card", lambda _: None)
    monkeypatch.setattr(serve, "_run_card_job", lambda *a, **k: {"data": []})
    paths = {"default": tmp_path / "default", "other": tmp_path / "other"}

    class Conn:
        def __init__(self):
            self.jobs = iter(
                [(None, None, None, "other"), (None, None, None, "other"), None]
            )
            self.messages = []

        def send(self, message):
            if message == "ready":
                assert len(calls) == (0 if lazy else 1)
            self.messages.append(message)

        def recv(self):
            return next(self.jobs)

        def close(self):
            pass

    conn = Conn()
    serve.card_main(0, "bdf", tmp_path, paths, conn, lazy_dit=lazy)
    assert [c[1]["checkpoint"] for c in calls] == (
        [paths["other"]] if lazy else [paths["default"], paths["other"]]
    )
    assert conn.messages == ["ready", {"data": []}, {"data": []}]


def test_lazy_first_load_lora_preflights_and_loads_only_stack(tmp_path):
    state = {"dit": None, "checkpoint_identity": None}
    calls = []
    stack = (("adapter", 0.5, tmp_path / "lora"),)
    serve.switch_worker_checkpoint(
        state,
        "other",
        {"other": tmp_path / "base"},
        tmp_path,
        "cpu",
        {},
        synchronize=lambda _: None,
        collect=lambda: None,
        preflight=lambda *a: calls.append("preflight"),
        load_dit=lambda *a, **k: calls.append(k) or object(),
        lora_stack=stack,
    )
    assert calls == [
        "preflight",
        {"checkpoint": tmp_path / "base", "lora_stack": [(tmp_path / "lora", 0.5)]},
    ]


def test_lazy_load_failure_reports_alias(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "inspect_dit_checkpoint", lambda *a: "standard")

    def fail(*args, **kwargs):
        raise RuntimeError("bad weights")

    generate = types.SimpleNamespace(
        Image=None,
        kohakutt=types.SimpleNamespace(
            device=lambda _: "cpu", synchronize=lambda _: None
        ),
        load_dit=fail,
        load_vae=lambda *_: None,
        sample=None,
        torch=None,
    )
    monkeypatch.setitem(sys.modules, "generate", generate)
    monkeypatch.setattr(serve, "device_bdf", lambda _: "bdf")
    monkeypatch.setattr(serve, "verify_open_card", lambda _: None)

    class Conn:
        messages = []

        def send(self, message):
            self.messages.append(message)

        def recv(self):
            return (None, None, None, "default")

        def close(self):
            pass

    conn = Conn()
    serve.card_main(0, "bdf", tmp_path, {"default": tmp_path}, conn, lazy_dit=True)
    assert conn.messages == [
        "ready",
        {"error": "card 0: failed to load DiT checkpoint 'default': bad weights"},
    ]


def test_lazy_resume_forwards_option(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "ensure_idle", lambda card: None)
    calls = []

    class Worker:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def close(self, graceful=False):
            pass

    monkeypatch.setattr(serve, "CardProcess", Worker)
    router = serve.Router(
        [0], tmp_path, dit_checkpoints={"default": tmp_path}, lazy_dit=True
    )
    router.resume(0)
    router.pause(0)
    router.resume(0)
    assert len(calls) == 2
    assert all(call[1] == {"lazy_dit": True} for call in calls)
