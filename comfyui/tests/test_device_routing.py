"""Shared backend routing coverage for independent MOSS requests.

HTTP cases require services and are excluded from guarded offline runs; pure router
cases below exercise fake workers without a listener or accelerator.
"""

import http.client
import json
import sys
import threading
import time
from contextlib import contextmanager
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
        self.lock = threading.Lock()

    def pair(self, positive, negative):
        with self.lock:
            self.calls.append((positive, negative))
        return positive, negative


class FakeWorker:
    def __init__(self, card, *, blocked=False):
        self.card = card
        self.jobs = []
        self.entered = threading.Event()
        self.release = threading.Event()
        if not blocked:
            self.release.set()

    def run(self, job):
        self.jobs.append(job)
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("test worker release timed out")
        return {"device": self.card, "ok": True}

    def close(self, **_kwargs):
        pass


@pytest.fixture(autouse=True)
def never_load_a_real_card_worker(monkeypatch):
    def fail_if_loaded(*_args, **_kwargs):
        pytest.fail("CPU routing tests must not load a real card worker")

    monkeypatch.setattr(serve, "CardProcess", fail_if_loaded)


def make_router(cards):
    router = serve.Router(cards, Path("/unused-model"))
    router.workers.update({card: FakeWorker(card) for card in cards})
    router.paused.clear()
    return router


@contextmanager
def running_server(router, cards, encoder=None):
    encoder = encoder or FakeEncoder()
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        serve.make_handler(router, {"encoder": encoder}, cards, "test-token", None),
    )
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], encoder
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


def start_post(port, payload):
    result = {}

    def request():
        result["response"] = post(port, payload)

    thread = threading.Thread(target=request, daemon=True)
    thread.start()
    return thread, result


def wait_for_encoder_calls(encoder, count):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        with encoder.lock:
            if len(encoder.calls) >= count:
                return
        time.sleep(0.01)
    pytest.fail(
        f"only {len(encoder.calls)} prompt pairs were encoded; expected {count}"
    )


def test_explicit_devices_run_concurrently_and_keep_response_metadata():
    router = make_router((0, 1))
    workers = router.workers
    workers[0] = FakeWorker(0, blocked=True)
    workers[1] = FakeWorker(1, blocked=True)
    with running_server(router, (0, 1)) as (port, _encoder):
        first_thread, first = start_post(
            port, {"prompt": "on zero", "device": 0, "dit_checkpoint": "base"}
        )
        second_thread, second = start_post(port, {"prompt": "on one", "device": 1})
        try:
            assert workers[0].entered.wait(timeout=3)
            assert workers[1].entered.wait(timeout=3)
            # Both workers entered before either is released: routes are exclusive
            # to their requested cards and do not serialize unrelated devices.
            assert router.next == 0
        finally:
            workers[0].release.set()
            workers[1].release.set()
        first_thread.join(timeout=5)
        second_thread.join(timeout=5)
        assert not first_thread.is_alive() and not second_thread.is_alive()

    assert first["response"] == (
        200,
        {"device": 0, "ok": True, "dit_checkpoint": "base"},
    )
    assert second["response"] == (
        200,
        {"device": 1, "ok": True, "dit_checkpoint": "default"},
    )
    assert len(workers[0].jobs) == len(workers[1].jobs) == 1
    assert router.next == 0


def test_same_explicit_device_serializes_and_auto_round_robin_cursor_is_unchanged():
    router = make_router((0, 1))
    worker = router.workers[0] = FakeWorker(0, blocked=True)
    with running_server(router, (0, 1)) as (port, encoder):
        first_thread, first = start_post(port, {"prompt": "first", "device": 0})
        assert worker.entered.wait(timeout=3)
        second_thread, second = start_post(port, {"prompt": "second", "device": 0})
        try:
            wait_for_encoder_calls(encoder, 2)
            time.sleep(0.1)
            assert len(worker.jobs) == 1
            assert router.next == 0
        finally:
            worker.release.set()
        first_thread.join(timeout=5)
        second_thread.join(timeout=5)
        assert not first_thread.is_alive() and not second_thread.is_alive()

        # An explicit route did not consume the auto cursor; omitted and null devices
        # retain the legacy round-robin behavior.
        omitted = post(port, {"prompt": "legacy omitted"})
        null_device = post(port, {"prompt": "legacy null", "device": None})

    assert first["response"][0] == second["response"][0] == 200
    assert [response[1]["device"] for response in (omitted, null_device)] == [0, 1]
    assert [response[1]["dit_checkpoint"] for response in (omitted, null_device)] == [
        "default",
        "default",
    ]
    assert router.next == 0


def test_paused_unknown_and_invalid_devices_are_rejected_before_prompt_encode():
    router = make_router((0,))
    router.paused.add(0)
    with running_server(router, (0,)) as (port, encoder):
        status, body = post(port, {"prompt": "paused", "device": 0})
        assert status == 503 and "paused" in body["error"]
        assert not encoder.calls

        for value in (True, False, "0", "/dev/tenstorrent/0", 0.0, 2):
            status, _body = post(port, {"prompt": "invalid", "device": value})
            assert status == 400
        status, body = post(port, {"prompt": "unconfigured", "device": 1})
        assert status == 400 and "not configured" in body["error"]
        assert not encoder.calls
        assert not router.workers[0].jobs


def test_explicit_wait_returns_503_when_card_is_paused_or_server_stops():
    for stopping in (False, True):
        router = make_router((0, 1))
        worker = router.workers[0] = FakeWorker(0, blocked=True)
        with running_server(router, (0, 1)) as (port, encoder):
            active_thread, active = start_post(port, {"prompt": "active", "device": 0})
            assert worker.entered.wait(timeout=3)
            waiting_thread, waiting = start_post(
                port, {"prompt": "waiting", "device": 0}
            )
            wait_for_encoder_calls(encoder, 2)
            time.sleep(0.1)
            with router.cv:
                if stopping:
                    router.stopping = True
                else:
                    router.paused.add(0)
                router.cv.notify_all()
            waiting_thread.join(timeout=3)
            try:
                assert not waiting_thread.is_alive()
                assert waiting["response"][0] == 503
                assert router.workers[1].jobs == []
            finally:
                worker.release.set()
            active_thread.join(timeout=5)
            assert not active_thread.is_alive()
            assert active["response"][0] == 200
