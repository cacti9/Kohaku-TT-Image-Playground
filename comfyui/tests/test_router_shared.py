"""Shared routing contracts independent of the removed A/B UI; no sockets/devices."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples" / "06_moss_image")
)
import serve


def router_with_fake_workers(monkeypatch, tmp_path, worker):
    def forbidden(*args, **kwargs):
        pytest.fail("pure routing tests must never create a card worker")

    monkeypatch.setattr(serve, "CardProcess", forbidden)
    router = serve.Router((0, 1), tmp_path)
    router.workers.update({card: worker(card) for card in (0, 1)})
    router.paused.clear()
    return router


def test_independent_explicit_routes_overlap_without_consuming_auto_cursor(
    monkeypatch, tmp_path
):
    barrier = threading.Barrier(2)

    class Worker:
        def __init__(self, card):
            self.card = card

        def run(self, job):
            if job[0] == "overlap":
                barrier.wait(timeout=5)
            return {"device": self.card}

    router = router_with_fake_workers(monkeypatch, tmp_path, Worker)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(router.dispatch_checkpoint, ("overlap", (), None), "base", card)
            for card in (0, 1)
        ]
        responses = [future.result(timeout=6) for future in futures]
    assert responses == [
        {"device": 0, "dit_checkpoint": "base"},
        {"device": 1, "dit_checkpoint": "base"},
    ]
    assert router.next == 0 and not router.busy
    auto = [router.dispatch_checkpoint(("auto", (), None), "default") for _ in range(2)]
    assert [reply["device"] for reply in auto] == [0, 1]
    assert router.next == 0


def test_explicit_routing_rejects_paused_unknown_and_shutdown_without_work(
    monkeypatch, tmp_path
):
    class Worker:
        def __init__(self, card):
            pass

        def run(self, job):
            pytest.fail("unavailable routes must not reach workers")

    router = router_with_fake_workers(monkeypatch, tmp_path, Worker)
    router.paused.add(0)
    with pytest.raises(serve.Unavailable, match="paused"):
        router.dispatch(("job",), device=0)
    with pytest.raises(ValueError, match="not configured"):
        router.dispatch(("job",), device=2)
    router.stopping = True
    with pytest.raises(serve.Unavailable, match="shutting down"):
        router.dispatch(("job",), device=1)
    assert not router.busy
