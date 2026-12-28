"""CPU-only security tests for the ComfyUI catalog proxy."""

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "kohaku_tt"
    / "kohaku_tt_dit_checkpoint_proxy.py"
)


# Mirror the extension's module search path when loading this file directly.
sys.path.insert(0, str(MODULE_PATH.parent))


class StubResponse:
    def __init__(self, payload=None, status=200, content_length=None, chunks=None):
        self.status = status
        self.content_length = content_length
        self.content = StubContent(chunks if chunks is not None else [payload or b""])

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None


class StubContent:
    def __init__(self, chunks):
        self.chunks = chunks

    async def iter_chunked(self, _size):
        for chunk in self.chunks:
            yield chunk


class StubSession:
    calls = []
    response = None
    options = None

    def __init__(self, **options):
        type(self).options = options

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def get(self, url, **options):
        type(self).calls.append((url, options))
        return type(self).response


class StubWeb:
    @staticmethod
    def json_response(value, status=200):
        return types.SimpleNamespace(status=status, body=json.dumps(value).encode())


AIOHTTP_STUB = types.ModuleType("aiohttp")
AIOHTTP_STUB.ClientSession = StubSession
AIOHTTP_STUB.ClientTimeout = lambda **kwargs: kwargs
AIOHTTP_STUB.ClientError = OSError
AIOHTTP_STUB.web = StubWeb
spec = importlib.util.spec_from_file_location(
    "kohaku_tt_dit_checkpoint_proxy_test", MODULE_PATH
)
proxy = importlib.util.module_from_spec(spec)
previous_aiohttp = sys.modules.get("aiohttp")
sys.modules["aiohttp"] = AIOHTTP_STUB
try:
    spec.loader.exec_module(proxy)
finally:
    if previous_aiohttp is None:
        sys.modules.pop("aiohttp", None)
    else:
        sys.modules["aiohttp"] = previous_aiohttp


class Query:
    def __init__(self, **values):
        self.values = values

    def getall(self, name, default):
        value = self.values.get(name)
        if value is None:
            return default
        return value if isinstance(value, list) else [value]

    def keys(self):
        return self.values.keys()


class Request:
    def __init__(self, **query):
        self.query = Query(**query)


def test_catalog_url_is_fixed_and_maps_localhost_to_ipv4_loopback():
    assert (
        proxy.catalog_url("http://localhost:8003/")
        == "http://127.0.0.1:8003/v1/dit-checkpoints"
    )
    assert (
        proxy.catalog_url("http://127.0.0.2:8123")
        == "http://127.0.0.2:8123/v1/dit-checkpoints"
    )
    assert (
        proxy.catalog_url("http://[::1]:9000") == "http://[::1]:9000/v1/dit-checkpoints"
    )


@pytest.mark.parametrize(
    "server",
    [
        "https://127.0.0.1:8003",
        "http://example.com:8003",
        "http://127.0.0.1:8003/anything",
        "http://127.0.0.1:8003/?path=/anything",
        "http://127.0.0.1:8003/#fragment",
        "http://user:pass@127.0.0.1:8003",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://[::1%25lo]:8003",
        "http://127.0.0.1:8003\\@example.com",
    ],
)
def test_catalog_url_rejects_remote_or_non_base_urls(server):
    with pytest.raises(ValueError):
        proxy.catalog_url(server)


def test_request_requires_exactly_one_server_value_without_network():
    StubSession.calls.clear()
    response = asyncio.run(proxy.get_dit_checkpoints(Request()))
    assert response.status == 400
    assert not StubSession.calls

    response = asyncio.run(
        proxy.get_dit_checkpoints(
            Request(server=["http://127.0.0.1", "http://127.0.0.2"])
        )
    )
    assert response.status == 400
    assert not StubSession.calls

    response = asyncio.run(
        proxy.get_dit_checkpoints(Request(server="http://127.0.0.1", path="/anything"))
    )
    assert response.status == 400
    assert not StubSession.calls


def test_proxy_uses_only_fixed_get_without_redirects_or_environment_proxy():
    StubSession.calls.clear()
    catalog = {
        "default": "default",
        "checkpoints": ["default", "base"],
        "options": [{"id": "file-deadbeef", "label": "Example checkpoint"}],
    }
    StubSession.response = StubResponse(json.dumps(catalog).encode())
    response = asyncio.run(
        proxy.get_dit_checkpoints(Request(server="http://localhost:8003"))
    )

    assert response.status == 200
    assert json.loads(response.body) == catalog
    assert StubSession.calls == [
        ("http://127.0.0.1:8003/v1/dit-checkpoints", {"allow_redirects": False})
    ]
    assert StubSession.options["trust_env"] is False
    assert StubSession.options["timeout"] == {
        "total": 5,
        "connect": 2,
        "sock_read": 3,
    }


def test_proxy_rejects_redirects_and_oversized_catalogs():
    StubSession.calls.clear()
    StubSession.response = StubResponse(status=302)
    response = asyncio.run(
        proxy.get_dit_checkpoints(Request(server="http://127.0.0.1:8003"))
    )
    assert response.status == 502
    assert len(StubSession.calls) == 1

    StubSession.response = StubResponse(content_length=proxy.MAX_CATALOG_BYTES + 1)
    response = asyncio.run(
        proxy.get_dit_checkpoints(Request(server="http://127.0.0.1:8003"))
    )
    assert response.status == 502

    StubSession.response = StubResponse(chunks=[b"x" * (proxy.MAX_CATALOG_BYTES + 1)])
    response = asyncio.run(
        proxy.get_dit_checkpoints(Request(server="http://127.0.0.1:8003"))
    )
    assert response.status == 502


def test_route_registration_exposes_only_the_read_only_catalog_path():
    class Routes:
        def __init__(self):
            self.registered = {}

        def get(self, path):
            return lambda handler: self.registered.setdefault(path, handler)

    routes = Routes()
    proxy.register_routes(routes)
    assert routes.registered == {
        "/kohaku-tt/dit-checkpoints": proxy.get_dit_checkpoints
    }
