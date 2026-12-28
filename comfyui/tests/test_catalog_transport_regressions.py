"""Offline catalog-to-picker contracts and mocked render transport."""

import asyncio
import base64
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import types
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

EXTENSION = Path(__file__).resolve().parents[1] / "kohaku_tt"
sys.path.insert(0, str(EXTENSION))
import kohaku_tt_client as client  # noqa: E402
from kohaku_tt_catalog_policy import safe_relative_label  # noqa: E402
from test_dit_checkpoint_proxy import (  # noqa: E402
    AIOHTTP_STUB,
    Request,
    StubResponse,
    StubSession,
    proxy,
)
from test_dit_checkpoint_server import serve  # noqa: E402


def load_lora_proxy():
    spec = importlib.util.spec_from_file_location(
        "t036_lora_proxy", EXTENSION / "kohaku_tt_lora_proxy.py"
    )
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules, {"aiohttp": AIOHTTP_STUB, "kohaku_tt_dit_checkpoint_proxy": proxy}
    ):
        spec.loader.exec_module(module)
    return module


lora_proxy = load_lora_proxy()


def endpoint(router, path, checkpoints=None, options=None):
    handler = object.__new__(
        serve.make_handler(router, {}, (), "unused", None, checkpoints, options)
    )
    handler.path = path
    replies = []
    handler.reply = lambda status, body: replies.append((status, body))
    handler.do_GET()
    assert replies[0][0] == 200
    return replies[0][1]


def proxy_response(module, catalog):
    raw = json.dumps(catalog).encode()
    StubSession.response = StubResponse(
        content_length=len(raw),
        chunks=[raw[i : i + 8192] for i in range(0, len(raw), 8192)],
    )
    StubSession.calls = []
    get = module.get_loras if module is lora_proxy else module.get_dit_checkpoints
    response = asyncio.run(get(Request(server="http://localhost:8003")))
    assert response.status == 200
    assert StubSession.options["trust_env"] is False
    assert StubSession.calls[0][1] == {"allow_redirects": False}
    return json.loads(response.body)


def run_picker(catalog, labels=None):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    logic = EXTENSION / "web/lora_picker_logic.js"
    url = "data:text/javascript;base64," + base64.b64encode(logic.read_bytes()).decode()
    script = """
import assert from 'node:assert/strict';
const {loraCatalog, safeRelativeLabel, appendAdapter} = await import(process.argv[1]);
const input = JSON.parse((await import('node:fs')).readFileSync(0,'utf8'));
const catalog = loraCatalog(input.catalog);
for (const option of input.catalog.options) {
  assert.equal(catalog.labels[option.id], option.label);
  if (option.acceleration_steps) assert.deepEqual(
    catalog.presets[option.id],
    {guidance_scale:1, steps:option.acceleration_steps});
  assert.equal(appendAdapter('',option.id).value, option.id+'=1.0');
}
for (const [label, expected] of input.labels) {
  assert.equal(safeRelativeLabel(label),expected,JSON.stringify(label));
  const parsed = loraCatalog({adapters:['opaque'],bases:[],options:[
    {id:'opaque',label,acceleration_steps:8}]});
  assert.equal(parsed.labels.opaque, expected ? label : 'opaque');
  assert.equal(Boolean(parsed.presets.opaque),expected);
}
"""
    result = subprocess.run(
        [node, "--input-type=module", "-e", script, url],
        input=json.dumps({"catalog": catalog, "labels": labels or []}),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_recursive_multiroot_loras_reach_picker_with_presets(tmp_path, monkeypatch):
    roots = [tmp_path / "one" / "models", tmp_path / "two" / "models"]
    for root in roots:
        (root / "nested").mkdir(parents=True)
        (root / "nested/turbo-8steps.safetensors").write_bytes(b"synthetic")
        (root / "ordinary.safetensors").write_bytes(b"synthetic")
    monkeypatch.setattr(serve, "inspect_lora_adapter", lambda *args: "standard")
    args = serve.build_arg_parser().parse_args(
        [
            "--lora-dir",
            str(roots[0]),
            "--lora-dir",
            str(roots[1]),
            "--lora-base",
            "base",
        ]
    )
    labels = {}
    bases, adapters = serve.configure_lora_defaults(
        args, {"base": tmp_path}, [], labels_out=labels
    )
    router = types.SimpleNamespace(
        lora_adapters=adapters,
        lora_bases=bases,
        lora_labels=labels,
        lora_presets=serve.infer_lora_presets(labels),
    )
    catalog = endpoint(router, "/v1/loras")
    assert len(catalog["options"]) == 4
    assert len(set(labels.values())) == 4
    assert all("models (" in label for label in labels.values())
    assert (
        sum(option.get("acceleration_steps") == 8 for option in catalog["options"]) == 2
    )
    assert all(
        serve.DIT_CHECKPOINT_ALIAS.fullmatch(name) and "/" not in name
        for name in adapters
    )
    forwarded = proxy_response(lora_proxy, catalog)
    assert forwarded["options"] == catalog["options"]
    assert forwarded["bases"] == ["base"]
    assert str(tmp_path) not in json.dumps(forwarded)
    run_picker(forwarded)


def test_relative_display_label_policy_and_hints():
    labels = [
        (s, False)
        for s in [
            "",
            "/secret/x",
            "//secret/x",
            "../x",
            "a/../x",
            "a/./x",
            "a//b",
            "a/",
            "C:/x",
            "a\\b",
            "a\x00b",
            "a\x7fb",
            " x",
            "x ",
            "x" * 181,
        ]
    ]
    labels += [
        (s, True)
        for s in [
            "x",
            "root (1)/nested/turbo-8steps.safetensors",
            "a/日本語.safetensors",
            "😀" * 180,
        ]
    ]
    for label, expected in labels:
        assert bool(safe_relative_label(label)) is expected
        forwarded = lora_proxy.safe_catalog(
            {
                "adapters": ["opaque"],
                "bases": [],
                "options": [{"id": "opaque", "label": label, "acceleration_steps": 8}],
            }
        )
        assert bool(forwarded["options"]) is expected
    # Bounded publication retains hints even if the display label is unusable.
    router = types.SimpleNamespace(
        lora_adapters={"opaque": Path("/unused")},
        lora_labels={"opaque": "/secret/x"},
        lora_presets={"opaque": 8},
    )
    catalog = endpoint(router, "/v1/loras")
    assert catalog["options"] == [
        {"id": "opaque", "label": "opaque", "acceleration_steps": 8}
    ]
    run_picker(proxy_response(lora_proxy, catalog), labels)


@pytest.mark.parametrize("kind", ["dit", "lora"])
def test_maximum_catalogs_and_oversize_replies(kind):
    ids = [f"file-{i:059d}" for i in range(2048)]
    # Worst-case JSON escape expansion: each non-BMP code point uses 12 bytes.
    label = "😀" * 180
    options = [{"id": name, "label": label, "acceleration_steps": 100} for name in ids]
    router = types.SimpleNamespace(
        lora_adapters=dict.fromkeys(ids, Path("/unused")),
        lora_labels=dict.fromkeys(ids, label),
        lora_bases={"base"},
        lora_presets=dict.fromkeys(ids, 100),
    )
    if kind == "dit":
        module = proxy
        catalog = endpoint(router, "/v1/dit-checkpoints", dict.fromkeys(ids), options)
    else:
        module = lora_proxy
        catalog = endpoint(router, "/v1/loras")
    assert 64 * 1024 < len(json.dumps(catalog).encode()) <= proxy.MAX_CATALOG_BYTES
    result = proxy_response(module, catalog)
    assert result["options"] == catalog["options"]
    if kind == "lora":
        run_picker(result)
    else:
        node = shutil.which("node")
        if not node:
            pytest.skip("node is not installed")
        logic = EXTENSION / "web/dit_checkpoint_picker_logic.js"
        url = (
            "data:text/javascript;base64,"
            + base64.b64encode(logic.read_bytes()).decode()
        )
        script = """
import assert from 'node:assert/strict';
const {checkpointOptionLabels} = await import(process.argv[1]);
const catalog = JSON.parse((await import('node:fs')).readFileSync(0,'utf8'));
const labels = checkpointOptionLabels(catalog);
for (const id of catalog.checkpoints) assert.equal(typeof labels[id],'string');
assert.equal(catalog.checkpoints.length,2048);
"""
        completed = subprocess.run(
            [node, "--input-type=module", "-e", script, url],
            input=json.dumps(result),
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
    get = module.get_loras if kind == "lora" else module.get_dit_checkpoints
    for reply in [
        StubResponse(content_length=proxy.MAX_CATALOG_BYTES + 1),
        StubResponse(chunks=[b"x" * proxy.MAX_CATALOG_BYTES, b"x"]),
    ]:
        StubSession.response = reply
        assert asyncio.run(get(Request(server="http://127.0.0.1:8003"))).status == 502


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost:8003",
        "http://example.com",
        "http://192.0.2.1",
        "http://127.0.0.1/x",
        "http://user@localhost",
        "http://localhost?x",
        "http://localhost#x",
        "http://[::1%25lo]",
        " http://localhost",
        "http://localhost\\evil",
        "http://localhost:0",
    ],
)
def test_client_rejects_non_picker_urls_before_transport(url):
    with mock.patch.object(client.urllib.request, "build_opener") as opener:
        with pytest.raises(ValueError):
            client.request_json(url, "/v1/images/generations", {})
        opener.assert_not_called()


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://localhost:8003/", "http://127.0.0.1:8003"),
        ("http://127.0.0.2:8003", "http://127.0.0.2:8003"),
        ("http://[::1]:8003", "http://[::1]:8003"),
    ],
)
def test_render_transport_disables_proxies_redirects_and_honors_timeout(
    url, expected, monkeypatch
):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:9999")
    with mock.patch.object(client.urllib.request, "build_opener") as build:
        build.return_value.open.return_value = io.BytesIO(b'{"ok": true}')
        assert client.request_json(url, "/v1/images/generations", {}, timeout=31) == {
            "ok": True
        }
        handlers = build.call_args.args
        assert (
            next(
                h for h in handlers if isinstance(h, client.urllib.request.ProxyHandler)
            ).proxies
            == {}
        )
        redirect = next(h for h in handlers if isinstance(h, client._NoRedirect))
        assert (
            redirect.redirect_request(
                None, None, 302, "redirect", {}, "http://example.com"
            )
            is None
        )
        req = build.return_value.open.call_args.args[0]
        assert req.full_url == expected + "/v1/images/generations"
        assert build.return_value.open.call_args.kwargs == {"timeout": 31}
        build.return_value.open.side_effect = urllib.error.HTTPError(
            req.full_url, 302, "Found", {}, io.BytesIO(b"redirect")
        )
        with pytest.raises(client.TTServerError) as error:
            client.request_json(url, "/v1/images/generations", {}, timeout=31)
        assert error.value.status == 302


def test_long_and_unsafe_display_labels_keep_ids_and_hints():
    labels = [
        "nested/" + "x" * 180 + "/turbo-8steps.safetensors",
        "a/" + "x" * 176 + "/../private",
        "/private/file",
        "x/" + "y" * 176 + "/.tail",
    ]
    for label in labels:
        router = types.SimpleNamespace(
            lora_adapters={"opaque": Path("/unused")},
            lora_labels={"opaque": label},
            lora_presets={"opaque": 8},
        )
        catalog = endpoint(router, "/v1/loras")
        option = catalog["options"][0]
        assert safe_relative_label(option["label"])
        assert option["acceleration_steps"] == 8
        assert option["id"] == "opaque"
        assert proxy_response(lora_proxy, catalog)["options"] == catalog["options"]


def test_generate_forwards_short_and_long_timeouts():
    for timeout in (30, 120, 900, 1800):
        with mock.patch.object(
            client, "request_json", return_value={"images": []}
        ) as request:
            # Empty image response fails after transport; retain the deadline.
            with pytest.raises((ValueError, client.TTServerError)):
                client.generate("http://localhost:8003", "test", timeout=timeout)
            assert request.call_args.kwargs["timeout"] == timeout
