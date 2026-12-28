"""Read-only, loopback-only proxy for the playground DiT checkpoint catalog."""

import json

import aiohttp
from aiohttp import web
from kohaku_tt_url_policy import loopback_base_url

ROUTE = "/kohaku-tt/dit-checkpoints"
UPSTREAM_PATH = "/v1/dit-checkpoints"
# 2048 entries, 180-character labels (up to 12 JSON bytes per code point),
# 64-character opaque IDs in both lists, and metadata fit below 8 MiB.
# Shared by DiT and LoRA; both declared and streamed lengths remain bounded.
MAX_CATALOG_BYTES = 8 * 1024 * 1024
_TIMEOUT = aiohttp.ClientTimeout(total=5, connect=2, sock_read=3)


def catalog_url(base_url):
    """Build the one permitted upstream URL from a local server base URL."""
    return loopback_base_url(base_url) + UPSTREAM_PATH


async def _read_bounded(response):
    if (
        response.content_length is not None
        and response.content_length > MAX_CATALOG_BYTES
    ):
        raise ValueError("checkpoint catalog response is too large")

    chunks = []
    size = 0
    async for chunk in response.content.iter_chunked(8192):
        size += len(chunk)
        if size > MAX_CATALOG_BYTES:
            raise ValueError("checkpoint catalog response is too large")
        chunks.append(chunk)
    return b"".join(chunks)


async def get_dit_checkpoints(request):
    """GET the fixed catalog endpoint from an explicitly selected local server."""
    values = request.query.getall("server", [])
    if set(request.query.keys()) != {"server"} or len(values) != 1:
        return web.json_response(
            {"error": "provide exactly one server base URL"}, status=400
        )
    try:
        target = catalog_url(values[0])
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)

    try:
        async with (
            aiohttp.ClientSession(timeout=_TIMEOUT, trust_env=False) as session,
            session.get(target, allow_redirects=False) as upstream,
        ):
            if upstream.status != 200:
                return web.json_response(
                    {"error": "local checkpoint catalog request failed"}, status=502
                )
            raw = await _read_bounded(upstream)
    except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
        if isinstance(exc, ValueError):
            message = "checkpoint catalog response is too large"
        else:
            message = "local checkpoint catalog request failed"
        return web.json_response({"error": message}, status=502)

    try:
        catalog = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return web.json_response(
            {"error": "local checkpoint catalog returned invalid JSON"}, status=502
        )
    if not isinstance(catalog, dict):
        return web.json_response(
            {"error": "local checkpoint catalog returned an invalid response"},
            status=502,
        )
    return web.json_response(catalog)


def register_routes(routes):
    routes.get(ROUTE)(get_dit_checkpoints)
