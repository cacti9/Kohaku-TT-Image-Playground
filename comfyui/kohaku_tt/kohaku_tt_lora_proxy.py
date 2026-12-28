"""Read-only ordinary LoRA catalog proxy, using the checkpoint loopback policy."""

import json
import re

import aiohttp
from aiohttp import web
from kohaku_tt_catalog_policy import safe_relative_label
from kohaku_tt_dit_checkpoint_proxy import (
    _TIMEOUT,
    UPSTREAM_PATH,
    _read_bounded,
    catalog_url,
)

ROUTE = "/kohaku-tt/loras"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z", re.ASCII)


def _ids(value):
    return (
        list(
            dict.fromkeys(
                item for item in value if isinstance(item, str) and _ID.fullmatch(item)
            )
        )
        if isinstance(value, list)
        else []
    )


def safe_catalog(catalog):
    """Forward only IDs, eligible aliases and display-safe relative labels."""
    adapters, bases = _ids(catalog.get("adapters")), _ids(catalog.get("bases"))
    allowed = set(adapters)
    options, seen = [], set()
    for option in (
        catalog.get("options", []) if isinstance(catalog.get("options"), list) else []
    ):
        if not isinstance(option, dict):
            continue
        name, label = option.get("id"), option.get("label")
        if (
            not isinstance(name, str)
            or name not in allowed
            or name in seen
            or not isinstance(label, str)
        ):
            continue
        # Relative labels are display text, not client-selectable paths.
        if not safe_relative_label(label):
            continue
        if label:
            safe = {"id": name, "label": label}
            steps = option.get("acceleration_steps")
            if type(steps) is int and 1 <= steps <= 100:
                safe["acceleration_steps"] = steps
            options.append(safe)
            seen.add(name)
    return {"adapters": adapters, "bases": bases, "options": options}


async def get_loras(request):
    values = request.query.getall("server", [])
    if set(request.query.keys()) != {"server"} or len(values) != 1:
        return web.json_response(
            {"error": "provide exactly one server base URL"}, status=400
        )
    try:
        base = catalog_url(values[0])
        target = base[: -len(UPSTREAM_PATH)] + "/v1/loras"
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    try:
        async with (
            aiohttp.ClientSession(timeout=_TIMEOUT, trust_env=False) as session,
            session.get(target, allow_redirects=False) as upstream,
        ):
            if upstream.status != 200:
                raise ValueError("upstream error")
            raw = await _read_bounded(upstream)
        catalog = json.loads(raw)
        if not isinstance(catalog, dict):
            raise ValueError("invalid catalog")
    except (TimeoutError, aiohttp.ClientError, ValueError, UnicodeDecodeError):
        return web.json_response(
            {"error": "local LoRA catalog unavailable"}, status=502
        )
    return web.json_response(safe_catalog(catalog))


def register_lora_route(routes):
    routes.get(ROUTE)(get_loras)
