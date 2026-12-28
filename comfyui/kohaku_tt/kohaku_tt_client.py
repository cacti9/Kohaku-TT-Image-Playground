"""Stdlib HTTP client for examples/06_moss_image/serve.py.

No third-party imports: this runs inside whatever venv ComfyUI uses.
The limits below mirror serve.py's request_args() so mistakes are reported
locally, with the offending value, instead of as an opaque HTTP 400.
"""

import base64
import json
import math
import os
import re
import urllib.error
import urllib.request

from kohaku_tt_url_policy import loopback_base_url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(req, timeout):
    # Never inherit HTTP(S)_PROXY or follow even a loopback server's redirect.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirect()
    ).open(req, timeout=timeout)


# serve.py: request_args()
MIN_DIM, MAX_DIM = 256, 1024  # multiples of 16
MIN_STEPS, MAX_STEPS = 1, 100
MIN_CFG, MAX_CFG = 0.0, 20.0
MAX_BATCH = 2  # serve.py MAX_BATCH
MAX_PROMPT_CHARS = 4096
MAX_BODY_BYTES = (
    48 * 1024 * 1024
)  # serve.py request limit; SnapRef carries encoded reference images
MAX_SNAPREF_PICTURE_BYTES = 8 * 1024 * 1024
# serve.py accepts seeds up to 2**64 - count, but a ComfyUI graph carries the seed
# through JSON/JS numbers, which are only exact up to 2**53 - 1. Stay inside that.
MAX_SEED = 9007199254740991

START_TIMEOUT = 300  # card startup (weights) — serve.py START_TIMEOUT
RUN_TIMEOUT = 900  # one render — serve.py RUN_TIMEOUT
_DIT_CHECKPOINT_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)


class TTServerError(RuntimeError):
    """A non-2xx reply from the playground server, with its own error text."""

    def __init__(self, status, message, devices=None):
        super().__init__(
            message if devices is None else f"{message} (devices: {devices})"
        )
        self.status = status
        self.devices = devices


def default_token_file(base_url):
    """The live server's control token path: ~/.cache/kohaku-moss-<port>.token"""
    port = base_url.rsplit(":", 1)[-1].strip("/ ")
    if not port.isdigit():
        port = "8003"
    return os.path.join(os.path.expanduser("~"), ".cache", f"kohaku-moss-{port}.token")


def _url(base_url, path):
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        raise ValueError("request path must be local to the playground server")
    return loopback_base_url(base_url) + path


def request_json(base_url, path, payload=None, timeout=RUN_TIMEOUT):
    """POST (with payload) or GET `path`, decode one JSON object."""
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        if len(body) > MAX_BODY_BYTES:
            raise ValueError(
                f"request body is {len(body)} bytes; the server accepts at most"
                f" {MAX_BODY_BYTES}"
            )
    req = urllib.request.Request(_url(base_url, path), data=body, headers=headers)
    try:
        with _open(req, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace").strip()
        try:
            detail = json.loads(raw)
        except ValueError:
            detail = {"error": raw or exc.reason}
        raise TTServerError(
            exc.code, str(detail.get("error", exc.reason)), detail.get("devices")
        ) from exc
    except urllib.error.URLError as exc:
        raise TTServerError(
            0,
            f"no playground server at {_url(base_url, path)}: {exc.reason}. "
            "Start it with: python examples/06_moss_image/serve.py --model <ckpt dir>",
        ) from exc


def validate_dit_checkpoint(name):
    """Return an optional allowlisted checkpoint alias, never a file path."""
    if name is None:
        return None
    if not isinstance(name, str):
        raise ValueError("dit_checkpoint must be an alias string")
    if not name.strip():
        return None
    if _DIT_CHECKPOINT_ALIAS.fullmatch(name) is None:
        raise ValueError(
            "dit_checkpoint must be an ASCII alias of 1-64 letters, digits, dots, "
            "underscores, or hyphens"
        )
    return name


def validate_lora_stack(stack):
    """Validate ordered server adapter IDs and fixed strengths, never paths."""
    if stack is None:
        return []
    if not isinstance(stack, list) or len(stack) > 4:
        raise ValueError("LoRA stack must contain at most four entries")
    result, seen = [], set()
    for item in stack:
        if not isinstance(item, dict) or set(item) != {"id", "strength"}:
            raise ValueError("each LoRA entry must contain only id and strength")
        name, strength = item["id"], item["strength"]
        if not isinstance(name, str) or _DIT_CHECKPOINT_ALIAS.fullmatch(name) is None:
            raise ValueError("LoRA ID must be a server alias, not a path")
        if name in seen:
            raise ValueError(f"duplicate LoRA ID: {name}")
        if (
            type(strength) not in (int, float)
            or not math.isfinite(strength)
            or not -4 <= strength <= 4
        ):
            raise ValueError("LoRA strength must be finite and in [-4, 4]")
        seen.add(name)
        result.append({"id": name, "strength": float(strength)})
    return result


def parse_lora_stack(text):
    """Parse the manual widget: one ID=strength entry per nonempty line."""
    if text is None:
        return []
    if not isinstance(text, str):
        raise ValueError("LoRA stack must be text, one ID=strength per line")
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.count("=") != 1:
            raise ValueError("LoRA stack requires one ID=strength per line")
        name, value = (part.strip() for part in line.split("="))
        try:
            strength = float(value)
        except ValueError as exc:
            raise ValueError("LoRA strength must be a finite number") from exc
        entries.append({"id": name, "strength": strength})
    return validate_lora_stack(entries)


def validate_device(device):
    """Return an explicit Linux device index, or None for server round robin."""
    if device is None:
        return None
    if type(device) is not int or device not in (0, 1):
        raise ValueError("device must be 0, 1, or None (automatic round robin)")
    return device


def validate(prompt, negative, width, height, steps, seed, count, cfg):
    """Local mirror of serve.py's validation, with the values quoted back."""
    problems = []
    if not isinstance(prompt, str) or not prompt.strip():
        problems.append("prompt must be nonempty text")
    elif len(prompt) > MAX_PROMPT_CHARS:
        problems.append(
            f"prompt is {len(prompt)} characters; the limit is {MAX_PROMPT_CHARS} "
            "(a layout prompt is JSON, so every box costs ~100)"
        )
    if not isinstance(negative, str):
        problems.append("negative_prompt must be text")
    elif len(negative) > MAX_PROMPT_CHARS:
        problems.append(
            f"negative prompt is {len(negative)} characters; the limit is"
            f" {MAX_PROMPT_CHARS}"
        )
    for name, value in (("width", width), ("height", height)):
        if not (MIN_DIM <= int(value) <= MAX_DIM and int(value) % 16 == 0):
            problems.append(
                f"{name}={value} must be a multiple of {16} between {MIN_DIM} and"
                f" {MAX_DIM}"
            )
    if not MIN_STEPS <= int(steps) <= MAX_STEPS:
        problems.append(f"steps={steps} must be between {MIN_STEPS} and {MAX_STEPS}")
    if not MIN_CFG <= float(cfg) <= MAX_CFG:
        problems.append(f"guidance_scale={cfg} must be between {MIN_CFG} and {MAX_CFG}")
    if not 1 <= int(count) <= MAX_BATCH:
        problems.append(f"batch={count} must be between 1 and {MAX_BATCH}")
    if not 0 <= int(seed) <= MAX_SEED - (int(count) - 1):
        problems.append(
            f"seed={seed} with batch={count} must stay at or below {MAX_SEED}"
        )
    if problems:
        raise ValueError("; ".join(problems))
    return (
        prompt,
        negative,
        f"{int(width)}x{int(height)}",
        int(steps),
        int(seed),
        int(count),
        float(cfg),
    )


def _snapref_number(value, name, low, high):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"SnapRef {name} must be a finite number in [{low}, {high}]")
    return float(value)


def _validate_snapref_picture_b64(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"SnapRef {name} must be nonempty base64 image data")
    if len(value) > 4 * ((MAX_SNAPREF_PICTURE_BYTES + 2) // 3):
        raise ValueError(
            f"SnapRef {name} exceeds the {MAX_SNAPREF_PICTURE_BYTES}-byte image limit"
        )
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError(f"SnapRef {name} is not valid base64") from exc
    if not 0 < len(raw) <= MAX_SNAPREF_PICTURE_BYTES:
        raise ValueError(
            f"SnapRef {name} must contain between 1 byte and"
            f" {MAX_SNAPREF_PICTURE_BYTES} bytes"
        )


def validate_snapref(snapref):
    """Validate the optional wire object without changing or copying its fields."""
    if not isinstance(snapref, dict):
        raise ValueError("snapref must be an object")
    allowed = {
        "adapter",
        "strength",
        "fidelity",
        "background",
        "attention",
        "refs",
        "canvas",
        "grow",
        "feather",
    }
    unknown = set(snapref) - allowed
    if unknown:
        raise ValueError(f"unknown snapref fields: {', '.join(sorted(unknown))}")
    strength = _snapref_number(snapref.get("strength", 1.0), "strength", 0.0, 2.0)
    _snapref_number(snapref.get("fidelity", 1.0), "fidelity", 0.0, 1.0)
    _snapref_number(snapref.get("grow", 0.0), "grow", 0.0, 32.0)
    _snapref_number(snapref.get("feather", 0.0), "feather", 0.0, 32.0)
    if snapref.get("background", "auto") not in ("keep", "auto", "remove"):
        raise ValueError("SnapRef background must be keep, auto, or remove")
    if snapref.get("attention", "model") not in ("model", "pytorch"):
        raise ValueError("SnapRef attention must be model or pytorch")

    canvas = snapref.get("canvas")
    if canvas is not None and (
        not isinstance(canvas, (list, tuple))
        or len(canvas) != 2
        or any(type(value) is not int or not 1 <= value <= 16384 for value in canvas)
    ):
        raise ValueError("SnapRef canvas must be [width, height] in pixels")

    refs = snapref.get("refs", [])
    if not isinstance(refs, list) or len(refs) > 4:
        raise ValueError("SnapRef refs must be a list of at most four references")
    weighted = []
    for index, ref in enumerate(refs, 1):
        if not isinstance(ref, dict) or set(ref) - {
            "image_b64",
            "mask_b64",
            "weight",
            "region",
        }:
            raise ValueError(f"SnapRef reference {index} has invalid fields")
        _validate_snapref_picture_b64(
            ref.get("image_b64"), f"reference {index} image_b64"
        )
        if ref.get("mask_b64") is not None:
            _validate_snapref_picture_b64(
                ref["mask_b64"], f"reference {index} mask_b64"
            )
        weight = _snapref_number(ref.get("weight", 1.0), "reference weight", 0.0, 2.0)
        if weight > 0:
            weighted.append(ref)
        region = ref.get("region")
        if region is not None:
            if not isinstance(region, dict) or set(region) != {
                "x",
                "y",
                "width",
                "height",
            }:
                raise ValueError(
                    f"SnapRef reference {index} region must contain x, y, width and"
                    " height"
                )
            _snapref_number(region["x"], "region x", -65536.0, 65536.0)
            _snapref_number(region["y"], "region y", -65536.0, 65536.0)
            _snapref_number(region["width"], "region width", 0.0, 65536.0)
            _snapref_number(region["height"], "region height", 0.0, 65536.0)
            if not region["width"] or not region["height"]:
                raise ValueError("SnapRef region width and height must be positive")
    if any(ref.get("region") is not None for ref in weighted) and any(
        ref.get("region") is None for ref in weighted
    ):
        raise ValueError("SnapRef global and per-box references cannot be mixed")

    if strength and weighted:
        adapter = snapref.get("adapter")
        if (
            not isinstance(adapter, str)
            or not adapter.endswith(".safetensors")
            or len(adapter) > 255
            or os.path.basename(adapter) != adapter
            or any(c in adapter for c in ("/", "\\", "\x00"))
        ):
            raise ValueError(
                "SnapRef adapter must be a .safetensors filename, not a path"
            )
    return snapref


def prepare_generate_payload(
    prompt,
    negative="",
    width=1024,
    height=1024,
    steps=28,
    seed=0,
    count=1,
    cfg=3.0,
    snapref=None,
    dit_checkpoint=None,
    device=None,
    lora_stack=None,
):
    """Validate one request and build its wire payload without making an HTTP call."""
    prompt, negative, size, steps, seed, count, cfg = validate(
        prompt, negative, width, height, steps, seed, count, cfg
    )
    payload = {
        "prompt": prompt,
        "negative_prompt": negative,
        "size": size,
        "num_inference_steps": steps,
        "seed": seed,
        "n": count,
        "guidance_scale": cfg,
    }
    lora_stack = validate_lora_stack(lora_stack)
    if lora_stack and snapref is not None:
        raise ValueError("LoRA stack cannot be combined with SnapRef")
    if lora_stack:
        payload["lora_stack"] = lora_stack
    if snapref is not None:
        payload["snapref"] = validate_snapref(snapref)
    dit_checkpoint = validate_dit_checkpoint(dit_checkpoint)
    if dit_checkpoint is not None:
        payload["dit_checkpoint"] = dit_checkpoint
    device = validate_device(device)
    if device is not None:
        payload["device"] = device
    if len(json.dumps(payload).encode()) > MAX_BODY_BYTES:
        raise ValueError(f"request body exceeds the {MAX_BODY_BYTES}-byte server limit")
    return payload


def generate(
    base_url,
    prompt,
    negative="",
    width=1024,
    height=1024,
    steps=28,
    seed=0,
    count=1,
    cfg=3.0,
    timeout=RUN_TIMEOUT,
    snapref=None,
    dit_checkpoint=None,
    device=None,
    lora_stack=None,
):
    """One /v1/images/generations call. Returns the server's reply dict:
    Keys: created, device, elapsed_s, dit_checkpoint, and data.
    Each data entry has seed and b64_json.

    `device=None` preserves the server's round-robin behavior. An explicit target
    is sent unchanged and must be echoed by the server; stale servers that ignore it
    fail instead of returning an image from the wrong card.
    """
    payload = prepare_generate_payload(
        prompt,
        negative,
        width,
        height,
        steps,
        seed,
        count,
        cfg,
        snapref,
        dit_checkpoint,
        device,
        lora_stack,
    )
    result = request_json(base_url, "/v1/images/generations", payload, timeout=timeout)
    if "lora_stack" in payload:
        try:
            echoed = result["lora_stack"]
            if (
                not isinstance(echoed, list)
                or validate_lora_stack(echoed) != payload["lora_stack"]
            ):
                raise ValueError("mismatched stack")
            if result.get("dit_checkpoint") != payload.get("dit_checkpoint", "default"):
                raise ValueError("mismatched checkpoint")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise TTServerError(
                0,
                "server did not confirm the requested LoRA stack and checkpoint; "
                "ordinary LoRA support may be unavailable",
            ) from exc
    if device is not None:
        actual_device = result.get("device")
        if type(actual_device) is not int or actual_device != device:
            raise TTServerError(
                0,
                f"requested card {device}, but server response reported "
                f"{actual_device!r}; explicit device routing may be unsupported",
            )
    data = result.get("data")
    if not isinstance(data, list) or not data:
        raise TTServerError(
            0, f"unexpected reply (no 'data' list): {str(result)[:200]}"
        )
    images = []
    for item in data:
        raw = item.get("b64_json")
        if not isinstance(raw, str) or not raw:
            raise TTServerError(0, "reply entry has no b64_json image")
        images.append(base64.b64decode(raw))
    result["images"] = images
    result["seeds"] = [
        int(item.get("seed", seed + index)) for index, item in enumerate(data)
    ]
    return result


def health(base_url, timeout=30):
    return request_json(base_url, "/health", None, timeout=timeout)


def dit_checkpoints(base_url, timeout=30):
    """Read the server's allowlisted DiT checkpoint aliases and startup default."""
    return request_json(base_url, "/v1/dit-checkpoints", None, timeout=timeout)


def control(base_url, card, action, token_file=None, timeout=RUN_TIMEOUT + 60):
    """POST /control/card<N>/{pause,resume} using the server's private token file."""
    token_file = token_file or default_token_file(base_url)
    try:
        with open(token_file) as file:
            token = file.read().strip()
    except FileNotFoundError as exc:
        raise ValueError(
            f"no control token at {token_file}; is the playground running on this port?"
        ) from exc
    req = urllib.request.Request(
        _url(base_url, f"/control/card{int(card)}/{action}"),
        data=b"",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with _open(req, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace").strip()
        try:
            detail = json.loads(raw)
        except ValueError:
            detail = {"error": raw or exc.reason}
        raise TTServerError(
            exc.code, str(detail.get("error", exc.reason)), detail.get("devices")
        ) from exc
