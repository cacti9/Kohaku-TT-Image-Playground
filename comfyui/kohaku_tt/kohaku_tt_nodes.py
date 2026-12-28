"""ComfyUI nodes that render through the playground's serve.py (Tenstorrent p150).

The graph lives here; the weights, the DiT, the text encoder and the VAE decoder all
live in the playground process. Nothing in this package touches a CUDA device, so the
p150 stays the only renderer. Written in the classic node style so the same folder
loads on old and new ComfyUI installs.
"""

import asyncio
import base64
import io
import json
import os
import time

import numpy as np
import torch
from PIL import Image

try:
    import kohaku_tt_client as client
except ImportError:  # loaded directly, without going through __init__.py
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import kohaku_tt_client as client

SERVER_INPUT = {
    "server": (
        "STRING",
        {
            "default": "http://127.0.0.1:8003",
            "tooltip": "Base URL of examples/06_moss_image/serve.py",
        },
    ),
}


def _decode_images(png_list):
    frames = []
    for png in png_list:
        image = Image.open(io.BytesIO(png)).convert("RGB")
        frames.append(torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0))
    return torch.stack(frames)


SNAPREF_SOCKET = "KOHAKU_TT_SNAPREF"
# Administrators choose a basename from their configured server directory.
SNAPREF_DEFAULT_ADAPTER = ""
SNAPREF_MAX_REFERENCES = 4
SNAPREF_MAX_PICTURE_BYTES = 8 * 1024 * 1024
SNAPREF_MAX_PICTURE_PIXELS = 16_777_216
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif")
_NO_IMAGE = "none"


def _input_image_names():
    """Offer supported top-level files; validate image bytes only on selection."""
    candidates = []
    try:
        from folder_paths import get_input_directory

        with os.scandir(get_input_directory()) as entries:
            for entry in entries:
                if not entry.name.lower().endswith(_IMAGE_EXTENSIONS):
                    continue
                try:
                    if entry.is_file():
                        candidates.append(entry.name)
                except OSError:
                    continue  # One inaccessible entry must not hide the rest.
    except (ImportError, AttributeError, KeyError, OSError):
        return [_NO_IMAGE]
    return [_NO_IMAGE, *sorted(candidates)]


def _reference_file_path(name):
    try:
        import folder_paths
    except ImportError as exc:
        raise RuntimeError(
            "filename references require ComfyUI's folder_paths module"
        ) from exc
    path = folder_paths.get_annotated_filepath(name)
    if not path or not os.path.isfile(path):
        raise ValueError(
            f"reference image was not found in ComfyUI's input folder: {name}"
        )
    return path


def _image_file_bytes(name):
    """Read a local input file, keeping supported bytes (and alpha) unchanged."""
    path = _reference_file_path(name)
    if os.path.getsize(path) > SNAPREF_MAX_PICTURE_BYTES:
        raise ValueError(
            f"reference image {name} exceeds {SNAPREF_MAX_PICTURE_BYTES} bytes"
        )
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > SNAPREF_MAX_PICTURE_PIXELS:
                raise ValueError(
                    f"reference image {name} exceeds {SNAPREF_MAX_PICTURE_PIXELS}"
                    " pixels"
                )
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"reference image {name} must be a still image")
            if image.format in ("PNG", "JPEG", "WEBP"):
                encoded = raw
            else:
                has_alpha = "A" in image.getbands() or "transparency" in image.info
                converted = image.convert("RGBA" if has_alpha else "RGB")
                encoded_io = io.BytesIO()
                converted.save(encoded_io, format="PNG")
                encoded = encoded_io.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(
            "reference image is not a readable PNG, JPEG, WebP, or supported ComfyUI"
            f" image: {name} ({exc})"
        ) from exc
    if not encoded or len(encoded) > SNAPREF_MAX_PICTURE_BYTES:
        raise ValueError(
            f"reference image {name} must be at most {SNAPREF_MAX_PICTURE_BYTES} bytes"
        )
    return encoded


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _reference_entry(image_bytes, weight):
    if image_bytes is None or float(weight) <= 0.0:
        return None
    entry = {"image_b64": _b64(image_bytes), "weight": float(weight)}
    return entry


def _snapref_payload(adapter, refs, strength, fidelity):
    refs = [ref for ref in refs if ref is not None]
    if not refs or float(strength) == 0.0:
        return None
    payload = {
        "adapter": str(adapter),
        "strength": float(strength),
        "fidelity": float(fidelity),
        "background": "auto",
        "attention": "model",
        "refs": refs,
    }
    return payload


def _single_render_device(selection):
    """Map the render node's card dropdown to the optional client device argument.

    "auto" returns None, so the client leaves the `device` field off the request and the
    server keeps its round robin. Explicit cards go through as ints, which the client
    validates and expects the server to echo back.
    """
    if selection is None or (
        isinstance(selection, str) and selection.strip() in ("", "auto")
    ):
        return None
    if isinstance(selection, str) and selection.strip() in ("0", "1"):
        return int(selection.strip())
    if type(selection) is int:
        # client.validate_device rejects out-of-range cards before any request.
        return selection
    raise ValueError("device must be auto, 0, or 1")


class KohakuTTGenerate:
    """Send a prompt to the playground server and bring the finished image back."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **SERVER_INPUT,
                "prompt": (
                    "STRING",
                    {
                        "forceInput": False,
                        "multiline": True,
                        "default": "a lighthouse on a rocky coast at sunset",
                        "tooltip": (
                            "Text prompt, under 4096 characters; no other custom nodes"
                            " required."
                        ),
                    },
                ),
                "width": (
                    "INT",
                    {
                        "default": 1024,
                        "min": client.MIN_DIM,
                        "max": client.MAX_DIM,
                        "step": 16,
                        "tooltip": "Output canvas width",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": client.MIN_DIM,
                        "max": client.MAX_DIM,
                        "step": 16,
                        "tooltip": "Output canvas height",
                    },
                ),
                "steps": (
                    "INT",
                    {"default": 28, "min": client.MIN_STEPS, "max": client.MAX_STEPS},
                ),
                "guidance_scale": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": client.MIN_CFG,
                        "max": client.MAX_CFG,
                        "step": 0.1,
                        "tooltip": (
                            "1.0 skips the negative DiT pass when the entire batch"
                            " uses guidance scale 1.0"
                        ),
                    },
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": client.MAX_SEED}),
                "batch": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": client.MAX_BATCH,
                        "tooltip": "2 renders seed and seed+1 as one batch on one card",
                    },
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Ignored when guidance_scale is 1.0",
                    },
                ),
            },
            "optional": {
                "timeout_s": (
                    "INT",
                    {
                        "default": client.RUN_TIMEOUT,
                        "min": 30,
                        "max": 3600,
                        "tooltip": (
                            "Give it more than a card reload: a resumed "
                            "card reloads ~26 GB of weights first"
                        ),
                    },
                ),
                "snapref": (
                    SNAPREF_SOCKET,
                    {
                        "tooltip": (
                            "Optional SnapRef reference payload from a Kohaku-TT"
                            " SnapRef node"
                        )
                    },
                ),
                "dit_checkpoint": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Optional server-allowlisted DiT checkpoint alias; blank"
                            " uses the server startup default. Enter an alias, never a"
                            " path."
                        ),
                    },
                ),
                "device": (
                    ["auto", "0", "1"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "auto omits the device field for server round robin;"
                            " explicit cards must be configured"
                        ),
                    },
                ),
                "lora_stack": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": (
                            "Optional server-registered LoRA IDs, one ID=strength per"
                            " line, e.g. distill=1.0 followed by style=0.5 on the next"
                            " line. No paths; up to four distinct IDs, strengths -4 to"
                            " 4. Not compatible with SnapRef."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "STRING", "STRING")
    RETURN_NAMES = ("images", "seed", "seeds", "run info")
    OUTPUT_TOOLTIPS = (
        "Decoded images from the card's VAE, already on the CPU",
        "The first seed actually used",
        "Every seed used, comma separated",
        (
            "Server timing, the requested and answering card, and the actual DiT "
            "checkpoint alias, as JSON"
        ),
    )
    FUNCTION = "render_async"
    CATEGORY = "Kohaku-TT"
    DESCRIPTION = (
        "Renders MOSS-Image on one Tenstorrent card through the playground server. "
        "The image arrives already decoded: do not add a VAE Decode node. The "
        "optional device selector defaults to auto (server round robin); 0 or 1 "
        "targets that configured card and fails if the server answers elsewhere."
    )

    def render(
        self,
        server,
        prompt,
        width,
        height,
        steps,
        guidance_scale,
        seed,
        batch,
        negative_prompt="",
        timeout_s=client.RUN_TIMEOUT,
        snapref=None,
        dit_checkpoint="",
        device="auto",
        lora_stack="",
    ):
        target_device = _single_render_device(device)
        stack = client.parse_lora_stack(lora_stack)
        if stack and snapref is not None:
            raise ValueError("LoRA stack cannot be combined with SnapRef")
        started = time.perf_counter()
        options = {
            "timeout": timeout_s,
            "snapref": snapref,
            "dit_checkpoint": dit_checkpoint,
        }
        if stack:
            options["lora_stack"] = stack
        if target_device is not None:
            # auto keeps the original call shape: no device field on the wire at all.
            options["device"] = target_device
        result = client.generate(
            server,
            prompt,
            negative_prompt,
            width,
            height,
            steps,
            seed,
            batch,
            guidance_scale,
            **options,
        )
        info = {
            "server": server,
            "requested_device": target_device,
            "device": result.get("device"),
            "dit_checkpoint": result.get("dit_checkpoint"),
            "server_elapsed_s": result.get("elapsed_s"),
            "client_elapsed_s": round(time.perf_counter() - started, 3),
            "seeds": result["seeds"],
            "created": result.get("created"),
        }
        if stack:
            info["lora_stack"] = result["lora_stack"]
        return (
            _decode_images(result["images"]),
            result["seeds"][0],
            ", ".join(str(value) for value in result["seeds"]),
            json.dumps(info),
        )

    async def render_async(
        self,
        server,
        prompt,
        width,
        height,
        steps,
        guidance_scale,
        seed,
        batch,
        negative_prompt="",
        timeout_s=client.RUN_TIMEOUT,
        snapref=None,
        dit_checkpoint="",
        device="auto",
        lora_stack="",
    ):
        """ComfyUI's coroutine entry point for the unchanged synchronous render.

        ComfyUI 0.49 schedules the coroutine returned by FUNCTION as a pending task,
        so independent graph branches can await their HTTP round trips concurrently. The
        blocking transport runs in a worker thread, retaining the existing signature.
        A request already submitted to the playground is not cancelled by ComfyUI.
        """
        return await asyncio.to_thread(
            self.render,
            server,
            prompt,
            width,
            height,
            steps,
            guidance_scale,
            seed,
            batch,
            negative_prompt=negative_prompt,
            timeout_s=timeout_s,
            snapref=snapref,
            dit_checkpoint=dit_checkpoint,
            device=device,
            lora_stack=lora_stack,
        )


class KohakuTTSnapRef:
    """Package local images as references; only bytes reach the playground server."""

    @classmethod
    def INPUT_TYPES(cls):
        images = _input_image_names()
        optional = {}
        for index in range(1, SNAPREF_MAX_REFERENCES + 1):
            if index > 1:
                optional[f"reference_{index}"] = (
                    images,
                    {
                        "default": _NO_IMAGE,
                        "tooltip": "Another local image file of the same character",
                    },
                )
            optional[f"weight_{index}"] = (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": (
                        "Reference weight against the other pictures; 0 ignores this"
                        " picture"
                    ),
                },
            )
        return {
            "required": {
                "adapter": (
                    "STRING",
                    {
                        "default": SNAPREF_DEFAULT_ADAPTER,
                        "tooltip": (
                            "Server-allowlisted .safetensors basename only; this is not"
                            " a client file path"
                        ),
                    },
                ),
                "reference_1": (
                    images,
                    {
                        "default": _NO_IMAGE,
                        "image_upload": True,
                        "tooltip": (
                            "A local ComfyUI input image; transparent PNG alpha is"
                            " preserved"
                        ),
                    },
                ),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "fidelity": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
            },
            "optional": optional,
        }

    RETURN_TYPES = (SNAPREF_SOCKET,)
    RETURN_NAMES = ("snapref",)
    FUNCTION = "build"
    CATEGORY = "Kohaku-TT/SnapRef"
    DESCRIPTION = (
        "One to four local reference filenames. The raw image bytes (including PNG"
        " alpha), never the local path, are sent to the playground server."
    )

    @classmethod
    def IS_CHANGED(cls, **kw):
        stamps = []
        for index in range(1, SNAPREF_MAX_REFERENCES + 1):
            name = kw.get(f"reference_{index}", _NO_IMAGE)
            if name and name != _NO_IMAGE:
                try:
                    stat = os.stat(_reference_file_path(name))
                    stamps.append((name, stat.st_mtime_ns, stat.st_size))
                except (OSError, RuntimeError, ValueError):
                    stamps.append((name, None))
        return tuple(stamps)

    def build(
        self,
        adapter,
        reference_1,
        strength,
        fidelity,
        weight_1=1.0,
        reference_2=_NO_IMAGE,
        weight_2=1.0,
        reference_3=_NO_IMAGE,
        weight_3=1.0,
        reference_4=_NO_IMAGE,
        weight_4=1.0,
    ):
        refs = []
        for _index, name, weight in (
            (1, reference_1, weight_1),
            (2, reference_2, weight_2),
            (3, reference_3, weight_3),
            (4, reference_4, weight_4),
        ):
            if not name or name == _NO_IMAGE or float(weight) <= 0:
                continue
            refs.append(_reference_entry(_image_file_bytes(name), weight))
        return (_snapref_payload(adapter, refs, strength, fidelity),)


NODE_CLASS_MAPPINGS = {
    "KohakuTTGenerate": KohakuTTGenerate,
    "KohakuTTSnapRef": KohakuTTSnapRef,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KohakuTTGenerate": "Kohaku-TT MOSS Render (p150)",
    "KohakuTTSnapRef": "Kohaku-TT SnapRef (filenames)",
}
