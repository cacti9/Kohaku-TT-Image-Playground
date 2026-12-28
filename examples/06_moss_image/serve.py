"""Local MOSS server with round-robin dispatch and independently loanable cards."""

import argparse
import base64
import contextlib
import gc
import hashlib
import http.client
import io
import json
import math
import multiprocessing as mp
import os
import re
import secrets
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# The native backend caches this setting at import.
os.environ.setdefault("KTT_CONV_WINDOW", "0")

MAX_BATCH = 2
START_TIMEOUT = 300
RUN_TIMEOUT = 900
MAX_REQUEST_BYTES = 48 * 1024**2
MAX_PICTURE_BYTES = 8 * 1024**2
MAX_PICTURE_PIXELS = 16_777_216
DIT_CHECKPOINT_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)
DIT_PICKER_MAX_DEPTH = 8
DIT_PICKER_MAX_ENTRIES = 100_000
DIT_PICKER_MAX_ROOTS = 32
DIT_PICKER_MAX_CHECKPOINTS = 2_048
DIT_HEADER_MAX_BYTES = 16 * 1024 * 1024
DIT_METADATA_MAX_BYTES = 4096
DIT_METADATA_TOTAL_MAX_BYTES = 1024 * 1024


def checkpoint_engine(target):
    return "standard"


class InvalidDiTCheckpoint(ValueError):
    """A rejected DiT checkpoint alias."""


class InvalidLoRA(ValueError):
    """A rejected ordinary LoRA stack or registration."""


def register_loras(
    base_aliases, specs, checkpoint_paths, *, discovered_ids=frozenset()
):
    """Administrator-only base eligibility and opaque adapter ID/path allowlists."""
    if bool(base_aliases) != bool(specs):
        raise InvalidLoRA("--lora-base and --lora must be configured together")
    bases, seen = set(), set()
    for alias in base_aliases:
        validate_dit_checkpoint_alias(alias)
        if alias in bases or alias not in checkpoint_paths:
            raise InvalidLoRA("duplicate or unknown --lora-base alias")
        target = checkpoint_paths[alias]
        identity = checkpoint_path_identity(target)
        if (
            checkpoint_engine(target) != "standard"
            or not (identity.is_dir() or identity.is_file())
            or identity in seen
        ):
            raise InvalidLoRA(
                "LoRA bases must be unique standard checkpoint directories or files"
            )
        bases.add(alias)
        seen.add(identity)
    adapters, paths = {}, set()
    for spec in specs:
        if not isinstance(spec, str) or "=" not in spec:
            raise InvalidLoRA("--lora must use ID=PATH")
        name, raw = spec.split("=", 1)
        validate_dit_checkpoint_alias(name)
        if not raw or name in adapters:
            raise InvalidLoRA("duplicate or empty LoRA registration")
        source = Path(raw).expanduser()
        path = source.resolve(strict=True)
        # Check the administrator-visible suffix; cache symlink targets can be
        # suffixless.
        if (
            not path.is_file()
            or path in paths
            or (source.suffix != ".safetensors" and name not in discovered_ids)
        ):
            raise InvalidLoRA("LoRA registrations require unique safetensors files")
        adapters[name] = path
        paths.add(path)
    return frozenset(bases), adapters


def resolve_lora_stack(
    value, alias, bases, adapters, *, snapref=None, dit_mode="standard"
):
    """Validate untrusted JSON without accepting client filesystem paths."""
    if value is None:
        value = []
    if not isinstance(value, list) or len(value) > 4:
        raise InvalidLoRA("lora_stack must be a list of at most four entries")
    result, seen = [], set()
    for entry in value:
        if not isinstance(entry, dict) or set(entry) != {"id", "strength"}:
            raise InvalidLoRA("each LoRA entry must contain only id and strength")
        name, strength = entry["id"], entry["strength"]
        if (
            not isinstance(name, str)
            or DIT_CHECKPOINT_ALIAS.fullmatch(name) is None
            or name not in adapters
        ):
            raise InvalidLoRA("unknown LoRA ID")
        if name in seen:
            raise InvalidLoRA("duplicate LoRA ID")
        seen.add(name)
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(strength)
            or abs(strength) > 4
        ):
            raise InvalidLoRA("LoRA strength must be finite and in [-4, 4]")
        result.append((name, float(strength)))
    if result and (alias not in bases or snapref is not None or dit_mode != "standard"):
        raise InvalidLoRA(
            "LoRA requires an eligible standard base and cannot be combined with"
            " SnapRef"
        )
    return tuple(result)


def validate_dit_checkpoint_alias(name):
    if not isinstance(name, str) or DIT_CHECKPOINT_ALIAS.fullmatch(name) is None:
        raise InvalidDiTCheckpoint(
            "DiT checkpoint aliases must be 1-64 ASCII letters, digits, '.', '_' or"
            " '-', and start with a letter or digit"
        )
    return name


def parse_dit_checkpoint_specs(specs):
    """Parse administrator NAME=PATH entries without exposing paths to clients."""
    parsed = {}
    for spec in specs:
        if not isinstance(spec, str) or "=" not in spec:
            raise ValueError("--dit-checkpoint must use NAME=PATH")
        name, raw_path = spec.split("=", 1)
        validate_dit_checkpoint_alias(name)
        if name in ("default", "base"):
            raise ValueError(f"DiT checkpoint alias {name!r} is reserved")
        if name in parsed:
            raise ValueError(f"duplicate DiT checkpoint alias: {name}")
        if not raw_path:
            raise ValueError(f"DiT checkpoint {name!r} has an empty path")
        parsed[name] = Path(raw_path).expanduser()
    return parsed


def apply_shared_model_defaults(args, home=None):
    """Opt-in environment roots only; never search a home directory or host cache.

    CLI roots take precedence per category. Path lists use the platform separator.
    ``home`` is retained for compatibility, but intentionally unused.
    """
    if args.no_shared_model_defaults:
        return
    for attribute, variable in (
        ("dit_checkpoint_dir", "KOHAKU_TT_DIT_DIRS"),
        ("lora_dir", "KOHAKU_TT_LORA_DIRS"),
    ):
        if not getattr(args, attribute):
            value = os.environ.get(variable, "")
            if value:
                setattr(
                    args,
                    attribute,
                    [Path(p).expanduser() for p in value.split(os.pathsep) if p],
                )
    if args.snapref_adapter_dir is None:
        value = os.environ.get("KOHAKU_TT_SNAPREF_DIR")
        if value:
            args.snapref_adapter_dir = Path(value).expanduser()


def build_dit_checkpoint_paths(root, checkpoint=None, specs=()):
    """Normalize alias-to-path entries; default and base may resolve identically."""
    root = Path(root).expanduser()
    base = (root / "transformer").resolve()
    startup = (
        Path(checkpoint).expanduser()
        if checkpoint is not None
        else root / "transformer"
    ).resolve()
    paths = {"default": startup, "base": base}
    paths.update(
        {
            name: path.resolve()
            for name, path in parse_dit_checkpoint_specs(specs).items()
        }
    )
    return paths


def checkpoint_path_identity(path):
    return Path(path).expanduser().resolve()


def _path_is_within(path, root):
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


def _scan_dit_checkpoint_root(
    root, approved_roots, *, trust_external_symlinks, entry_budget, candidate_budget
):
    """Find bounded, named safetensors files without descending through symlinked dirs.

    Only administrator-configured roots are scanned. Within them, ``.safetensors`` file
    symlinks are admitted by default even when their targets live outside every root
    (ComfyUI/HF cache layouts); ``trust_external_symlinks=False`` restores the strict
    policy that rejects such links. Symlinked directories are never followed either way.
    """
    candidates = []
    pending = [(root, Path(), 0)]
    while pending:
        directory, relative_dir, depth = pending.pop()
        try:
            with os.scandir(directory) as listing:
                entries = []
                for entry in listing:
                    entry_budget[0] += 1
                    if entry_budget[0] > DIT_PICKER_MAX_ENTRIES:
                        raise ValueError("DiT checkpoint scan exceeded its entry limit")
                    entries.append(entry)
        except ValueError:
            raise
        except OSError as exc:
            raise ValueError("cannot scan a configured --dit-checkpoint-dir") from exc

        entries.sort(key=lambda entry: entry.name)
        subdirectories = []
        for entry in entries:
            candidate = directory / entry.name
            relative = relative_dir / entry.name
            try:
                if entry.is_symlink():
                    if not entry.name.endswith(".safetensors"):
                        continue
                    try:
                        target = candidate.resolve(strict=True)
                    except (OSError, RuntimeError):
                        continue
                    # ComfyUI/HF cache symlinks commonly point to suffixless blob files;
                    # the public link name, not the resolved cache object,
                    # is the candidate.
                    if not target.is_file():
                        continue
                    if not trust_external_symlinks and not any(
                        _path_is_within(target, allowed) for allowed in approved_roots
                    ):
                        continue
                    candidates.append((root, relative, target))
                    candidate_budget[0] += 1
                    if candidate_budget[0] > DIT_PICKER_MAX_CHECKPOINTS:
                        raise ValueError(
                            "DiT checkpoint scan exceeded its candidate limit"
                        )
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if depth < DIT_PICKER_MAX_DEPTH:
                        subdirectories.append((candidate, relative, depth + 1))
                    continue
                if not entry.name.endswith(".safetensors") or not entry.is_file(
                    follow_symlinks=False
                ):
                    continue
                try:
                    target = candidate.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if target.is_file() and _path_is_within(target, root):
                    candidates.append((root, relative, target))
                    candidate_budget[0] += 1
                    if candidate_budget[0] > DIT_PICKER_MAX_CHECKPOINTS:
                        raise ValueError(
                            "DiT checkpoint scan exceeded its candidate limit"
                        )
            except OSError:
                # Concurrent file changes are not candidates; startup remains bounded.
                continue
        pending.extend(reversed(subdirectories))
    return candidates


def _file_checkpoint_alias(root, relative):
    key = f"{root.as_posix()}\0{relative.as_posix()}".encode("utf-8", "surrogateescape")
    # 59 digest characters plus "file-" stay within the 64-character alias limit.
    return "file-" + hashlib.sha256(key).hexdigest()[:59]


def _unique_json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate safetensors header key")
        result[key] = value
    return result


def inspect_tensor_file(path):
    """Reject quantized or malformed candidates using a bounded header."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as file:
        size = os.fstat(file.fileno()).st_size
        raw = file.read(8)
        if len(raw) != 8:
            raise ValueError("malformed safetensors header")
        length = struct.unpack("<Q", raw)[0]
        if length == 0 or length > DIT_HEADER_MAX_BYTES or 8 + length > size:
            raise ValueError("invalid or oversized safetensors header")
        try:
            header = json.loads(file.read(length), object_pairs_hook=_unique_json_pairs)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("malformed safetensors header") from exc
        if not isinstance(header, dict):
            raise ValueError("malformed safetensors header")
        data_size = size - 8 - length
        metadata_total = 0
        intervals = []
        quantized = False
        for key, desc in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(desc, dict):
                raise ValueError("invalid safetensors tensor descriptor")
            offsets = desc.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(x) is not int for x in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= data_size
            ):
                raise ValueError("invalid safetensors tensor offsets")
            intervals.append(tuple(offsets))
            metadata = key.endswith((".comfy_quant", ".comfy_attention.config"))
            quantized |= (
                metadata
                or key.endswith(".weight_scale")
                or desc.get("dtype") not in ("BF16", "F16", "F32")
            )
            if metadata:
                n = offsets[1] - offsets[0]
                if n > DIT_METADATA_MAX_BYTES:
                    raise ValueError("oversized quantization metadata")
                metadata_total += n
                if metadata_total > DIT_METADATA_TOTAL_MAX_BYTES:
                    raise ValueError("quantization metadata exceeds aggregate limit")
        intervals.sort()
        if any(
            end > next_start
            for (_, end), (next_start, _) in zip(intervals, intervals[1:])
        ):
            raise ValueError("overlapping safetensors tensor offsets")
        # safe_open validates complete dtype/shape/offset layout before any
        # metadata read.
        from safetensors import safe_open

        try:
            with safe_open(
                f"/proc/self/fd/{file.fileno()}", framework="pt", device="cpu"
            ):
                if quantized:
                    raise ValueError("only unquantized checkpoints are supported")
        except Exception as exc:
            raise ValueError(
                f"unsupported or malformed quantized checkpoint: {exc}"
                if quantized
                else f"malformed safetensors checkpoint: {exc}"
            ) from exc
    return "standard"


def inspect_dit_checkpoint(path, model_root):
    """Check bounded headers against the real loader's meta model and key layout.

    No checkpoint tensors or accelerator allocations are needed. Revalidate on every
    identity change: discovery cannot promise that administrator files are immutable.
    """
    import torch
    from dit import MossDiT, RoPE, checkpoint_layout, weight_files
    from safetensors import safe_open

    # Explicit directory checkpoints may be HF snapshots with symlinked shards.
    # Discovery has its own symlink policy; inspect the resolved approved objects.
    shards = [checkpoint_path_identity(shard) for shard in weight_files(path)]
    if len(shards) > DIT_PICKER_MAX_CHECKPOINTS:
        raise ValueError("too many checkpoint shards")
    for shard in shards:
        inspect_tensor_file(shard)
    config_path = Path(model_root) / "transformer" / "config.json"
    if config_path.stat().st_size > DIT_HEADER_MAX_BYTES:
        raise ValueError("oversized transformer config")
    config = json.loads(config_path.read_text())
    with torch.device("meta"):
        model = MossDiT(**{k: v for k, v in config.items() if not k.startswith("_")})
    prefix, fused = checkpoint_layout(shards, set(model.state_dict()))
    bands = RoPE(
        model.layers[0].proj["q"].weight.shape[0] // model.layers[0].heads, 10000.0
    ).bands
    if fused:
        for layer in model.layers:
            layer.fuse_qkv()
    expected = {
        name: tuple(tensor.shape) for name, tensor in model.state_dict().items()
    }
    # Some exports retain this nonpersistent buffer. The loader accepts it too.
    actual = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():  # noqa: SIM118 — safe_open is not a mapping
                name = key[len(prefix) :] if key.startswith(prefix) else key
                if not key.startswith(prefix) or name in actual:
                    raise ValueError("unexpected prefix or duplicate checkpoint tensor")
                view = tensors.get_slice(key)
                actual[name] = tuple(view.get_shape())
                if name == "rope.bands" and (
                    actual[name] != tuple(bands.shape) or view.get_dtype() != "F32"
                ):
                    raise ValueError("incompatible rope.bands descriptor")
    actual.pop("rope.bands", None)
    if actual != expected:
        raise ValueError(
            "checkpoint tensors do not match the MOSS model layout and shapes"
        )
    return "standard"


def build_dit_checkpoint_catalog(
    checkpoint_paths,
    directories=(),
    *,
    trust_external_symlinks=True,
    model_root=None,
    validator=None,
):
    """Add opaque aliases for unquantized files in configured roots.

    ``directories`` are the only scanned locations. ``trust_external_symlinks``
    defaults to True: an admin root may contain ``.safetensors`` links to files
    outside every root (e.g. a Hugging Face cache blob). Pass False for strict policy.
    Symlinked directories are never traversed regardless of this setting.
    """
    paths = dict(checkpoint_paths)
    roots = []
    for raw_root in directories:
        try:
            root = Path(raw_root).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                "--dit-checkpoint-dir must name an existing directory"
            ) from exc
        if not root.is_dir():
            raise ValueError("--dit-checkpoint-dir must name an existing directory")
        if root in roots:
            raise ValueError("duplicate --dit-checkpoint-dir")
        roots.append(root)
    if len(roots) > DIT_PICKER_MAX_ROOTS:
        raise ValueError("too many --dit-checkpoint-dir roots")

    records = []
    entry_budget, candidate_budget = [0], [0]
    for root in roots:
        records.extend(
            _scan_dit_checkpoint_root(
                root,
                roots,
                trust_external_symlinks=trust_external_symlinks,
                entry_budget=entry_budget,
                candidate_budget=candidate_budget,
            )
        )

    root_names = {}
    roots_by_name = {}
    for root in sorted(roots, key=lambda item: item.as_posix()):
        roots_by_name.setdefault(root.name or "root", []).append(root)
    for name, same_name_roots in roots_by_name.items():
        for index, root in enumerate(same_name_roots, 1):
            root_names[root] = (
                name if len(same_name_roots) == 1 else f"{name} ({index})"
            )

    label_counts = {}
    for _root, relative, _target in records:
        label_counts[relative.as_posix()] = label_counts.get(relative.as_posix(), 0) + 1

    explicit_aliases = [alias for alias in paths if alias not in ("default", "base")]
    discovered = []
    generated_aliases = set()
    for root, relative, target in records:
        relative_label = relative.as_posix()
        label = (
            f"{root_names[root]}/{relative_label}"
            if label_counts[relative_label] > 1
            else relative_label
        )
        alias = _file_checkpoint_alias(root, relative)
        validate_dit_checkpoint_alias(alias)
        if alias in paths or alias in generated_aliases:
            raise ValueError(
                "DiT picker alias collision; choose different checkpoint aliases or"
                " roots"
            )
        generated_aliases.add(alias)
        try:
            (validator or inspect_dit_checkpoint)(target, model_root)
        except (ValueError, OSError) as exc:
            reason = " ".join(str(exc).split())[:300]
            print(
                f"Skipping DiT checkpoint {relative_label[:200]!r}: {reason}",
                file=sys.stderr,
                flush=True,
            )
            continue
        option = {"id": alias, "label": label}
        discovered.append((option, target))

    discovered.sort(
        key=lambda record: (
            record[0]["label"].casefold(),
            record[0]["label"],
            record[0]["id"],
        )
    )
    options = [{"id": "default", "label": "Default"}, {"id": "base", "label": "Base"}]
    options.extend({"id": alias, "label": alias} for alias in explicit_aliases)
    for option, target in discovered:
        paths[option["id"]] = target
        options.append(option)
    return paths, options


class InvalidSnapRef(ValueError):
    """A rejected reference request; the card can still serve the next job."""


def _number(value, name, lo, hi):
    if (
        type(value) not in (int, float)
        or not lo <= value <= hi
        or not math.isfinite(value)
    ):
        raise InvalidSnapRef(f"{name} must be a finite number in [{lo}, {hi}]")
    return float(value)


def _picture(raw, name, *, mask=False):
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > MAX_PICTURE_PIXELS:
                raise InvalidSnapRef(f"{name} exceeds the decoded pixel limit")
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidSnapRef(f"{name} must be a still image")
            oriented = ImageOps.exif_transpose(image)
            oriented.load()
            return oriented.convert("L") if mask else oriented.copy()
    except InvalidSnapRef:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise InvalidSnapRef(f"{name} must be a readable PNG, JPEG or WebP") from exc


def _picture_b64(value, name, *, mask=False):
    if not isinstance(value, str) or len(value) > 4 * ((MAX_PICTURE_BYTES + 2) // 3):
        raise InvalidSnapRef(f"{name} must be base64 data for an image up to 8 MiB")
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise InvalidSnapRef(f"{name} contains invalid base64") from exc
    if not 0 < len(raw) <= MAX_PICTURE_BYTES:
        raise InvalidSnapRef(f"{name} must contain between 1 byte and 8 MiB")
    return _picture(raw, name, mask=mask)


def snapref_args(value, adapter_dir, size):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise InvalidSnapRef("snapref must be an object")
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
    if value.keys() - allowed:
        raise InvalidSnapRef(
            f"unknown snapref fields: {', '.join(sorted(value.keys() - allowed))}"
        )
    strength = _number(value.get("strength", 1), "strength", 0, 2)
    fidelity = _number(value.get("fidelity", 1), "fidelity", 0, 1)
    grow = _number(value.get("grow", 0), "grow", 0, 32)
    feather = _number(value.get("feather", 0), "feather", 0, 32)
    background = value.get("background", "auto")
    attention = value.get("attention", "model")
    if background not in ("keep", "auto", "remove"):
        raise InvalidSnapRef("background must be keep, auto, or remove")
    if attention not in ("model", "pytorch"):
        raise InvalidSnapRef("attention must be model or pytorch")
    refs = value.get("refs", [])
    if not isinstance(refs, list) or len(refs) > 4:
        raise InvalidSnapRef("refs must be a list of at most four references")
    if any(
        not isinstance(ref, dict)
        or ref.keys() - {"image_b64", "mask_b64", "weight", "region"}
        for ref in refs
    ):
        raise InvalidSnapRef(
            "each ref must be an object containing image_b64, optional mask_b64, weight"
            " and region"
        )
    weighted = [
        (ref, _number(ref.get("weight", 1), "reference weight", 0, 2)) for ref in refs
    ]
    weighted = [(ref, weight) for ref, weight in weighted if weight > 0]
    if not strength or not weighted:
        return None
    if adapter_dir is None:
        raise InvalidSnapRef(
            "SnapRef is disabled; start the server with --snapref-adapter-dir"
        )
    adapter = value.get("adapter")
    if (
        not isinstance(adapter, str)
        or not adapter.endswith(".safetensors")
        or len(adapter) > 255
        or any(c in adapter for c in ("/", "\\", "\x00"))
    ):
        raise InvalidSnapRef("adapter must be a .safetensors filename, not a path")
    adapter_path = adapter_dir / adapter
    if not adapter_path.is_file():
        raise InvalidSnapRef(
            "adapter not found in the server's SnapRef adapter directory"
        )

    is_region = [ref.get("region") is not None for ref, _ in weighted]
    if any(is_region) and not all(is_region):
        raise InvalidSnapRef("global and per-box references cannot be mixed")
    canvas = value.get("canvas", size)
    if (
        not isinstance(canvas, (list, tuple))
        or len(canvas) != 2
        or any(type(v) is not int or not 1 <= v <= 16_384 for v in canvas)
    ):
        raise InvalidSnapRef("canvas must be [width, height] in pixels")
    pictures = []
    for index, (ref, weight) in enumerate(weighted, 1):
        region = ref.get("region")
        if region is not None:
            if not isinstance(region, dict) or region.keys() != {
                "x",
                "y",
                "width",
                "height",
            }:
                raise InvalidSnapRef(
                    f"reference {index} region must contain x, y, width and height"
                )
            region = {
                k: _number(v, f"region {k}", -65_536 if k in ("x", "y") else 0, 65_536)
                for k, v in region.items()
            }
            if not region["width"] or not region["height"]:
                raise InvalidSnapRef("region width and height must be positive")
        mask = ref.get("mask_b64")
        pictures.append(
            {
                "image": _picture_b64(ref.get("image_b64"), f"reference {index}"),
                "mask": (
                    None
                    if mask is None
                    else _picture_b64(mask, f"mask {index}", mask=True)
                ),
                "weight": weight,
                "region": region,
            }
        )
    return {
        "adapter_path": adapter_path,
        "pictures": pictures,
        "background": background,
        "strength": strength,
        "fidelity": fidelity,
        "canvas": tuple(canvas),
        "grow": grow,
        "feather": feather,
        "attention": attention,
    }


def prepare_worker_snapref(
    snapref,
    dit,
    size,
    device,
    dtype,
    vae_root,
    state,
    *,
    load_adapter,
    prepare_snapref,
    load_encoder,
    prepare_image,
):
    """Build the DiT conditioning lazily, retaining only one adapter and one encoder."""
    if snapref is None:
        return None
    adapter_path = snapref["adapter_path"]
    if state.get("adapter_path") != adapter_path:
        from safetensors import SafetensorError

        try:
            adapter = load_adapter(adapter_path, device)
        except (SafetensorError, ValueError) as exc:
            raise InvalidSnapRef(str(exc)) from exc
        state["adapter_path"], state["adapter"] = adapter_path, adapter
    if state.get("encoder") is None:
        state["encoder"] = load_encoder(vae_root, device, dtype=dtype)

    refs = []
    for picture in snapref["pictures"]:
        try:
            latent, keep = prepare_image(
                state["encoder"],
                picture["image"],
                picture["mask"],
                background=snapref["background"],
            )
        except ValueError as exc:
            raise InvalidSnapRef(str(exc)) from exc
        refs.append(
            {
                "latent": latent,
                "keep": keep,
                "weight": picture["weight"],
                "region": picture["region"],
            }
        )
    try:
        return prepare_snapref(
            dit,
            state["adapter"],
            refs,
            size,
            strength=snapref["strength"],
            fidelity=snapref["fidelity"],
            canvas=snapref["canvas"],
            grow=snapref["grow"],
            feather=snapref["feather"],
            attention=snapref["attention"],
        )
    except ValueError as exc:
        raise InvalidSnapRef(str(exc)) from exc


def snapref_adapter_compatible(dit, adapter):
    if adapter is None:
        return True
    try:
        from dit import _snapref_model_shape

        _snapref_model_shape(dit, adapter)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False
    return True


def preflight_lora_checkpoint(root, target, stack):
    """Validate real adapter/source headers on CPU before evicting the resident DiT."""
    import torch
    from dit import MossDiT, RoPE, validate_lora_stack, weight_files

    config = json.loads((root / "transformer" / "config.json").read_text())
    with torch.device("meta"):
        model = MossDiT(**{k: v for k, v in config.items() if not k.startswith("_")})
    shards = weight_files(target)
    rope_bands = RoPE(
        model.layers[0].proj["q"].weight.shape[0] // model.layers[0].heads, 10000.0
    ).bands
    validate_lora_stack(
        [(path, strength) for _, strength, path in stack],
        shards,
        model.state_dict(),
        single_file=checkpoint_path_identity(target).is_file(),
        rope_bands=rope_bands,
    )


def switch_worker_checkpoint(
    model_state,
    alias,
    checkpoint_paths,
    root,
    device,
    snapref_state,
    *,
    synchronize,
    collect,
    load_dit,
    lora_stack=(),
    preflight=preflight_lora_checkpoint,
):
    """Replace one worker's DiT without overlapping old and new device residency."""
    try:
        target = checkpoint_paths[alias]
    except KeyError as exc:
        raise InvalidDiTCheckpoint("unknown DiT checkpoint alias") from exc
    engine = checkpoint_engine(target)
    target_identity = checkpoint_path_identity(target)
    identity = (target_identity, engine) if engine != "standard" else target_identity
    if lora_stack:
        identity = (
            "lora",
            target_identity,
            tuple((name, strength) for name, strength, _ in lora_stack),
        )
    if model_state["checkpoint_identity"] == identity:
        return False
    if not lora_stack:
        try:
            inspect_dit_checkpoint(target, root)
        except (ValueError, OSError) as exc:
            print(f"DiT preflight failed: {exc}", file=sys.stderr, flush=True)
            raise InvalidDiTCheckpoint(
                "DiT checkpoint does not match the model; see server log"
            ) from exc
    if lora_stack:
        try:
            preflight(root, target, lora_stack)
        except Exception as exc:
            print(f"LoRA preflight failed: {exc}", file=sys.stderr, flush=True)
            raise InvalidLoRA(
                "LoRA preflight failed; see server log and check the base layout,"
                " dtype, quantization and adapter shapes"
            ) from exc

    synchronize(device)
    # card_main drops request locals before calling us; the state mapping is the only
    # remaining DiT owner. Clearing it before collection prevents a two-model peak.
    model_state["dit"] = None
    model_state["checkpoint_identity"] = None
    collect()
    synchronize(device)
    if lora_stack:
        model_state["dit"] = load_dit(
            root / "transformer",
            device,
            checkpoint=target,
            lora_stack=[(path, strength) for _, strength, path in lora_stack],
        )
    else:
        model_state["dit"] = load_dit(root / "transformer", device, checkpoint=target)
    model_state["checkpoint_identity"] = identity

    adapter = snapref_state.get("adapter")
    if adapter is not None and not snapref_adapter_compatible(
        model_state["dit"], adapter
    ):
        snapref_state["adapter_path"] = None
        snapref_state["adapter"] = None
    return True


def request_args(request):
    prompt = request["prompt"]
    negative = request.get("negative_prompt", "")
    width, height = map(int, request.get("size", "1024x1024").lower().split("x"))
    steps = int(request.get("num_inference_steps", 28))
    seed = int(request.get("seed", 0))
    count = request.get("n", 1)
    cfg = float(request.get("guidance_scale", 3.0))
    if type(count) is not int or not 1 <= count <= MAX_BATCH:
        raise ValueError(f"n must be an integer between 1 and {MAX_BATCH}")
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or not isinstance(negative, str)
    ):
        raise ValueError(
            "prompt must be nonempty text and negative_prompt must be text"
        )
    if any(len(t) > 4096 for t in (prompt, negative)):
        raise ValueError("prompts must be at most 4096 characters")
    if not all(256 <= v <= 1024 and v % 16 == 0 for v in (width, height)):
        raise ValueError("dimensions must be multiples of 16 between 256 and 1024")
    if not (1 <= steps <= 100 and 0 <= cfg <= 20 and 0 <= seed <= 2**64 - count):
        raise ValueError("invalid step count, guidance scale, or seed range")
    return prompt, negative, ((width, height), steps, seed, count, cfg)


class PromptEncoder:
    def __init__(self, root):
        from generate import AutoTokenizer, encode, load_text_encoder, torch

        self.torch, self.encode = torch, encode
        self.tokenizer = AutoTokenizer.from_pretrained(
            root / "tokenizer", local_files_only=True
        )
        self.encoder = load_text_encoder(root / "text_encoder", "cpu", torch.bfloat16)
        self.lock = threading.Lock()

    @lru_cache(maxsize=16)  # noqa: B019 — one server-lifetime encoder, bounded cache
    def embedding(self, prompt):
        torch = self.torch
        with torch.no_grad():
            tensor = (
                self.encode(self.tokenizer, self.encoder, [prompt], "cpu")[0]
                .bfloat16()
                .contiguous()
            )
            return tuple(tensor.shape), tensor.view(torch.uint8).numpy().tobytes()

    def pair(self, positive, negative):
        with self.lock:
            return self.embedding(positive), self.embedding(negative)


def device_bdf(card):
    node = Path(f"/dev/tenstorrent/{card}")
    number = node.stat().st_rdev
    return (
        Path(f"/sys/dev/char/{os.major(number)}:{os.minor(number)}/device")
        .resolve(strict=True)
        .name
    )


def verify_open_card(card):
    expected = f"/dev/tenstorrent/{card}"
    nodes = set()
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if (
            target.startswith("/dev/tenstorrent/")
            and target.rsplit("/", 1)[1].isdigit()
        ):
            nodes.add(target)
    if nodes != {expected}:
        raise RuntimeError(f"expected only {expected}, opened {sorted(nodes)}")


def _run_card_job(
    args,
    embeddings,
    snapref,
    dit,
    vae,
    root,
    device,
    card,
    snapref_state,
    *,
    Image,
    kohakutt,
    sample,
    torch,
    fidelity=None,
):
    """Use a short-lived frame so no bound DiT method/cache survives a request."""
    size, steps, seed, count, cfg = args
    prepared_snapref = sample_args = latents = None
    try:
        start = time.perf_counter()
        data = []
        seeds = range(seed, seed + count)
        with (
            torch.no_grad(),
            kohakutt.numerics(**({"fidelity": fidelity} if fidelity else {})),
        ):
            positive, negative = (
                torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                .reshape(shape)
                .to(device)
                for shape, raw in embeddings
            )
            if snapref is not None:
                from dit import load_snapref_adapter, prepare_snapref
                from vae import load_vae_encoder, prepare_snapref_image

                prepared_snapref = prepare_worker_snapref(
                    snapref,
                    dit,
                    size,
                    device,
                    torch.bfloat16,
                    root / "vae",
                    snapref_state,
                    load_adapter=load_snapref_adapter,
                    prepare_snapref=prepare_snapref,
                    load_encoder=load_vae_encoder,
                    prepare_image=prepare_snapref_image,
                )
            sample_args = (
                dit,
                positive,
                negative,
                size,
                [(cfg, value) for value in seeds],
                steps,
                dit.joint,
                device,
            )
            latents = (
                sample(*sample_args)
                if prepared_snapref is None
                else sample(*sample_args, snapref=prepared_snapref)
            )
            for index, value in enumerate(seeds):
                image = vae(latents[index : index + 1]).cpu()[0]
                pixels = ((image.permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255)
                output = io.BytesIO()
                Image.fromarray(pixels.to(torch.uint8).numpy()).save(
                    output, format="PNG"
                )
                data.append(
                    {
                        "seed": value,
                        "b64_json": base64.b64encode(output.getvalue()).decode("ascii"),
                    }
                )
        return {
            "created": int(time.time()),
            "device": card,
            "elapsed_s": round(time.perf_counter() - start, 3),
            "data": data,
        }
    finally:
        # sample_args contains dit.joint (a bound method); clear it before the next
        # request can release or replace this model. SnapRefContext is request-scoped.
        sample_args = prepared_snapref = latents = snapref = dit = None


def card_main(
    card,
    bdf,
    root,
    checkpoint_paths,
    conn,
    dit_mode="standard",
    fidelity=None,
    lora_bases=(),
    lora_adapters=None,
    lazy_dit=False,
):
    try:
        return _card_main(
            card,
            bdf,
            root,
            checkpoint_paths,
            conn,
            dit_mode,
            fidelity,
            lora_bases,
            lora_adapters,
            lazy_dit,
        )
    finally:
        conn.close()


def _card_main(
    card,
    bdf,
    root,
    checkpoint_paths,
    conn,
    dit_mode="standard",
    fidelity=None,
    lora_bases=(),
    lora_adapters=None,
    lazy_dit=False,
):
    # UMD integers follow PCI address order, not /dev/tenstorrent node numbers.
    # Select the endpoint and verify the actual device before loading weights.
    if device_bdf(card) != bdf:
        raise RuntimeError(f"device index {card} changed before startup")
    os.environ["TT_VISIBLE_DEVICES"] = bdf
    os.environ.pop("TT_METAL_VISIBLE_DEVICES", None)
    from generate import Image, kohakutt, load_dit, load_vae, sample, torch

    dev = kohakutt.device(0)
    verify_open_card(card)
    checkpoint_paths = dict(checkpoint_paths)
    initial = checkpoint_paths["default"]
    if dit_mode != "standard":
        from functools import partial

        load_dit = partial(load_dit, mode=dit_mode)
    model_state = {"dit": None, "checkpoint_identity": None}
    if not lazy_dit:
        model_state = {
            "dit": load_dit(root / "transformer", dev, checkpoint=initial),
            "checkpoint_identity": checkpoint_path_identity(initial),
        }
    vae = load_vae(root / "vae", dev)
    snapref_state = {"adapter_path": None, "adapter": None, "encoder": None}
    kohakutt.synchronize(dev)
    conn.send("ready")

    try:
        while True:
            job = conn.recv()
            if job is None:
                return
            args, embeddings, snapref, checkpoint_alias = job[:4]
            lora_stack = job[4] if len(job) == 5 else ()
            try:
                lora_adapters = lora_adapters or {}
                validated = resolve_lora_stack(
                    [
                        {"id": name, "strength": strength}
                        for name, strength in lora_stack
                    ],
                    checkpoint_alias,
                    lora_bases,
                    lora_adapters,
                    snapref=snapref,
                    dit_mode=dit_mode,
                )
                resolved_stack = tuple(
                    (name, strength, lora_adapters[name])
                    for name, strength in validated
                )
                try:
                    switch_worker_checkpoint(
                        model_state,
                        checkpoint_alias,
                        checkpoint_paths,
                        root,
                        dev,
                        snapref_state,
                        synchronize=kohakutt.synchronize,
                        collect=gc.collect,
                        load_dit=load_dit,
                        lora_stack=resolved_stack,
                    )
                except (InvalidLoRA, InvalidDiTCheckpoint):
                    raise
                except Exception as exc:
                    raise RuntimeError(
                        f"failed to load DiT checkpoint {checkpoint_alias!r}: {exc}"
                    ) from exc
                result = _run_card_job(
                    args,
                    embeddings,
                    snapref,
                    model_state["dit"],
                    vae,
                    root,
                    dev,
                    card,
                    snapref_state,
                    Image=Image,
                    kohakutt=kohakutt,
                    sample=sample,
                    torch=torch,
                    fidelity=fidelity,
                )
                conn.send(result)
            except (InvalidSnapRef, InvalidLoRA, InvalidDiTCheckpoint) as exc:
                conn.send(
                    {"client_error": str(exc), "client_error_type": type(exc).__name__}
                )
            except Exception as exc:  # noqa: BLE001 — fatal IPC boundary
                conn.send({"error": f"card {card}: {exc}"})
                return
            finally:
                # The request payload can include image objects; release it before any
                # later checkpoint switch, and never retain a completed SnapRef context.
                snapref = None
                embeddings = None
                result = None
                job = None
    except EOFError:
        pass


def ensure_idle(card):
    node = f"/dev/tenstorrent/{card}"
    if not Path(node).is_char_device():
        raise RuntimeError(f"missing device: {node}")
    result = subprocess.run(
        ["fuser", "-v", node], capture_output=True, text=True, timeout=5
    )
    if result.returncode != 1 or result.stderr.strip() or result.stdout.strip():
        raise RuntimeError(
            f"cannot confirm {node} is idle:"
            f" {result.stderr.strip() or result.stdout.strip()}"
        )


class CardProcess:
    def __init__(
        self,
        card,
        root,
        checkpoint_paths,
        dit_mode="standard",
        fidelity=None,
        lora_bases=(),
        lora_adapters=None,
        lazy_dit=False,
    ):
        self.card = card
        bdf = device_bdf(card)
        ensure_idle(card)
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(
            target=card_main,
            args=(
                card,
                bdf,
                root,
                checkpoint_paths,
                child,
                dit_mode,
                fidelity,
                lora_bases,
                lora_adapters,
                lazy_dit,
            ),
            daemon=True,
        )
        try:
            self.process.start()
            child.close()
            if not self.conn.poll(START_TIMEOUT) or self.conn.recv() != "ready":
                raise RuntimeError(f"card {card} did not become ready")
        except (Exception, KeyboardInterrupt):
            child.close()
            self.close()
            raise

    def run(self, job):
        self.conn.send(job)
        if not self.conn.poll(RUN_TIMEOUT):
            raise RuntimeError(f"card {self.card} timed out")
        result = self.conn.recv()
        if "client_error" in result:
            error_type = {
                "InvalidLoRA": InvalidLoRA,
                "InvalidDiTCheckpoint": InvalidDiTCheckpoint,
            }.get(result.get("client_error_type"), InvalidSnapRef)
            raise error_type(result["client_error"])
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self, graceful=False):
        if self.process.pid is not None:
            if graceful and self.process.is_alive():
                with contextlib.suppress(BrokenPipeError, OSError):
                    self.conn.send(None)
                self.process.join(10)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(5)
            if self.process.is_alive():
                raise RuntimeError(f"could not stop card {self.card} process")
        self.conn.close()


class Unavailable(RuntimeError):
    pass


class Router:
    def __init__(
        self,
        cards,
        root,
        checkpoint=None,
        *,
        dit_checkpoints=None,
        dit_mode="standard",
        fidelity=None,
        lora_bases=(),
        lora_adapters=None,
        lazy_dit=False,
    ):
        self.cards, self.root = cards, root
        self.lazy_dit = lazy_dit
        self.lora_bases, self.lora_adapters = frozenset(lora_bases), dict(
            lora_adapters or {}
        )
        self.dit_mode, self.fidelity = dit_mode, fidelity
        self.dit_checkpoints = (
            dict(dit_checkpoints)
            if dit_checkpoints is not None
            else build_dit_checkpoint_paths(root, checkpoint)
        )
        self.workers = {}
        self.busy, self.paused = set(), set(cards)
        self.next = 0
        self.cv = threading.Condition()
        self.control = threading.Lock()
        self.stopping = False

    def health(self):
        with self.cv:
            return {
                str(card): (
                    ("draining" if card in self.busy else "paused")
                    if card in self.paused
                    else ("busy" if card in self.busy else "ready")
                )
                for card in self.cards
            }

    def resume(self, card):
        with self.control:
            with self.cv:
                if self.stopping:
                    raise Unavailable("server is shutting down")
                if card not in self.paused:
                    return
                if card in self.busy:
                    raise Unavailable(f"card {card} has not been released")
                retained = self.workers.get(card)
            # A failed close quarantines the old handle. Retry its cleanup before
            # creating anything new; never overlap two workers on the same card.
            if retained is not None:
                retained.close(graceful=True)
                ensure_idle(card)
                with self.cv:
                    del self.workers[card]
            if self.lazy_dit:
                worker = CardProcess(
                    card,
                    self.root,
                    self.dit_checkpoints,
                    self.dit_mode,
                    self.fidelity,
                    self.lora_bases,
                    self.lora_adapters,
                    lazy_dit=True,
                )
            elif self.lora_adapters:
                worker = CardProcess(
                    card,
                    self.root,
                    self.dit_checkpoints,
                    self.dit_mode,
                    self.fidelity,
                    self.lora_bases,
                    self.lora_adapters,
                )
            elif self.dit_mode == "standard" and self.fidelity is None:
                worker = CardProcess(card, self.root, self.dit_checkpoints)
            else:
                worker = CardProcess(
                    card, self.root, self.dit_checkpoints, self.dit_mode, self.fidelity
                )
            with self.cv:
                self.workers[card] = worker
                self.paused.remove(card)
                self.cv.notify_all()

    def pause(self, card):
        with self.control:
            with self.cv:
                self.paused.add(card)
                self.cv.notify_all()
                self.cv.wait_for(lambda: card not in self.busy)
                worker = self.workers.get(card)
            if worker is not None:
                worker.close(graceful=True)
                with self.cv:
                    del self.workers[card]
            # Success means the child exited and no holder is visible,
            # not just "no requests".
            ensure_idle(card)

    def check_device_available(self, card):
        """Fail fast for an explicit route that is already paused or stopping."""
        with self.cv:
            if self.stopping:
                raise Unavailable("server is shutting down")
            if card in self.paused:
                raise Unavailable(f"card {card} is paused")

    def dispatch_checkpoint(self, job, alias, device=None, lora_stack=()):
        if alias not in self.dit_checkpoints:
            raise InvalidDiTCheckpoint("unknown DiT checkpoint alias")
        if self.lora_adapters:
            return self.dispatch((*job, alias, lora_stack), device=device)
        if lora_stack:
            raise InvalidLoRA("LoRA is disabled")
        return self.dispatch((*job, alias), device=device)

    def dispatch(self, job, device=None):
        with self.cv:
            if device is not None:
                if device not in self.cards:
                    raise ValueError(f"device {device} is not configured")
                while True:
                    if self.stopping:
                        raise Unavailable("server is shutting down")
                    if device in self.paused:
                        raise Unavailable(f"card {device} is paused")
                    if device not in self.busy:
                        card = device
                        worker = self.workers[card]
                        self.busy.add(card)
                        break
                    self.cv.wait()
            else:
                while True:
                    if self.stopping or all(card in self.paused for card in self.cards):
                        raise Unavailable("no playground card available")
                    card = None
                    for offset in range(len(self.cards)):
                        index = (self.next + offset) % len(self.cards)
                        candidate = self.cards[index]
                        if candidate not in self.paused and candidate not in self.busy:
                            card = candidate
                            self.next = (index + 1) % len(self.cards)
                            break
                    if card is not None:
                        self.busy.add(card)
                        worker = self.workers[card]
                        break
                    self.cv.wait()
        try:
            result = worker.run(job)
            if isinstance(job, tuple) and len(job) >= 4 and isinstance(result, dict):
                result["dit_checkpoint"] = job[3]
                if self.lora_adapters:
                    stack = job[4] if len(job) >= 5 else ()
                    result["lora_stack"] = [
                        {"id": name, "strength": strength} for name, strength in stack
                    ]
            return result
        except (InvalidSnapRef, InvalidLoRA, InvalidDiTCheckpoint):
            raise
        except Exception:
            with self.cv:
                self.paused.add(card)
            worker.close()
            with self.cv:
                del self.workers[card]
            raise
        finally:
            with self.cv:
                self.busy.remove(card)
                self.cv.notify_all()

    def close(self):
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
        for card in self.cards:
            try:
                self.pause(card)
            except Exception as exc:  # noqa: BLE001 — continue closing other workers
                print(f"Shutdown: {exc}", flush=True)


def control_request(port, token_file, card, action):
    try:
        token = token_file.read_text().strip()
    except FileNotFoundError:
        print(f"No control token at {token_file}; is the playground running?")
        return 1
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=RUN_TIMEOUT + 60)
    try:
        conn.request(
            "POST",
            f"/control/card{card}/{action}",
            headers={"Authorization": f"Bearer {token}"},
        )
        response = conn.getresponse()
        print(response.read().decode())
        return 0 if response.status == 200 else 1
    finally:
        conn.close()


def resolve_dit_checkpoint_alias(request, checkpoint_paths):
    value = request.get("dit_checkpoint")
    if value is None or (isinstance(value, str) and not value.strip()):
        return "default"
    validate_dit_checkpoint_alias(value)
    if value not in checkpoint_paths:
        raise InvalidDiTCheckpoint("unknown DiT checkpoint alias")
    return value


def resolve_device(request, cards):
    """Return a configured Linux device index, or None for round-robin routing."""
    value = request.get("device")
    if value is None:
        return None
    if type(value) is not int or value not in (0, 1):
        raise ValueError("device must be a Linux device index (0 or 1)")
    if value not in cards:
        raise ValueError(f"device {value} is not configured")
    return value


def read_json_request(handler):
    if handler.headers.get("Transfer-Encoding") is not None:
        raise ValueError("transfer-encoded requests are not supported")
    content_length = handler.headers.get("Content-Length", "")
    if (
        not content_length
        or not content_length.isascii()
        or not content_length.isdigit()
    ):
        raise ValueError("invalid request size")
    size = int(content_length)
    if not 0 < size <= MAX_REQUEST_BYTES:
        raise ValueError("invalid request size")
    body = handler.rfile.read(size)
    if len(body) != size:
        raise ValueError("incomplete request body")
    request = json.loads(body)
    if not isinstance(request, dict):
        raise ValueError("expected a JSON object")
    return request


def catalog_display_label(label, fallback):
    """Bound display text, allowing only relative slash-separated labels.

    Match the picker/proxy policy. IDs alone select files; labels are never paths.
    Validate before shortening so a hidden traversal/control suffix cannot pass.
    """
    if (
        not isinstance(label, str)
        or not label
        or label != label.strip()
        or any(ord(c) < 32 or ord(c) == 127 or c in "\\\\:" for c in label)
        or any(part in ("", ".", "..") for part in label.split("/"))
    ):
        return fallback
    if len(label) <= 180:
        return label
    return label[:180].rstrip("/ .") or fallback


def make_handler(
    router,
    state,
    cards,
    token,
    adapter_dir,
    dit_checkpoints=None,
    dit_checkpoint_options=None,
):
    if dit_checkpoints is None:
        dit_checkpoints = getattr(
            router, "dit_checkpoints", {"default": None, "base": None}
        )
    dit_checkpoints = dict(dit_checkpoints)
    lora_adapters = dict(getattr(router, "lora_adapters", {}))
    lora_labels = dict(getattr(router, "lora_labels", {}))
    lora_presets = dict(getattr(router, "lora_presets", {}))
    lora_bases = frozenset(getattr(router, "lora_bases", ()))
    dit_mode = getattr(router, "dit_mode", "standard")
    if dit_checkpoint_options is None:
        dit_checkpoint_options = [
            {
                "id": alias,
                "label": {"default": "Default", "base": "Base"}.get(alias, alias),
            }
            for alias in dit_checkpoints
        ]
    else:
        dit_checkpoint_options = [
            {
                **option,
                "label": catalog_display_label(option.get("label"), option["id"]),
            }
            for option in dit_checkpoint_options
        ]

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok", "devices": router.health()})
            elif self.path == "/v1/dit-checkpoints":
                self.reply(
                    200,
                    {
                        "default": "default",
                        "checkpoints": list(dit_checkpoints),
                        "options": dit_checkpoint_options,
                    },
                )
            elif self.path == "/v1/loras":
                options = []
                for name, path in lora_adapters.items():
                    label = catalog_display_label(
                        lora_labels.get(name, Path(path).name), name
                    )
                    option = {"id": name, "label": label}
                    steps = lora_presets.get(name)
                    if type(steps) is int and 1 <= steps <= 100:
                        option["acceleration_steps"] = steps
                    options.append(option)
                self.reply(
                    200,
                    {
                        "adapters": list(lora_adapters),
                        "bases": sorted(lora_bases),
                        "options": options,
                        "max_stack": 4,
                        "strength_range": [-4, 4],
                    },
                )
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            route = self.path.split("/")
            if (
                len(route) == 4
                and route[1] == "control"
                and route[2] in ("card0", "card1")
                and route[3] in ("pause", "resume")
            ):
                card = int(route[2][-1])
                if not secrets.compare_digest(
                    self.headers.get("Authorization", "").encode(),
                    f"Bearer {token}".encode(),
                ):
                    self.reply(403, {"error": "invalid control token"})
                elif card not in cards:
                    self.reply(404, {"error": f"card {card} not configured"})
                else:
                    try:
                        (router.pause if route[3] == "pause" else router.resume)(card)
                    except Exception as exc:  # noqa: BLE001 — HTTP control boundary
                        self.reply(503, {"error": str(exc), "devices": router.health()})
                    else:
                        self.reply(200, {"devices": router.health()})
                return
            if self.path != "/v1/images/generations":
                self.reply(404, {"error": "not found"})
                return
            try:
                request = read_json_request(self)
                device = resolve_device(request, cards)
                if device is not None and hasattr(router, "check_device_available"):
                    router.check_device_available(device)
                positive, negative, job_args = request_args(request)
                checkpoint_alias = resolve_dit_checkpoint_alias(
                    request, dit_checkpoints
                )
                snapref = snapref_args(request.get("snapref"), adapter_dir, job_args[0])
                lora_stack = resolve_lora_stack(
                    request.get("lora_stack"),
                    checkpoint_alias,
                    lora_bases,
                    lora_adapters,
                    snapref=snapref,
                    dit_mode=dit_mode,
                )
                if "fidelity" in request:
                    raise ValueError("per-request fidelity is not supported")
            except Unavailable as exc:
                self.reply(503, {"error": str(exc)})
                return
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                OverflowError,
            ) as exc:
                self.close_connection = True
                self.reply(400, {"error": str(exc)})
                return
            try:
                job = (job_args, state["encoder"].pair(positive, negative), snapref)
                if hasattr(router, "dispatch_checkpoint"):
                    options = {}
                    if device is not None:
                        options["device"] = device
                    if lora_adapters:
                        options["lora_stack"] = lora_stack
                    result = router.dispatch_checkpoint(
                        job, checkpoint_alias, **options
                    )
                elif device is None:
                    result = router.dispatch(job)
                else:
                    result = router.dispatch(job, device=device)
            except (InvalidSnapRef, InvalidLoRA, InvalidDiTCheckpoint) as exc:
                self.reply(400, {"error": str(exc)})
            except Unavailable as exc:
                self.reply(503, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 — HTTP fault boundary
                self.log_error("generation failed: %s", exc)
                self.reply(500, {"error": "generation failed; see server log"})
            else:
                self.reply(200, result)

    return Handler


def build_arg_parser():
    """Build the CLI so option behavior is testable without starting a server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "DiT weights, one .safetensors or a dir of them, in place of --model's "
            "transformer/ (a ComfyUI-style single file loads); text encoder, VAE and "
            "tokenizer still come from --model"
        ),
    )
    parser.add_argument(
        "--dit-checkpoint",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "trusted DiT checkpoint alias/path; repeatable; 'default' and 'base' are"
            " reserved"
        ),
    )
    parser.add_argument(
        "--dit-checkpoint-dir",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help=(
            "explicitly trusted directory to scan for .safetensors (repeatable; e.g."
            " ComfyUI shared/models/types/diffusion_models and/or checkpoints); only"
            " explicit roots are scanned; candidates may not match supported MOSS"
            " layouts; file symlinks in these admin roots may point outside them unless"
            " --no-trust-dit-checkpoint-symlinks is given"
        ),
    )
    parser.add_argument(
        "--trust-dit-checkpoint-symlinks",
        action="store_true",
        dest="trust_dit_checkpoint_symlinks",
        help=(
            "backwards-compatible alias for the default: admit .safetensors file "
            "symlinks inside configured --dit-checkpoint-dir roots whose targets live "
            "outside every root (e.g. ComfyUI/Hugging Face cache blobs)"
        ),
    )
    parser.add_argument(
        "--no-trust-dit-checkpoint-symlinks",
        action="store_false",
        dest="trust_dit_checkpoint_symlinks",
        help=(
            "strict policy: skip .safetensors file symlinks whose targets are "
            "outside all configured --dit-checkpoint-dir roots"
        ),
    )
    parser.set_defaults(trust_dit_checkpoint_symlinks=True)
    parser.add_argument(
        "--no-shared-model-defaults",
        action="store_true",
        help="ignore optional KOHAKU_TT_* discovery environment variables",
    )
    parser.add_argument(
        "--lora-dir",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="trusted ordinary LoRA discovery root; repeatable; bounded recursive scan",
    )
    parser.add_argument(
        "--no-trust-lora-symlinks",
        action="store_false",
        dest="trust_lora_symlinks",
        default=True,
        help="skip discovered LoRA file symlinks outside configured LoRA roots",
    )
    parser.add_argument(
        "--lora-base",
        action="append",
        default=[],
        metavar="DIT_ALIAS",
        help=(
            "explicitly mark a trusted native SFT DiT alias eligible for ordinary LoRA"
        ),
    )
    parser.add_argument(
        "--lora",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="register an immutable trusted ordinary LoRA under an opaque ID",
    )
    parser.add_argument(
        "--lora-preset",
        action="append",
        default=[],
        metavar="ID=STEPS",
        help=(
            "declare a trusted acceleration adapter preset: CFG 1 and 1-100 steps"
            " (repeatable)"
        ),
    )
    parser.add_argument("--dit-mode", choices=("standard",), default="standard")
    parser.add_argument(
        "--lazy-dit",
        action="store_true",
        help="load each card's DiT on its first render instead of startup/resume",
    )
    parser.add_argument(
        "--fidelity",
        choices=("HiFi2", "LoFi"),
        help="per-worker inference math fidelity",
    )
    parser.add_argument(
        "--devices",
        help="Linux device indexes, e.g. 0,1; default: TT_VISIBLE_DEVICES or 0",
    )
    parser.add_argument(
        "--start-paused",
        type=int,
        choices=(0, 1),
        action="append",
        default=[],
        help="leave this configured device unopened at startup; repeatable",
    )
    parser.add_argument("--port", default=8003, type=int)
    parser.add_argument(
        "--snapref-adapter-dir",
        type=Path,
        help="allow SnapRef adapters from this trusted directory by filename only",
    )
    parser.add_argument(
        "--control-file",
        type=Path,
        help=(
            "live server's private control token; default:"
            " ~/.cache/kohaku-moss-PORT.token"
        ),
    )
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--pause-card", type=int, choices=(0, 1))
    control.add_argument("--resume-card", type=int, choices=(0, 1))
    control.add_argument(
        "--pause-card0",
        action="store_const",
        const=0,
        dest="pause_card",
        help=argparse.SUPPRESS,
    )
    control.add_argument(
        "--resume-card0",
        action="store_const",
        const=0,
        dest="resume_card",
        help=argparse.SUPPRESS,
    )
    return parser


def configure_lora_defaults(
    args, checkpoint_paths, checkpoint_options, home=None, labels_out=None
):
    """Merge registrations with bounded generic discovery, retaining base opt-in."""
    discovered, options = build_dit_checkpoint_catalog(
        {},
        args.lora_dir,
        trust_external_symlinks=args.trust_lora_symlinks,
        validator=inspect_lora_adapter,
    )
    specs = list(args.lora)
    discovered_ids = set()
    explicit_names = {spec.split("=", 1)[0] for spec in specs}
    explicit_paths = {
        Path(spec.split("=", 1)[1]).expanduser().resolve()
        for spec in specs
        if "=" in spec
    }
    for option in options:
        name = option["id"]
        if name not in discovered or discovered[name] in explicit_paths:
            continue
        if name in explicit_names:
            raise InvalidLoRA("discovered LoRA ID collides with explicit registration")
        specs.append(f"{name}={discovered[name]}")
        discovered_ids.add(name)
        explicit_paths.add(discovered[name])
        if labels_out is not None:
            labels_out[name] = option["label"]
    if labels_out is not None:
        for spec in args.lora:
            if "=" in spec:
                name, raw = spec.split("=", 1)
                labels_out[name] = Path(raw).name
    # Discovery checked the public .safetensors suffix, including cache links.
    return register_loras(
        args.lora_base, specs, checkpoint_paths, discovered_ids=discovered_ids
    )


def inspect_lora_adapter(path, model_root=None):
    """Bounded headers and scalar alpha using the loader's ordinary LoRA contract."""
    inspect_tensor_file(path)
    from dit import validate_lora_headers
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as tensors:
        validate_lora_headers(tensors, Path(path))
    return "standard"


def infer_lora_presets(labels):
    """Only acceleration-marked filenames with one consistent explicit step count.

    Ordinary filenames and conflicting counts provide no scheduling advice. Explicit
    administrator presets may always override these conservative discovery hints.
    """
    result = {}
    for name, label in labels.items():
        filename = Path(label).stem.lower()
        if not re.search(
            r"(?:^|[_."
            r" -])(?:turbo|lightning|acceleration|distill|distilled)(?:$|[_. -])",
            filename,
        ):
            continue
        counts = {
            int(match)
            for pattern in (
                r"(?<![a-z0-9])([0-9]+)[ _-]*steps?(?![a-z0-9])",
                r"(?<![a-z0-9])steps?[ _-]*([0-9]+)(?![a-z0-9])",
            )
            for match in re.findall(pattern, filename)
        }
        if len(counts) == 1 and 1 <= next(iter(counts)) <= 100:
            result[name] = next(iter(counts))
    return result


def parse_lora_presets(specs, adapters):
    """Validate administrator-declared presets against the registered catalog."""
    result = {}
    for spec in specs:
        name, sep, steps = spec.partition("=")
        if (
            not sep
            or name not in adapters
            or name in result
            or re.fullmatch(r"[0-9]{1,3}", steps, flags=re.ASCII) is None
            or not 1 <= int(steps) <= 100
        ):
            raise ValueError(
                f"invalid --lora-preset {spec!r}: expected registered ID=STEPS (1-100),"
                " once per ID"
            )
        result[name] = int(steps)
    return result


@contextlib.contextmanager
def control_token_file(path, token):
    """Publish only complete tokens; keep the inode pinned until cleanup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise OSError(f"refusing control file symlink: {path}")
    payload = (token + "\n").encode("ascii")
    fd, name = tempfile.mkstemp(dir=path.parent)
    staging = Path(name)
    try:
        os.fchmod(fd, 0o600)
        if os.write(fd, payload) != len(payload):
            raise OSError("short control token write")
        staging.replace(path)
        yield
    finally:
        try:
            # Check both names even if interrupted during the atomic rename.
            owned = os.fstat(fd)
            with contextlib.suppress(FileNotFoundError):
                if os.path.samestat(owned, staging.lstat()):
                    staging.unlink()
            with contextlib.suppress(FileNotFoundError):
                if (
                    token
                    and os.pread(fd, len(payload) + 1, 0) == payload
                    and os.path.samestat(owned, path.lstat())
                ):
                    path.unlink()
        finally:
            os.close(fd)


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    token_file = (
        args.control_file or Path.home() / ".cache" / f"kohaku-moss-{args.port}.token"
    )
    if args.pause_card is not None:
        return control_request(args.port, token_file, args.pause_card, "pause")
    if args.resume_card is not None:
        return control_request(args.port, token_file, args.resume_card, "resume")
    if args.model is None:
        parser.error("--model is required when serving")
    apply_shared_model_defaults(args)
    if args.checkpoint is not None and not args.checkpoint.exists():
        parser.error(f"--checkpoint: no such file or dir: {args.checkpoint}")
    try:
        checkpoint_paths = build_dit_checkpoint_paths(
            args.model, args.checkpoint, args.dit_checkpoint
        )
        checkpoint_paths, checkpoint_options = build_dit_checkpoint_catalog(
            checkpoint_paths,
            args.dit_checkpoint_dir,
            trust_external_symlinks=args.trust_dit_checkpoint_symlinks,
            model_root=args.model,
        )
        lora_labels = {}
        lora_bases, lora_adapters = configure_lora_defaults(
            args, checkpoint_paths, checkpoint_options, labels_out=lora_labels
        )
        lora_presets = infer_lora_presets(lora_labels)
        lora_presets.update(parse_lora_presets(args.lora_preset, lora_adapters))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for alias, path in checkpoint_paths.items():
        if alias not in ("default", "base") and not Path(path).exists():
            parser.error(f"--dit-checkpoint {alias}: no such file or dir: {path}")
    if args.snapref_adapter_dir is not None and not args.snapref_adapter_dir.is_dir():
        parser.error(
            f"--snapref-adapter-dir: no such directory: {args.snapref_adapter_dir}"
        )
    try:
        cards = tuple(
            map(
                int,
                (args.devices or os.environ.get("TT_VISIBLE_DEVICES") or "0").split(
                    ","
                ),
            )
        )
    except ValueError:
        parser.error("--devices must be 0, 1, or 0,1")
    if len(cards) != len(set(cards)) or not set(cards) <= {0, 1}:
        parser.error("--devices must be unique Linux device indexes 0 and/or 1")
    if not set(args.start_paused) <= set(cards):
        parser.error("--start-paused must name a configured device")
    starting = tuple(card for card in cards if card not in args.start_paused)
    router = Router(
        cards,
        args.model,
        args.checkpoint,
        dit_checkpoints=checkpoint_paths,
        dit_mode=args.dit_mode,
        fidelity=args.fidelity,
        lazy_dit=args.lazy_dit,
        lora_bases=lora_bases,
        lora_adapters=lora_adapters,
    )
    token = secrets.token_urlsafe(32)

    router.lora_labels = lora_labels
    router.lora_presets = lora_presets
    state = {"encoder": None}
    Handler = make_handler(
        router,
        state,
        cards,
        token,
        args.snapref_adapter_dir,
        checkpoint_paths,
        checkpoint_options,
    )

    server = None
    cleanup = contextlib.ExitStack()
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def stop_server(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_server)
    try:
        for card in starting:
            ensure_idle(card)
        print("Loading shared CPU text encoder…", flush=True)
        # The HTTP parent is CPU-only, including at import.
        os.environ["TT_VISIBLE_DEVICES"] = ""
        os.environ.pop("TT_METAL_VISIBLE_DEVICES", None)
        state["encoder"] = PromptEncoder(args.model)
        print(f"DiT weights: {checkpoint_paths['default']}", flush=True)
        for card in starting:
            components = "VAE (DiT deferred)" if args.lazy_dit else "DiT/VAE"
            print(f"Loading {components} on device index {card}…", flush=True)
            router.resume(card)
        # Bind/listen only once all startup components are ready. Previously
        # clients could connect and then hang throughout model initialization.
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
        cleanup.enter_context(control_token_file(token_file, token))
        print(f"Ready at http://127.0.0.1:{args.port}; devices={cards}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # Ignore repeated termination while draining children and removing our token.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            try:
                router.close()
            finally:
                if server is not None:
                    server.server_close()
        finally:
            try:
                cleanup.close()
            finally:
                signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
