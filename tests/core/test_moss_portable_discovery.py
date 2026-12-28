"""Synthetic CPU-only portable root, validation and scheduling regressions."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file

SOURCE = Path(__file__).parents[2] / "examples/06_moss_image/serve.py"
spec = importlib.util.spec_from_file_location("portable_server", SOURCE)
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


@pytest.fixture(autouse=True)
def moss_import_path(monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE.parent))


def adapter(path):
    save_file(
        {
            "diffusion_model.layers.0.proj.q.lora_down.weight": torch.zeros(1, 2),
            "diffusion_model.layers.0.proj.q.lora_up.weight": torch.zeros(2, 1),
            "diffusion_model.layers.0.proj.q.alpha": torch.tensor(1.0),
        },
        path,
        metadata={"base": "OpenMOSS-Team/MOSS-Image-SFT", "rank": "1"},
    )


def test_environment_roots_are_opt_in_and_cli_wins(tmp_path, monkeypatch):
    for variable in (
        "KOHAKU_TT_DIT_DIRS",
        "KOHAKU_TT_LORA_DIRS",
        "KOHAKU_TT_SNAPREF_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)
    parser = serve.build_arg_parser()
    args = parser.parse_args([])
    before = vars(args).copy()
    serve.apply_shared_model_defaults(args, home=tmp_path)
    assert vars(args) == before
    monkeypatch.setenv(
        "KOHAKU_TT_DIT_DIRS",
        os.pathsep.join([str(tmp_path / "a"), str(tmp_path / "b")]),
    )
    monkeypatch.setenv("KOHAKU_TT_LORA_DIRS", str(tmp_path / "loras"))
    monkeypatch.setenv("KOHAKU_TT_SNAPREF_DIR", str(tmp_path / "refs"))
    serve.apply_shared_model_defaults(args)
    assert args.dit_checkpoint_dir == [tmp_path / "a", tmp_path / "b"]
    assert args.lora_dir == [tmp_path / "loras"]
    assert args.snapref_adapter_dir == tmp_path / "refs"
    cli = parser.parse_args(
        [
            "--dit-checkpoint-dir",
            "cli",
            "--lora-dir",
            "cli",
            "--snapref-adapter-dir",
            "cli",
        ]
    )
    serve.apply_shared_model_defaults(cli)
    assert cli.dit_checkpoint_dir == cli.lora_dir == [Path("cli")]
    assert cli.snapref_adapter_dir == Path("cli")
    disabled = parser.parse_args(["--no-shared-model-defaults"])
    serve.apply_shared_model_defaults(disabled)
    assert disabled.dit_checkpoint_dir == disabled.lora_dir == []
    assert disabled.snapref_adapter_dir is None


def test_discovered_and_explicit_stacks_keep_base_opt_in(tmp_path):
    root = tmp_path / "loras"
    root.mkdir()
    adapter(root / "turbo-8steps.safetensors")
    adapter(root / "ordinary.safetensors")
    base = tmp_path / "base"
    base.mkdir()
    args = serve.build_arg_parser().parse_args(
        ["--lora-dir", str(root), "--lora-base", "base"]
    )
    labels = {}
    bases, adapters = serve.configure_lora_defaults(
        args, {"base": base}, [], labels_out=labels
    )
    assert bases == {"base"} and len(adapters) == 2
    assert set(labels.values()) == {"turbo-8steps.safetensors", "ordinary.safetensors"}
    hints = serve.infer_lora_presets(labels)
    assert list(hints.values()) == [8]
    stack = [{"id": name, "strength": 1} for name in adapters]
    assert len(serve.resolve_lora_stack(stack, "base", bases, adapters)) == 2
    with pytest.raises(serve.InvalidLoRA):
        serve.resolve_lora_stack(stack, "other", bases, adapters)
    with pytest.raises(serve.InvalidLoRA):
        serve.resolve_lora_stack(stack, "base", bases, adapters, snapref={})
    args.lora = [f"chosen={root / 'ordinary.safetensors'}"]
    _, merged = serve.configure_lora_defaults(args, {"base": base}, [])
    assert len(merged) == 2 and "chosen" in merged
    args.lora_base = []
    with pytest.raises(serve.InvalidLoRA, match="configured together"):
        serve.configure_lora_defaults(args, {"base": base}, [])


def test_discovered_lora_symlinks_are_bounded_and_deduplicated(tmp_path):
    root = tmp_path / "loras"
    root.mkdir()
    blob = tmp_path / "blob"
    adapter(blob)
    (root / "link.safetensors").symlink_to(blob)
    (root / "second.safetensors").symlink_to(blob)
    (root / "loop").symlink_to(root, target_is_directory=True)
    (root / "dangling.safetensors").symlink_to(tmp_path / "missing")
    base = tmp_path / "base"
    base.mkdir()
    args = serve.build_arg_parser().parse_args(
        ["--lora-dir", str(root), "--lora-base", "base"]
    )
    assert len(serve.configure_lora_defaults(args, {"base": base}, [])[1]) == 1
    args.lora = [f"explicit={blob}"]
    with pytest.raises(serve.InvalidLoRA, match="safetensors"):
        serve.configure_lora_defaults(args, {"base": base}, [])
    args.lora = []
    args.trust_lora_symlinks = False
    args.lora_base = []
    assert serve.configure_lora_defaults(args, {}, []) == (frozenset(), {})


def test_discovery_rejects_wrong_payload_and_exhausted_budget(tmp_path, monkeypatch):
    save_file({"weight": torch.zeros(1)}, tmp_path / "not-lora.safetensors")
    save_file(
        {
            "x.lora_down.weight": torch.zeros(1, dtype=torch.int16),
            "x.lora_up.weight": torch.zeros(1),
        },
        tmp_path / "integer.safetensors",
    )
    (tmp_path / "bad.safetensors").write_bytes(b"bad")
    args = serve.build_arg_parser().parse_args(["--lora-dir", str(tmp_path)])
    assert serve.configure_lora_defaults(args, {}, []) == (frozenset(), {})
    monkeypatch.setattr(serve, "DIT_PICKER_MAX_ENTRIES", 1)
    with pytest.raises(ValueError, match="entry limit"):
        serve.configure_lora_defaults(args, {}, [])


def test_lora_header_bound_precedes_adapter_reader(tmp_path, monkeypatch):
    import struct

    import dit

    path = tmp_path / "oversized.safetensors"
    path.write_bytes(struct.pack("<Q", serve.DIT_HEADER_MAX_BYTES + 1))

    def unexpected(*args):
        pytest.fail("oversized headers must never reach the adapter reader")

    monkeypatch.setattr(dit, "validate_lora_headers", unexpected)
    with pytest.raises(ValueError, match="oversized safetensors header"):
        serve.inspect_lora_adapter(path)


def test_discovery_reads_only_scalar_alpha(tmp_path, monkeypatch):
    import dit

    path = tmp_path / "adapter.safetensors"
    adapter(path)
    original = dit.validate_lora_headers
    reads = []

    class ScalarOnly:
        def __init__(self, tensors):
            self.tensors = tensors

        def metadata(self):
            return self.tensors.metadata()

        def keys(self):
            return self.tensors.keys()

        def get_slice(self, key):
            return self.tensors.get_slice(key)

        def get_tensor(self, key):
            assert key.endswith(".alpha")
            reads.append(key)
            return self.tensors.get_tensor(key)

    monkeypatch.setattr(
        dit,
        "validate_lora_headers",
        lambda tensors, source: original(ScalarOnly(tensors), source),
    )
    assert serve.inspect_lora_adapter(path) == "standard"
    assert reads == ["diffusion_model.layers.0.proj.q.alpha"]


def test_discovery_logs_actionable_metadata_rejection(tmp_path, capsys):
    path = tmp_path / "wrong-base.safetensors"
    adapter(path)
    from safetensors import safe_open

    with safe_open(path, "pt", device="cpu") as tensors:
        keys = tensors.keys()
        data = {key: tensors.get_tensor(key) for key in keys}
    save_file(data, path, metadata={"base": "wrong"})
    args = serve.build_arg_parser().parse_args(["--lora-dir", str(tmp_path)])
    assert serve.configure_lora_defaults(args, {}, []) == (frozenset(), {})
    error = capsys.readouterr().err
    assert "wrong-base.safetensors" in error and "identify the SFT base" in error


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("turbo-4steps.safetensors", 4),
        ("lightning_8_step.safetensors", 8),
        ("distilled-12steps.safetensors", 12),
        ("ordinary-4steps.safetensors", None),
        ("turbo.safetensors", None),
        ("turbo-4steps-8steps.safetensors", None),
        ("turbo-0steps.safetensors", None),
        ("turbo-101steps.safetensors", None),
        ("noturbo-4steps.safetensors", None),
        ("turbo-4steps-4steps.safetensors", 4),
        ("turbo-step8.safetensors", 8),
        ("turbo-4steps-step8.safetensors", None),
    ],
)
def test_acceleration_hints_are_unambiguous(filename, expected):
    assert serve.infer_lora_presets({"id": filename}) == (
        {} if expected is None else {"id": expected}
    )


def test_discovered_checkpoint_switching_and_stack_residency(tmp_path, monkeypatch):
    # Dummy scheduling payload; real schema coverage lives in lifecycle tests.
    monkeypatch.setattr(serve, "inspect_dit_checkpoint", lambda *a: "standard")
    dit_root, lora_root = tmp_path / "dit", tmp_path / "loras"
    dit_root.mkdir()
    lora_root.mkdir()
    save_file({"weight": torch.zeros(2, 2)}, dit_root / "alternate.safetensors")
    adapter(lora_root / "ordinary.safetensors")
    paths, options = serve.build_dit_checkpoint_catalog({}, [dit_root])
    alias = next(option["id"] for option in options if option["id"] in paths)
    args = serve.build_arg_parser().parse_args(
        ["--lora-dir", str(lora_root), "--lora-base", alias]
    )
    bases, adapters = serve.configure_lora_defaults(args, paths, options)
    name, path = next(iter(adapters.items()))
    stack = serve.resolve_lora_stack(
        [{"id": name, "strength": 0.5}], alias, bases, adapters
    )
    worker_stack = tuple((key, strength, adapters[key]) for key, strength in stack)
    state = {"dit": None, "checkpoint_identity": None}
    events = []
    kwargs = dict(
        synchronize=lambda _: None,
        collect=lambda: None,
        preflight=lambda root, target, stack: events.append("preflight"),
        load_dit=lambda *a, **k: events.append(k) or object(),
    )
    assert serve.switch_worker_checkpoint(
        state, alias, paths, tmp_path, None, {}, lora_stack=worker_stack, **kwargs
    )
    assert events[0] == "preflight"
    assert events[1]["lora_stack"] == [(path, 0.5)]
    assert not serve.switch_worker_checkpoint(
        state, alias, paths, tmp_path, None, {}, lora_stack=worker_stack, **kwargs
    )
    assert serve.switch_worker_checkpoint(
        state, alias, paths, tmp_path, None, {}, **kwargs
    )
    assert "lora_stack" not in events[-1]


def test_explicit_preset_overrides_discovery_hint():
    hints = serve.infer_lora_presets({"id": "turbo-4steps.safetensors"})
    hints.update(serve.parse_lora_presets(["id=8"], {"id": Path("unused")}))
    assert hints == {"id": 8}
