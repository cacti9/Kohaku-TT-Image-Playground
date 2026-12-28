"""CPU-only tests for the MOSS server's shared-folder DiT picker catalog."""

import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "examples" / "06_moss_image")
)
import serve


def _standard(path):
    header = json.dumps(
        {"weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0")


def _catalog(model_root, *roots, **kwargs):
    paths = serve.build_dit_checkpoint_paths(
        model_root, specs=["manual=/private/admin/path.safetensors"]
    )
    # These scan/alias tests use minimal tensor files, not model checkpoints.
    # Real loader-schema acceptance/rejection is covered by lifecycle CPU tests.
    kwargs.setdefault("validator", lambda path, root: serve.inspect_tensor_file(path))
    return serve.build_dit_checkpoint_catalog(paths, roots, **kwargs)


def test_unset_roots_do_not_scan(tmp_path, monkeypatch):
    def unexpected_scan(_path):
        pytest.fail("unset picker roots must not scan the filesystem")

    monkeypatch.setattr(serve.os, "scandir", unexpected_scan)
    paths, options = _catalog(tmp_path)
    assert list(paths) == ["default", "base", "manual"]
    assert [option["id"] for option in options] == ["default", "base", "manual"]


def test_catalog_file_aliases_are_stable_opaque_and_relative(tmp_path):
    root = tmp_path / "diffusion_models"
    model_dir = root / "artist"
    model_dir.mkdir(parents=True)
    checkpoint = model_dir / "style.safetensors"
    _standard(checkpoint)

    first_paths, first_options = _catalog(tmp_path, root)
    second_paths, second_options = _catalog(tmp_path, root)
    discovered = first_options[3]
    alias = discovered["id"]

    assert first_options == second_options
    assert alias == next(
        option["id"]
        for option in second_options
        if option["label"] == "artist/style.safetensors"
    )
    assert alias.startswith("file-") and 1 <= len(alias) <= 64
    assert alias in first_paths and first_paths[alias] == checkpoint.resolve()
    assert discovered["label"] == "artist/style.safetensors"
    assert str(root) not in discovered["label"]
    assert str(root) not in alias
    assert len([option for option in first_options if option["id"] == alias]) == 1


def test_catalog_confinement_and_file_symlink_policy(tmp_path):
    root = tmp_path / "shared" / "diffusion_models"
    root.mkdir(parents=True)
    _standard(root / "real.safetensors")
    outside = tmp_path / "cache" / "cached.safetensors"
    outside.parent.mkdir()
    _standard(outside)
    (root / "inside-link.safetensors").symlink_to(root / "real.safetensors")
    (root / "external-link.safetensors").symlink_to(outside)
    external_dir = tmp_path / "cache" / "folder"
    external_dir.mkdir()
    _standard(external_dir / "hidden.safetensors")
    (root / "directory-link").symlink_to(external_dir, target_is_directory=True)
    (root / "directory.safetensors").symlink_to(external_dir, target_is_directory=True)

    # Default: an explicitly configured admin root admits external file links,
    # but symlinked directories are never traversed or treated as files.
    paths, options = _catalog(tmp_path, root)
    labels = {option["label"] for option in options}
    assert "real.safetensors" in labels
    assert "inside-link.safetensors" in labels
    assert "external-link.safetensors" in labels
    assert "hidden.safetensors" not in " ".join(labels)
    assert "directory-link/hidden.safetensors" not in labels
    default_alias = next(
        option["id"]
        for option in options
        if option["label"] == "external-link.safetensors"
    )
    assert paths[default_alias] == outside.resolve()

    strict_paths, strict_options = _catalog(
        tmp_path,
        root,
        trust_external_symlinks=False,
    )
    strict_labels = {option["label"] for option in strict_options}
    assert "external-link.safetensors" not in strict_labels
    assert "inside-link.safetensors" in strict_labels
    assert "directory-link/hidden.safetensors" not in strict_labels

    trusted_paths, trusted_options = _catalog(
        tmp_path,
        root,
        trust_external_symlinks=True,
    )
    trusted_alias = next(
        option["id"]
        for option in trusted_options
        if option["label"] == "external-link.safetensors"
    )
    assert trusted_paths[trusted_alias] == outside.resolve()
    assert trusted_paths == paths and trusted_options == options

    approved_paths, approved_options = _catalog(
        tmp_path,
        root,
        outside.parent,
        trust_external_symlinks=False,
    )
    approved_alias = next(
        option["id"]
        for option in approved_options
        if option["label"] == "external-link.safetensors"
    )
    assert approved_paths[approved_alias] == outside.resolve()


def test_opt_in_external_symlink_accepts_suffixless_cache_blob(tmp_path):
    root = tmp_path / "shared" / "diffusion_models"
    root.mkdir(parents=True)
    blob = tmp_path / "cache" / "blobs" / "7c0d9f"
    blob.parent.mkdir(parents=True)
    _standard(blob)
    (root / "cached-model.safetensors").symlink_to(blob)

    default_paths, default_options = _catalog(tmp_path, root)
    default_alias = next(
        option["id"]
        for option in default_options
        if option["label"] == "cached-model.safetensors"
    )
    assert default_paths[default_alias] == blob.resolve()

    _untrusted_paths, untrusted_options = _catalog(
        tmp_path,
        root,
        trust_external_symlinks=False,
    )
    assert "cached-model.safetensors" not in {
        option["label"] for option in untrusted_options
    }

    trusted_paths, trusted_options = _catalog(
        tmp_path,
        root,
        trust_external_symlinks=True,
    )
    alias = next(
        option["id"]
        for option in trusted_options
        if option["label"] == "cached-model.safetensors"
    )
    assert trusted_paths[alias] == blob.resolve()


def test_scan_depth_and_entry_limits_are_enforced(tmp_path, monkeypatch):
    root = tmp_path / "models"
    shallow = root / "one" / "two"
    deep = shallow / "three"
    deep.mkdir(parents=True)
    _standard(shallow / "at-limit.safetensors")
    _standard(deep / "too-deep.safetensors")
    monkeypatch.setattr(serve, "DIT_PICKER_MAX_DEPTH", 2)

    _paths, options = _catalog(tmp_path, root)
    labels = {option["label"] for option in options}
    assert "one/two/at-limit.safetensors" in labels
    assert "one/two/three/too-deep.safetensors" not in labels

    monkeypatch.setattr(serve, "DIT_PICKER_MAX_ENTRIES", 1)
    with pytest.raises(ValueError, match="entry limit"):
        _catalog(tmp_path, root)


def test_legacy_listing_fields_options_privacy_and_request_alias_routing(tmp_path):
    root = tmp_path / "shared" / "diffusion_models"
    root.mkdir(parents=True)
    _standard(root / "candidate.safetensors")
    paths, options = _catalog(tmp_path, root)
    alias = next(
        option["id"] for option in options if option["label"] == "candidate.safetensors"
    )

    class Router:
        dit_checkpoints = paths

        def health(self):
            return {"0": "ready"}

        def dispatch_checkpoint(self, job, selected):
            self.dispatched = (job, selected)
            return {"dit_checkpoint": selected}

    handler = serve.make_handler(
        Router(), {"encoder": None}, (0,), "token", None, paths, options
    )

    class FakeRequest:
        path = "/v1/dit-checkpoints"

        def reply(self, status, data):
            self.status, self.data = status, data

    response = FakeRequest()
    handler.do_GET(response)
    assert response.status == 200
    assert response.data["default"] == "default"
    assert response.data["checkpoints"] == list(paths)
    assert response.data["options"] == options
    assert {option["id"] for option in response.data["options"]} >= {
        "default",
        "base",
        "manual",
        alias,
    }
    serialized = str(response.data)
    assert str(root) not in serialized
    assert "/private/admin/path.safetensors" not in serialized

    selected = serve.resolve_dit_checkpoint_alias({"dit_checkpoint": alias}, paths)
    router = Router()
    result = router.dispatch_checkpoint(("mock-job",), selected)
    assert selected == alias
    assert result["dit_checkpoint"] == alias
    assert router.dispatched == (("mock-job",), alias)
    assert serve.resolve_dit_checkpoint_alias({}, paths) == "default"
    with pytest.raises(serve.InvalidDiTCheckpoint, match="unknown"):
        serve.resolve_dit_checkpoint_alias(
            {"dit_checkpoint": "file-not-configured"}, paths
        )


def test_generated_alias_collision_is_detected(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    _standard(root / "one.safetensors")
    _standard(root / "two.safetensors")
    monkeypatch.setattr(
        serve, "_file_checkpoint_alias", lambda *_args: "file-collision"
    )
    with pytest.raises(ValueError, match="collision"):
        _catalog(tmp_path, root)
