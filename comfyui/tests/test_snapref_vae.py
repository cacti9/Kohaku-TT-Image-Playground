"""CPU tests for SnapRef reference-image preparation and Flux.2 VAE encoding."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
MOSS_EXAMPLE = ROOT / "examples" / "06_moss_image"
if str(MOSS_EXAMPLE) not in sys.path:
    sys.path.insert(0, str(MOSS_EXAMPLE))

import vae  # noqa: E402


class RecordingEncoder(nn.Module):
    """A tiny CPU stand-in to inspect preprocessing without model weights."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.images = []

    def forward(self, image):
        self.images.append(image.detach().clone())
        return torch.zeros(
            (1, 128, image.shape[-2] // 16, image.shape[-1] // 16),
            dtype=image.dtype,
            device=image.device,
        )


def test_transparency_is_white_composited_and_used_as_foreground():
    rgba = np.empty((32, 48, 4), dtype=np.uint8)
    rgba[:] = (200, 20, 10, 255)
    rgba[:, 24:] = (0, 0, 0, 0)
    image = Image.fromarray(rgba, "RGBA")
    encoder = RecordingEncoder()

    latent, keep = vae.prepare_snapref_image(encoder, image, None)

    assert latent.shape == (1, 128, 2, 3)
    assert latent.device.type == "cpu"
    assert keep.device.type == "cpu" and keep.dtype == torch.int64
    # A 16x16 block with exactly half its pixels opaque passes the inclusive 0.5 rule.
    assert keep.tolist() == [0, 1, 3, 4]
    pixels = encoder.images[-1][0].permute(1, 2, 0)
    torch.testing.assert_close(
        pixels[0, 0], torch.tensor([200, 20, 10], dtype=torch.float32) / 127.5 - 1
    )
    torch.testing.assert_close(pixels[0, 40], torch.ones(3))


def test_explicit_white_foreground_mask_overrides_selection_and_whitens_background():
    image = Image.new("RGB", (48, 32), (20, 30, 200))
    mask_pixels = np.zeros((32, 48), dtype=np.uint8)
    mask_pixels[:, :24] = 255  # Bridge convention: white is foreground.
    mask = Image.fromarray(mask_pixels, "L")
    encoder = RecordingEncoder()

    latent, keep = vae.prepare_snapref_image(encoder, image, mask, background="auto")

    assert latent.shape == (1, 128, 2, 3)
    assert keep.tolist() == [0, 1, 3, 4]
    pixels = encoder.images[-1][0].permute(1, 2, 0)
    torch.testing.assert_close(pixels[0, 0], torch.tensor([20, 30, 200]) / 127.5 - 1)
    torch.testing.assert_close(pixels[0, 40], torch.ones(3))


def test_explicit_mask_takes_precedence_over_source_alpha():
    rgba = np.empty((32, 48, 4), dtype=np.uint8)
    rgba[:] = (200, 20, 10, 255)
    rgba[:, 24:] = (0, 0, 0, 0)
    mask_pixels = np.zeros((32, 48), dtype=np.uint8)
    mask_pixels[:, 24:] = 255
    encoder = RecordingEncoder()

    _, keep = vae.prepare_snapref_image(
        encoder,
        Image.fromarray(rgba, "RGBA"),
        Image.fromarray(mask_pixels, "L"),
        background="auto",
    )

    assert keep.tolist() == [1, 2, 4, 5]


def test_keep_background_ignores_mask_for_tokens_but_whitens_explicitly_masked_pixels():
    image = Image.new("RGB", (32, 32), (10, 20, 30))
    mask_pixels = np.full((32, 32), 255, dtype=np.uint8)
    mask_pixels[:, 16:] = 0
    encoder = RecordingEncoder()

    latent, keep = vae.prepare_snapref_image(
        encoder, image, Image.fromarray(mask_pixels, "L"), background="keep"
    )

    assert latent.shape == (1, 128, 2, 2)
    assert keep is None
    torch.testing.assert_close(encoder.images[-1][0, :, 0, 24], torch.ones(3))


def test_auto_matting_falls_back_and_remove_has_specific_value_error(monkeypatch):
    def unavailable(_image, _root):
        raise RuntimeError("onnxruntime and isnetis.onnx are unavailable")

    monkeypatch.setattr(vae, "_automatic_foreground_mask", unavailable)
    image = Image.new("RGB", (32, 32), (30, 40, 50))
    encoder = RecordingEncoder()

    latent, keep = vae.prepare_snapref_image(encoder, image, None, background="auto")
    assert latent.shape == (1, 128, 2, 2)
    assert keep is None

    with pytest.raises(vae.SnapRefMaskError, match="background='remove'"):
        vae.prepare_snapref_image(encoder, image, None, background="remove")


def test_matting_path_is_explicit_and_never_searches_ancestors(tmp_path, monkeypatch):
    ancestor_model = tmp_path / "models" / "snapref_moss" / "isnetis.onnx"
    ancestor_model.parent.mkdir(parents=True)
    ancestor_model.write_bytes(b"not executed")
    root = tmp_path / "nested" / "vae"
    root.mkdir(parents=True)
    monkeypatch.delenv("SNAPREF_MOSS_ISNETIS", raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        vae._matting_model_path(root)
    monkeypatch.setenv("SNAPREF_MOSS_ISNETIS", str(tmp_path / "missing.onnx"))
    with pytest.raises(RuntimeError, match="missing file"):
        vae._matting_model_path(root)
    monkeypatch.setenv("SNAPREF_MOSS_ISNETIS", str(ancestor_model))
    assert vae._matting_model_path(root) == ancestor_model


def test_absent_runtime_auto_falls_back_remove_fails_and_keep_bypasses(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    image = Image.new("RGB", (32, 32), (20, 30, 40))
    encoder = RecordingEncoder()
    assert vae.prepare_snapref_image(encoder, image, None, "auto")[1] is None
    with pytest.raises(vae.SnapRefMaskError, match="onnxruntime is not installed"):
        vae.prepare_snapref_image(encoder, image, None, "remove")
    assert vae.prepare_snapref_image(encoder, image, None, "keep")[1] is None


def test_absent_model_behavior_with_optional_runtime_double(tmp_path, monkeypatch):
    from types import SimpleNamespace

    def unexpected_session(*args, **kwargs):
        pytest.fail("unconfigured matting must not construct an ONNX session")

    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=unexpected_session)
    )
    monkeypatch.delenv("SNAPREF_MOSS_ISNETIS", raising=False)
    encoder = RecordingEncoder()
    encoder.vae_root = tmp_path
    image = Image.new("RGB", (32, 32), (20, 30, 40))
    assert vae.prepare_snapref_image(encoder, image, None, "auto")[1] is None
    with pytest.raises(vae.SnapRefMaskError, match="SNAPREF_MOSS_ISNETIS"):
        vae.prepare_snapref_image(encoder, image, None, "remove")
    # Alpha is sufficient for remove; no optional model/runtime session needed.
    rgba = image.convert("RGBA")
    rgba.putalpha(Image.new("L", image.size, 128))
    assert vae.prepare_snapref_image(encoder, rgba, None, "remove")[1] is not None


def test_explicit_matting_uses_cpu_runtime_double(tmp_path, monkeypatch):
    from types import SimpleNamespace

    model = tmp_path / "chosen.onnx"
    model.write_bytes(b"synthetic session double only")
    monkeypatch.setenv("SNAPREF_MOSS_ISNETIS", str(model))
    sessions = {}
    monkeypatch.setattr(vae, "_matting_sessions", sessions)
    calls = []

    class Session:
        def __init__(self, path, *, sess_options, providers):
            calls.append((path, providers))

        def get_inputs(self):
            return [SimpleNamespace(name="image")]

        def run(self, outputs, feed):
            assert feed["image"].shape == (1, 3, 1024, 1024)
            return [np.ones((1, 1, 1024, 1024), dtype=np.float32)]

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Session),
    )
    image = Image.new("RGB", (32, 32), (20, 30, 40))
    encoder = RecordingEncoder()
    for _ in range(2):
        _, keep = vae.prepare_snapref_image(encoder, image, None, "remove")
        assert keep.tolist() == [0, 1, 2, 3]
    assert calls == [(str(model), ["CPUExecutionProvider"])]


def test_reference_resize_matches_half_megapixel_token_grid():
    image = Image.new("RGB", (1024, 1024), (128, 64, 32))
    encoder = RecordingEncoder()

    latent, keep = vae.prepare_snapref_image(encoder, image, None, background="keep")

    assert encoder.images[-1].shape == (1, 3, 720, 720)
    assert latent.shape == (1, 128, 45, 45)
    assert keep is None


def test_flux_encoder_uses_deterministic_posterior_mode_and_flux2_packing():
    cfg = {
        "latent_channels": 32,
        "patch_size": [2, 2],
        "block_out_channels": [32, 32, 32, 32],
        "layers_per_block": 1,
        "norm_num_groups": 32,
        "batch_norm_eps": 1e-4,
    }
    encoder = vae.FluxVaeEncoder(cfg).eval()
    image = torch.linspace(-1, 1, 3 * 32 * 48).reshape(1, 3, 32, 48)
    rng_before = torch.random.get_rng_state()

    with torch.no_grad():
        first = encoder(image)
        rng_after_first = torch.random.get_rng_state()
        second = encoder(image)

    assert first.shape == (1, 128, 2, 3)
    assert torch.equal(first, second)
    assert torch.equal(rng_before, rng_after_first)
