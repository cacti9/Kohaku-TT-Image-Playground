# MODIFIED from KohakuBlueleaf/Kohaku-TT
# baseline 3662613aab747074292757f5f4095d7b1ad8ae09.
# Candidate changes: VAE encoder and SnapRef image/mask preparation, optional matting.
# SnapRef Moss reference: ArcAnima/SnapRef 17f91ee098db14f203b81faa06d39c219fc8d312.
# Indirect DeepGHS/imgutils matting reference via that project's core/matting.py only.
# Apache-2.0 plus third-party notices: see LICENSE and THIRD_PARTY_NOTICES.md.
"""FLUX.2 VAE decoder (the MOSS-Image image decoder): DiT latents [1, 128, h, w] ->
RGB [1, 3, 16 h, 16 w] in [-1, 1]. Convolutions in the weight dtype; GroupNorm, SiLU
and attention softmax in fp32. Weights from the checkpoint's vae/ dir (decoder only).
"""

import json
import logging
import math
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dit import load_weights
from torch import nn


def group_norm_silu(x, norm, silu=True):
    """GroupNorm (+ SiLU) in fp32, back in x's dtype."""
    y = F.group_norm(
        x.float(), norm.num_groups, norm.weight.float(), norm.bias.float(), norm.eps
    )
    return (F.silu(y) if silu else y).to(x.dtype)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout, groups, eps):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin, eps)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, cout, eps)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        h = self.conv1(group_norm_silu(x, self.norm1))
        h = self.conv2(group_norm_silu(h, self.norm2))
        skip = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        return (skip.float() + h.float()).to(x.dtype)


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention over H W tokens."""

    def __init__(self, channels, groups, eps):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, channels, eps)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, x):
        b, c, h, w = x.shape
        y = group_norm_silu(x, self.group_norm, silu=False).flatten(2).transpose(1, 2)
        q, k, v = (proj(y)[:, None] for proj in (self.to_q, self.to_k, self.to_v))
        o = F.scaled_dot_product_attention(q, k, v)[:, 0]
        o = self.to_out[0](o).transpose(1, 2).reshape(b, c, h, w)
        return (x.float() + o.float()).to(x.dtype)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UpBlock(nn.Module):
    def __init__(self, cin, cout, layers, groups, eps, upsample):
        super().__init__()
        self.resnets = nn.ModuleList(
            ResnetBlock(cin if i == 0 else cout, cout, groups, eps)
            for i in range(layers)
        )
        self.upsamplers = nn.ModuleList([Upsample(cout)]) if upsample else None

    def forward(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        return self.upsamplers[0](x) if self.upsamplers is not None else x


class MidBlock(nn.Module):
    def __init__(self, channels, groups, eps):
        super().__init__()
        self.resnets = nn.ModuleList(
            ResnetBlock(channels, channels, groups, eps) for _ in range(2)
        )
        self.attentions = nn.ModuleList([AttentionBlock(channels, groups, eps)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Decoder(nn.Module):
    def __init__(self, latent, channels, layers, groups, eps=1e-6):
        super().__init__()
        top = channels[-1]
        self.conv_in = nn.Conv2d(latent, top, 3, padding=1)
        self.mid_block = MidBlock(top, groups, eps)
        rev = list(reversed(channels))
        self.up_blocks = nn.ModuleList(
            UpBlock(
                rev[max(i - 1, 0)], rev[i], layers + 1, groups, eps, i < len(rev) - 1
            )
            for i in range(len(rev))
        )
        self.conv_norm_out = nn.GroupNorm(groups, channels[0], eps)
        self.conv_out = nn.Conv2d(channels[0], 3, 3, padding=1)

    def forward(self, z):
        x = self.mid_block(self.conv_in(z))
        for block in self.up_blocks:
            x = block(x)
        return self.conv_out(group_norm_silu(x, self.conv_norm_out))


class BatchNormStats(nn.Module):
    """Running mean / var of the DiT latent channels (used to de-normalize)."""

    def __init__(self, channels):
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))
        self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.int64))


class FluxVaeDecoder(nn.Module):
    """De-normalize, unpatchify 2 x 2, post-quant conv, decode."""

    def __init__(self, cfg):
        super().__init__()
        self.eps = cfg["batch_norm_eps"]
        latent = cfg["latent_channels"]
        self.decoder = Decoder(
            latent,
            cfg["decoder_block_out_channels"],
            cfg["layers_per_block"],
            cfg["norm_num_groups"],
        )
        self.post_quant_conv = nn.Conv2d(latent, latent, 1)
        self.bn = BatchNormStats(latent * 4)

    @torch.no_grad()
    def forward(self, latents):
        dtype = self.post_quant_conv.weight.dtype
        std = (self.bn.running_var.float() + self.eps).sqrt().view(1, -1, 1, 1)
        z = latents.float() * std + self.bn.running_mean.float().view(1, -1, 1, 1)
        image = self.decoder(self.post_quant_conv(F.pixel_shuffle(z, 2).to(dtype)))
        return image.float().clamp(-1, 1)


def load_vae(root, device, dtype=torch.bfloat16):
    """FluxVaeDecoder from the checkpoint's vae/ dir (decoder weights only), on
    `device`."""
    root = Path(root)
    with torch.device("meta"):
        model = FluxVaeDecoder(json.loads((root / "config.json").read_text()))
    load_weights(
        model, root, device, dtype, skip=("encoder.", "quant_conv."), keep_fp32=("bn.",)
    )
    return model.eval()


class EncoderDownsample(nn.Module):
    """The Flux.2 encoder's asymmetric, stride-2 convolution downsampler."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=0)

    def forward(self, x):
        # Diffusers Downsample2D(padding=0) pads only the bottom and right edges.
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class EncoderDownBlock(nn.Module):
    def __init__(self, cin, cout, layers, groups, eps, downsample):
        super().__init__()
        self.resnets = nn.ModuleList(
            ResnetBlock(cin if i == 0 else cout, cout, groups, eps)
            for i in range(layers)
        )
        self.downsamplers = (
            nn.ModuleList([EncoderDownsample(cout)]) if downsample else None
        )

    def forward(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsamplers is not None:
            x = self.downsamplers[0](x)
        return x


class VaeEncoder(nn.Module):
    """Encoder half of the checkpoint's AutoencoderKLFlux2."""

    def __init__(self, latent, channels, layers, groups, eps=1e-6):
        super().__init__()
        self.conv_in = nn.Conv2d(3, channels[0], 3, padding=1)
        self.down_blocks = nn.ModuleList(
            EncoderDownBlock(
                channels[i - 1] if i else channels[0],
                channels[i],
                layers,
                groups,
                eps,
                i < len(channels) - 1,
            )
            for i in range(len(channels))
        )
        top = channels[-1]
        self.mid_block = MidBlock(top, groups, eps)
        self.conv_norm_out = nn.GroupNorm(groups, top, eps)
        self.conv_out = nn.Conv2d(top, latent * 2, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        return self.conv_out(group_norm_silu(x, self.conv_norm_out))


class FluxVaeEncoder(nn.Module):
    """Encode normalized RGB images to the normalized [B, 128, H/16, W/16] DiT space.

    `forward` follows ComfyUI's AutoencoderKLFlux2 encode path: quant-convolution,
    diagonal-Gaussian posterior mode, 2x2 latent packing, then the VAE batch-norm
    transform.  The decoder's inverse transform remains in FluxVaeDecoder.
    """

    def __init__(self, cfg):
        super().__init__()
        latent = cfg["latent_channels"]
        patch = tuple(cfg["patch_size"])
        if patch != (2, 2):
            raise ValueError(f"expected Flux.2 VAE patch_size [2, 2], got {patch}")
        self.patch_size = patch
        self.latent_channels = latent
        self.batch_norm_eps = cfg["batch_norm_eps"]
        self.encoder = VaeEncoder(
            latent,
            cfg["block_out_channels"],
            cfg["layers_per_block"],
            cfg["norm_num_groups"],
        )
        self.quant_conv = nn.Conv2d(latent * 2, latent * 2, 1)
        self.bn = BatchNormStats(latent * math.prod(patch))
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    @torch.no_grad()
    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                f"expected RGB image tensor [B, 3, H, W], got {tuple(image.shape)}"
            )
        if image.shape[-2] % 16 or image.shape[-1] % 16:
            raise ValueError(
                "Flux.2 VAE input height and width must be multiples of 16"
            )
        moments = self.quant_conv(self.encoder(image))
        # ComfyUI's DiagonalGaussianRegularizer defaults to sample=False, so mode is
        # the mean. This intentionally consumes no RNG and is stable across calls.
        posterior_mean = moments[:, : self.latent_channels]
        packed = F.pixel_unshuffle(posterior_mean, self.patch_size[0])
        mean = self.bn.running_mean.float().view(1, -1, 1, 1)
        std = (
            (self.bn.running_var.float() + self.batch_norm_eps).sqrt().view(1, -1, 1, 1)
        )
        return ((packed.float() - mean) / std).to(image.dtype)


class SnapRefMaskError(ValueError):
    """Background removal was requested but no usable foreground mask is available."""


_REF_MAX_PIXELS = 524_288
_REF_TOKEN_SIZE = 16
_MASK_TOKEN_THRESHOLD = 0.5
_OPAQUE_FROM = 250
_logger = logging.getLogger(__name__)
_warned_auto_matting = False
_matting_lock = threading.Lock()
_matting_sessions = {}


def load_vae_encoder(root, device, dtype=torch.bfloat16):
    """Load the MOSS-Image FLUX.2 VAE encoder from its `vae/` checkpoint directory."""
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    with torch.device("meta"):
        model = FluxVaeEncoder(cfg)
    load_weights(
        model,
        root,
        device,
        dtype,
        skip=("decoder.", "post_quant_conv."),
        keep_fp32=("bn.",),
    )
    model.device = torch.device(device)
    model.dtype = dtype
    model.vae_root = root
    return model.eval()


def _pil_resampling_lanczos(image_module):
    return getattr(image_module, "Resampling", image_module).LANCZOS


def _source_rgb_and_alpha(image):
    """Return RGB composited on white and a meaningful source alpha mask, if any."""
    from PIL import Image

    has_transparency = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if not has_transparency:
        return image.convert("RGB"), None
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white, rgba).convert("RGB")
    if alpha.getextrema()[0] >= _OPAQUE_FROM:
        alpha = None
    return rgb, alpha


def _fit_ref(image):
    """SnapRef Moss's <=0.5 MP sizing and centered crop to the 16-pixel token grid."""
    from PIL import Image

    width, height = image.size
    scale = min(1.0, math.sqrt(_REF_MAX_PIXELS / (width * height)))
    target_w = max(
        _REF_TOKEN_SIZE, int(width * scale) // _REF_TOKEN_SIZE * _REF_TOKEN_SIZE
    )
    target_h = max(
        _REF_TOKEN_SIZE, int(height * scale) // _REF_TOKEN_SIZE * _REF_TOKEN_SIZE
    )
    resize_scale = max(target_w / width, target_h / height)
    resized_w = max(target_w, math.ceil(width * resize_scale))
    resized_h = max(target_h, math.ceil(height * resize_scale))
    resized = image.resize((resized_w, resized_h), _pil_resampling_lanczos(Image))
    x0, y0 = (resized_w - target_w) // 2, (resized_h - target_h) // 2
    box = (x0, y0, x0 + target_w, y0 + target_h)
    return resized.crop(box), (resized_w, resized_h, *box)


def _fit_mask(mask, geometry):
    from PIL import Image

    resized_w, resized_h, x0, y0, x1, y1 = geometry
    mask = mask.convert("L").resize(
        (resized_w, resized_h), _pil_resampling_lanczos(Image)
    )
    return np.asarray(mask.crop((x0, y0, x1, y1)), dtype=np.float32) / 255.0


def _foreground_tokens(mask):
    """Threshold the mean foreground coverage of each 16x16 pixel token."""
    mask = np.asarray(mask, dtype=np.float64)
    rows, cols = mask.shape[0] // _REF_TOKEN_SIZE, mask.shape[1] // _REF_TOKEN_SIZE
    blocks = mask[: rows * 16, : cols * 16].reshape(rows, 16, cols, 16).mean((1, 3))
    indices = np.flatnonzero(blocks >= _MASK_TOKEN_THRESHOLD).astype(np.int64)
    if not len(indices):
        # SnapRef Moss falls back to every key if a mask selects no token.
        return None
    return torch.from_numpy(indices)


def _whiten_fully_masked(rgb, foreground_mask):
    """Mirror the pack's explicit-mask behavior: fully black mask pixels go white."""
    from PIL import Image

    pixels = np.asarray(rgb, dtype=np.uint8).copy()
    pixels[np.asarray(foreground_mask.convert("L")) == 0] = 255
    return Image.fromarray(pixels, "RGB")


def _matting_model_path(root):
    configured = os.environ.get("SNAPREF_MOSS_ISNETIS", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path
        raise RuntimeError(f"SNAPREF_MOSS_ISNETIS points to missing file {path}")

    # root is retained for caller compatibility, never searched (nor its ancestors).
    raise RuntimeError(
        "isnetis.onnx is not configured; set SNAPREF_MOSS_ISNETIS to a trusted file"
    )


def _matting_resize(array, width, height):
    """Bilinear, half-pixel resize used by the pack's isnetis preprocessing."""
    array = np.ascontiguousarray(array, dtype=np.float32)
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None]
    resized = F.interpolate(
        tensor, size=(height, width), mode="bilinear", align_corners=False
    )
    return resized[0].permute(1, 2, 0).contiguous().numpy()


def _automatic_foreground_mask(image, root):
    """Optional SnapRef isnetis matting. No downloads or writes are attempted."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is not installed; automatic background removal is unavailable"
        ) from exc

    model_path = _matting_model_path(root)
    path_key = str(model_path)
    with _matting_lock:
        session = _matting_sessions.get(path_key)
        if session is None:
            try:
                options = ort.SessionOptions()
                options.log_severity_level = 3
                session = ort.InferenceSession(
                    path_key,
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                raise RuntimeError(
                    "onnxruntime could not open "
                    f"{model_path}: {type(exc).__name__}: {exc}"
                ) from exc
            _matting_sessions[path_key] = session

    image_array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height0, width0 = image_array.shape[:2]
    if height0 > width0:
        height, width = 1024, int(1024 * width0 / height0)
    else:
        height, width = int(1024 * height0 / width0), 1024
    height, width = max(1, height), max(1, width)
    pad_h, pad_w = 1024 - height, 1024 - width
    input_array = np.zeros((1024, 1024, 3), dtype=np.float32)
    y0, x0 = pad_h // 2, pad_w // 2
    input_array[y0 : y0 + height, x0 : x0 + width] = _matting_resize(
        image_array, width, height
    )
    input_name = session.get_inputs()[0].name
    try:
        result = session.run(
            None, {input_name: np.transpose(input_array, (2, 0, 1))[None]}
        )[0][0]
        result = np.transpose(result, (1, 2, 0))
        result = result[y0 : y0 + height, x0 : x0 + width]
        result = _matting_resize(result, width0, height0)[:, :, 0]
    except Exception as exc:
        raise RuntimeError(
            f"isnetis inference failed: {type(exc).__name__}: {exc}"
        ) from exc
    return np.ascontiguousarray(result, dtype=np.float32)


def prepare_snapref_image(
    encoder, rgb_pil, foreground_mask_pil_or_none, background="auto"
):
    """Encode one SnapRef reference image and return `(latent, keep)`.

    The RGB image is always composited over white if its source has alpha. The bridge's
    explicit L mask is foreground-white (it has already inverted ComfyUI's MASK exactly
    once); it overrides alpha for token selection and fully masked black pixels are
    whitened as SnapRef Moss does. A mismatched explicit mask is ignored. `auto` falls
    back to all image tokens if isnetis/onnxruntime is unavailable; `remove` raises
    `SnapRefMaskError` unless an explicit, alpha-derived, or successfully matted mask is
    available. `keep` reads every token. Latents use the deterministic posterior mode.
    """
    from PIL import Image

    if background not in ("auto", "remove", "keep"):
        raise ValueError("background must be one of 'auto', 'remove', or 'keep'")
    if not isinstance(rgb_pil, Image.Image):
        raise TypeError("rgb_pil must be a PIL Image")
    if foreground_mask_pil_or_none is not None and not isinstance(
        foreground_mask_pil_or_none, Image.Image
    ):
        raise TypeError("foreground_mask_pil_or_none must be a PIL Image or None")

    rgb, source_alpha = _source_rgb_and_alpha(rgb_pil)
    explicit_mask = None
    if foreground_mask_pil_or_none is not None:
        if foreground_mask_pil_or_none.size != rgb_pil.size:
            _logger.warning(
                "SnapRef: foreground mask %sx%s does not match "
                "image %sx%s; ignoring it",
                *foreground_mask_pil_or_none.size,
                *rgb_pil.size,
            )
        else:
            candidate = foreground_mask_pil_or_none.convert("L")
            # Full foreground is the pack's no-mask case; a black/mixed mask is used.
            if candidate.getextrema()[0] < _OPAQUE_FROM:
                explicit_mask = candidate
                rgb = _whiten_fully_masked(rgb, explicit_mask)

    ref, geometry = _fit_ref(rgb)
    keep = None
    if background != "keep":
        foreground = None
        if explicit_mask is not None:
            foreground = _fit_mask(explicit_mask, geometry)
        elif source_alpha is not None:
            foreground = _fit_mask(source_alpha, geometry)
        else:
            root = getattr(encoder, "vae_root", Path("."))
            try:
                foreground = _automatic_foreground_mask(ref, root)
            except RuntimeError as exc:
                if background == "remove":
                    raise SnapRefMaskError(
                        "background='remove' needs a foreground mask or working "
                        f"isnetis matting: {exc}"
                    ) from exc
                global _warned_auto_matting
                if not _warned_auto_matting:
                    _logger.warning(
                        "SnapRef automatic background removal is unavailable; "
                        "reading every key: %s",
                        exc,
                    )
                    _warned_auto_matting = True
        if foreground is not None:
            keep = _foreground_tokens(foreground)

    pixels = np.asarray(ref.convert("RGB"), dtype=np.float32) / 255.0
    image = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    image = image.mul(2.0).sub(1.0).to(device=encoder.device, dtype=encoder.dtype)
    with torch.no_grad():
        latent = encoder(image)

    expected = (1, 128, ref.height // 16, ref.width // 16)
    if tuple(latent.shape) != expected:
        raise ValueError(
            f"Flux.2 VAE encoder returned {tuple(latent.shape)}; expected {expected}"
        )
    return latent, keep
