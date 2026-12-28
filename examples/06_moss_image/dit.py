# MODIFIED from KohakuBlueleaf/Kohaku-TT
# baseline 3662613aab747074292757f5f4095d7b1ad8ae09.
# Candidate changes: checkpoint layouts, BF16 LoRA loading and SnapRef attention/cache.
# SnapRef Moss reference: ArcAnima/SnapRef 17f91ee098db14f203b81faa06d39c219fc8d312.
# Apache-2.0; see LICENSE and THIRD_PARTY_NOTICES.md for provenance and release gates.
"""MOSS-Image DiT: 42 joint [image ; text] blocks with shared modulation, qk-RMSNorm,
4-axis RoPE and a SiTU FFN. State-dict names follow the official checkpoint, and a
wrapper-prefixed export with q / k / v already fused (a ComfyUI single file) is detected
and loaded as the same model. Linears,
the residual stream and every activation are in the weight dtype; norms, modulation,
RoPE and SiTU compute in fp32 inside one program each (torch.ops.ktt.rms_norm /
rotary, a fused SiTU chain on tt; their fp32 composites elsewhere).
"""

import json
import math
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

import kohakutt  # Registers torch.ops.ktt and exposes SDPA backend selection.
from kohakutt import fusion


class RMSNorm(nn.Module):
    """x / rms(x) * weight over the last dim (fp32 math), in x's dtype."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, scale=None, shift=None):
        """With `scale` / `shift` ([D], shared by the batch): norm(x) * scale +
        shift."""
        weight = self.weight if scale is None else self.weight.float() * scale
        if shift is not None:
            shift = shift.to(x.dtype)
        if hasattr(torch.ops.ktt, "rms_norm"):
            return torch.ops.ktt.rms_norm(x, weight.to(x.dtype), shift, self.eps)
        # The source-only CPU test environment may not have the native op library;
        # retain the documented fp32 composite without changing TT dispatch.
        y = F.rms_norm(x.float(), (x.shape[-1],), weight.float(), self.eps)
        if shift is not None:
            y = y + shift.float()
        return y.to(x.dtype)


# SiTU as a fused chain: slots 0 = gate, 1 = hidden; ops (op, dst, a, b / scalar).
SITU_OPS = [
    ["muls", 2, 0, 0.25],
    ["tanh", 2, 2, None],
    ["sigmoid", 0, 0, None],
    ["mul", 2, 2, 0],
    ["muls", 2, 2, 4.0],
    ["muls", 3, 1, 0.04],
    ["tanh", 3, 3, None],
    ["muls", 3, 3, 25.0],
    ["mul", 0, 2, 3],
]


def situ(hidden, gate):
    """(4 tanh(g / 4) sigmoid(g)) * (25 tanh(h / 25)) (fp32 math), in hidden's
    dtype."""
    if hidden.device.type == "tt" and hidden.shape == gate.shape:
        return fusion.run(
            [gate, hidden],
            ["full", "full"],
            SITU_OPS,
            0,
            list(hidden.shape),
            hidden.dtype,
        )
    g, h = gate.float(), hidden.float()
    out = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))
    return out.to(hidden.dtype)


def split_heads(qkv, heads):
    """[B, S, 3 H Dh] fused projection -> q, k, v views [B, H, S, Dh]."""
    b, s, c = qkv.shape
    return qkv.view(b, s, 3, heads, c // (3 * heads)).permute(2, 0, 3, 1, 4).unbind(0)


def split_single_heads(x, heads):
    """[B, S, H Dh] projection -> [B, H, S, Dh]."""
    b, s, c = x.shape
    return x.view(b, s, heads, c // heads).permute(0, 2, 1, 3)


def _rotary(x, cos, sin):
    if hasattr(torch.ops.ktt, "rotary"):
        return torch.ops.ktt.rotary(x, cos, sin)
    xf = x.float()
    a, b = xf.chunk(2, dim=-1)
    return (xf * cos.float() + torch.cat((-b, a), dim=-1) * sin.float()).to(x.dtype)


def attention(q, k, v, rope):
    """Rotated attention of q / k / v [B, H, S, Dh] with rope = (cos, sin), each
    [1, 1, S, Dh] in q's dtype -> [B, S, H Dh]."""
    cos, sin = rope
    q, k = _rotary(q, cos, sin), _rotary(k, cos, sin)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).flatten(2)


def gated(x, o, gate):
    """x + o * gate (fp32 math) in x's dtype; x / o [B, S, D], gate [D]."""
    gate = gate.to(x.dtype).view(1, 1, -1)
    if x.device.type == "tt" and x.shape == o.shape and x.dtype == o.dtype:
        return fusion.run(
            [x, o, gate],
            ["full", "full", "row"],
            [["mul", 1, 1, 2], ["add", 0, 0, 1]],
            0,
            list(x.shape),
            x.dtype,
        )
    return (x.float() + o.float() * gate.float()).to(x.dtype)


def _snapref_delta(x, pair, scale):
    """The SnapRef increment scale * B(A(x)); matrices are [rank, in], [out, rank]."""
    if pair is None:
        return None
    a, b = pair
    out = F.linear(F.linear(x, a.to(dtype=x.dtype)), b.to(dtype=x.dtype))
    return out if scale == 1.0 else out * scale


def _snapref_add(out, x, pair, scale):
    delta = _snapref_delta(x, pair, scale)
    return out if delta is None else out + delta.to(out.dtype)


def _snapref_attention(q, k, v, bias, backend):
    """Use the model's selected SDPA route, or the explicit math route on TT."""
    if backend == "pytorch" and q.device.type == "tt":
        with kohakutt.sdpa_kernel("math"):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)


def _snapref_qkv(block, y, read_loras, scale):
    p = block.proj
    if "qkv" in p:
        q, k, v = p["qkv"](y).chunk(3, dim=-1)
    else:
        q, k, v = (p[name](y) for name in ("q", "k", "v"))
    return tuple(
        _snapref_add(value, y, read_loras.get(name), scale)
        for name, value in zip(("q", "k", "v"), (q, k, v), strict=True)
    )


class TextBlock(nn.Module):
    """Text refinement block: qk-norm attention + SiTU FFN, no modulation."""

    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, rope):
        q, k, v = split_heads(self.qkv(self.norm1(x)), self.heads)
        x = x + self.proj(attention(self.q_norm(q), self.k_norm(k), v, rope))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextProjection(nn.Module):
    """Text features [B, S, 4096] -> refined text tokens [B, S, dim]."""

    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope):
        x = self.proj(x.to(self.proj.weight.dtype))
        for block in self.blocks:
            x = block(x, rope)
        return x


class Block(nn.Module):
    """Joint block: modulated RMSNorm, qk-norm attention, gated residual; modulated
    RMSNorm, SiTU FFN, gated residual."""

    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.proj = nn.ModuleDict(
            {name: nn.Linear(dim, dim, bias=False) for name in ("q", "k", "v", "o")}
        )
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False)

    def fuse_qkv(self):
        """Replaces the q / k / v projections by one fused [3 D, D] projection."""
        p = self.proj
        weight = torch.cat([p.pop(name).weight.data for name in ("q", "k", "v")])
        p["qkv"] = nn.Linear(
            weight.shape[1], weight.shape[0], bias=False, device="meta"
        )
        p["qkv"].weight = nn.Parameter(weight, requires_grad=False)

    def split_ffn(self):
        """Replaces the fused [2 F, D] up / gate projection by its two [F, D] halves
        (hidden, gate)."""
        p = self.proj
        hidden, gate = p.pop("ffn_up_gate").weight.data.chunk(2, 0)
        for name, weight in (("ffn_hidden", hidden), ("ffn_gate", gate)):
            p[name] = nn.Linear(
                weight.shape[1], weight.shape[0], bias=False, device="meta"
            )
            p[name].weight = nn.Parameter(weight.clone(), requires_grad=False)

    def forward(self, x, rope, mod):
        """`mod`: (shift, 1 + scale, gate) for attention then FFN, each [D] (shared by
        the batch)."""
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        p = self.proj
        dtype = p["o"].weight.dtype

        # Attention: modulated norm, qk-norm + RoPE, gated residual.
        y = self.norm1(x, scale_a, shift_a).to(dtype)
        q, k, v = split_heads(p["qkv"](y), self.heads)
        x = gated(x, p["o"](attention(self.q_norm(q), self.k_norm(k), v, rope)), gate_a)

        # FFN: modulated norm, SiTU, gated residual.
        y = self.norm2(x, scale_f, shift_f).to(dtype)
        hidden, gate = p["ffn_hidden"](y), p["ffn_gate"](y)
        return gated(x, p["ffn_down"](situ(hidden, gate)), gate_f)

    def encode_snapref(
        self, x, rope, mod, read_loras, lora_scale, attention_backend="model"
    ):
        """Read-side LoRAs affect the stream and its independent flattened K/V."""
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        p = self.proj
        dtype = p["o"].weight.dtype
        y = self.norm1(x, scale_a, shift_a).to(dtype)
        q, k, v = _snapref_qkv(self, y, read_loras, lora_scale)
        q, k, v = (split_single_heads(t, self.heads) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = rope
        q = _rotary(q, cos, sin)
        k = _rotary(k, cos, sin)
        # The reference stream attends only to its own image tokens.
        out = _snapref_attention(q, k, v, None, attention_backend)
        out = out.transpose(1, 2).flatten(2)
        saved_key = k.transpose(1, 2).flatten(2).clone()
        saved_value = v.transpose(1, 2).flatten(2).clone()
        x = gated(
            x,
            _snapref_add(p["o"](out), out, read_loras.get("o"), lora_scale),
            gate_a,
        )

        y = self.norm2(x, scale_f, shift_f).to(dtype)
        hidden, gate = p["ffn_hidden"](y), p["ffn_gate"](y)
        up_gate = torch.cat((hidden, gate), dim=-1)
        up_gate = _snapref_add(up_gate, y, read_loras.get("ffn_up_gate"), lora_scale)
        hidden, gate = up_gate.chunk(2, dim=-1)
        activated = situ(hidden, gate)
        down = _snapref_add(
            p["ffn_down"](activated),
            activated,
            read_loras.get("ffn_down"),
            lora_scale,
        )
        return gated(x, down, gate_f), (saved_key, saved_value)

    def forward_snapref(
        self,
        x,
        rope,
        mod,
        groups,
        draw_loras,
        lam,
        lora_scale,
        read_scale,
        layer_index,
        hw,
        attention_backend,
    ):
        """MOSS block with independent reads added before the output projection."""
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        p = self.proj
        dtype = p["o"].weight.dtype
        y = self.norm1(x, scale_a, shift_a).to(dtype)
        q, k, v = _snapref_qkv(self, y, {}, 0.0)
        q_read = q[:, :hw]
        q_read = _snapref_add(q_read, y[:, :hw], draw_loras.get("q"), lora_scale)
        native = attention(
            self.q_norm(split_single_heads(q, self.heads)),
            self.k_norm(split_single_heads(k, self.heads)),
            split_single_heads(v, self.heads),
            rope,
        )

        q_read = self.q_norm(split_single_heads(q_read, self.heads))
        cos, sin = rope
        q_read = _rotary(q_read, cos[:, :, :hw], sin[:, :, :hw])
        read = None
        batch = x.shape[0]
        for group in groups:
            keys, values = group.keys_values(layer_index)
            head_dim = keys.shape[-1] // self.heads
            keys = keys.reshape(1, keys.shape[1], self.heads, head_dim).transpose(1, 2)
            values = values.reshape(1, values.shape[1], self.heads, head_dim).transpose(
                1, 2
            )
            if batch != 1:
                keys = keys.expand(batch, -1, -1, -1).contiguous()
                values = values.expand(batch, -1, -1, -1).contiguous()
            bias = (
                None
                if group.bias is None
                else group.bias.to(device=q_read.device, dtype=q_read.dtype)
            )
            r = _snapref_attention(q_read, keys, values, bias, attention_backend)
            r = r * lam.reshape(1, -1, 1, 1).to(r.dtype)
            if read_scale != 1.0:
                r = r * read_scale
            r = r.transpose(1, 2).flatten(2)
            if group.mask is not None:
                r = r * group.mask.to(dtype=r.dtype).view(1, hw, 1)
            read = r if read is None else read + r

        if read is not None:
            native = torch.cat((native[:, :hw] + read, native[:, hw:]), dim=1)
        out = p["o"](native)
        if read is not None:
            draw_o = _snapref_delta(read, draw_loras.get("o"), lora_scale)
            if draw_o is not None:
                out = torch.cat(
                    (out[:, :hw] + draw_o.to(out.dtype), out[:, hw:]), dim=1
                )
        x = gated(x, out, gate_a)

        y = self.norm2(x, scale_f, shift_f).to(dtype)
        hidden, gate = p["ffn_hidden"](y), p["ffn_gate"](y)
        return gated(x, p["ffn_down"](situ(hidden, gate)), gate_f)


class RoPE(nn.Module):
    """4-axis rotary phases (r, f, h, w) for image tokens followed by text tokens."""

    def __init__(self, head_dim, base):
        super().__init__()
        bands = head_dim // 8
        exponent = torch.arange(bands, dtype=torch.float32) / bands
        self.register_buffer("bands", 1 / (base**exponent), persistent=False)

    def forward(self, height, width, text_length):
        """(cos, sin), each [1, 1, H W + T, head_dim] on the CPU in fp32."""
        h, w = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        image = (
            torch.stack(
                (torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1
            )
            .flatten(0, 1)
            .float()
        )
        image[:, 2] -= (height - 1) / 2
        image[:, 3] -= (width - 1) / 2
        text = torch.zeros(text_length, 4)
        text[:, 1] = torch.arange(text_length)
        phase = (torch.cat((image, text), 0).unsqueeze(-1) * self.bands.cpu()).flatten(
            1
        )
        return tuple(
            torch.cat((t, t), -1)[None, None] for t in (phase.cos(), phase.sin())
        )


class MossDiT(nn.Module):
    """MOSS-Image transformer: (latents [B, 128, h, w], sigma, text [B, T, 4096]) ->
    velocity [B, 128, h, w]."""

    def __init__(
        self,
        dim=3072,
        ffn_dim=8192,
        num_heads=24,
        num_layers=42,
        text_dim=4096,
        freq_dim=256,
        latent_channels=128,
        rope_base=10000.0,
    ):
        super().__init__()
        self.freq_dim = freq_dim
        # dtype of the joint blocks' residual stream (None: the weight dtype).
        self.residual_dtype = None
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList(
            [Block(dim, ffn_dim, num_heads) for _ in range(num_layers)]
        )
        self.final_norm_video = RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def conditioning(self, timestep, device, role=None):
        """Per-step modulation [1, 6, D] and head modulation [1, 2, D], fp32.

        ``role`` is only used while preparing SnapRef references. With the default
        ``None`` this is the unchanged stock conditioning path.
        """
        half = self.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
        phase = torch.tensor([float(timestep)], dtype=torch.float64)[:, None] * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float().to(device)
        te = self.time_embedding
        time = te[2](
            F.silu(te[0](emb.to(te[0].weight.dtype)).float()).to(te[2].weight.dtype)
        ).float()
        if role is not None:
            time = time + role.to(device=time.device, dtype=time.dtype).reshape(1, -1)
        mod = self.shared_block_modulation(
            time.to(self.shared_block_modulation.weight.dtype)
        )
        head = self.video_head_modulation(
            time.to(self.video_head_modulation.weight.dtype)
        )
        return mod.float().view(1, 6, -1), head.float().view(1, 2, -1)

    def forward(self, latents, timestep, text, rope, skip_layers=()):
        """Velocity for one sample; `rope` from rope_for(); skipped blocks are
        identity."""
        mod, head = self.conditioning(timestep, latents.device)
        return self.trunk(latents, text, rope, mod, head, skip_layers)

    def trunk(self, latents, text, rope, mod, head, skip_layers=()):
        """Velocity [B, 128, h, w] of latents [B, 128, h, w] with text [B, T, 4096],
        given the step's modulation (from conditioning()); a fixed-shape graph for
        torch.compile, reused across steps."""
        n = latents.shape[2] * latents.shape[3]
        return self.joint(
            latents, self.embed_text(text, rope, n), rope, mod, head, skip_layers
        )

    def embed_text(self, text, rope, n):
        """Refined text tokens [B, T, D] of text [B, T, 4096] (independent of the
        latents and the step); `rope` covers n image tokens then the text."""
        return self.text_embedder(text, tuple(t[:, :, n:] for t in rope))

    def joint(
        self,
        latents,
        text,
        rope,
        mod,
        head,
        skip_layers=(),
        snapref=None,
        read_scale=1.0,
    ):
        """trunk() with text already embedded; optional request-scoped SnapRef read.

        The stock path remains the original block call when ``snapref`` is absent or
        ``read_scale`` is zero.
        """
        batch, _, height, width = latents.shape
        dtype = self.video_embedder.weight.dtype
        video = latents.flatten(2).transpose(1, 2).to(dtype)
        video = self.video_embedder(video)
        n = height * width
        x = torch.cat((video, text), 1).to(self.residual_dtype or dtype)

        # The shared modulation, once: (shift, 1 + scale, gate) per sub-block, [D].
        m = mod[0]
        mod = (m[0], 1 + m[1], m[2], m[3], 1 + m[4], m[5])
        use_snapref = (
            snapref is not None and snapref.active and float(read_scale) != 0.0
        )
        if use_snapref:
            snapref.rotate_to(text.shape[1])
        for index, layer in enumerate(self.layers):
            if index in skip_layers:
                continue
            if use_snapref:
                x = layer.forward_snapref(
                    x,
                    rope,
                    mod,
                    snapref.groups,
                    snapref.draw[index],
                    snapref.lam[index],
                    snapref.lora_scale,
                    float(read_scale),
                    index,
                    n,
                    snapref.attention,
                )
            else:
                x = layer(x, rope, mod)
        x = self.final_norm_video(x[:, :n], 1 + head[0, 1], head[0, 0]).to(dtype)
        x = self.final_linear_video(x)
        return x.float().transpose(1, 2).reshape(batch, -1, height, width)

    def rope_for(self, height, width, text_length, device):
        """RoPE (cos, sin) for a latent grid and a text length, on `device` in the
        weight dtype."""
        dtype = self.video_embedder.weight.dtype
        return tuple(
            t.to(dtype).to(device) for t in self.rope(height, width, text_length)
        )


SNAPREF_FORMATS = ("snapref-moss-train/1", "snapref-moss/1")
SNAPREF_READ_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
SNAPREF_DRAW_TARGETS = ("q", "o")


class SnapRefAdapter:
    """SnapRef Moss TA adapter tensors resident on their selected compute device."""

    def __init__(self, path, metadata, read, draw, lam, role, device):
        self.path = str(path)
        self.metadata = metadata
        self.layers = int(metadata["layers"])
        self.rank = int(metadata["rank"])
        self.alpha = float(metadata["alpha"])
        self.dim = int(metadata["dim"])
        self.heads = int(metadata["heads"])
        self.lora_scale = self.alpha / self.rank
        self.read, self.draw = read, draw
        self.lam, self.role = lam, role
        self.device = torch.device(device)


def load_snapref_adapter(path, device):
    """Load a TA SnapRef Moss safetensors adapter onto ``device``.

    Only floating-point BF16/FP16/FP32 adapter matrices are accepted.
    TT matrices are converted to BF16; CPU matrices keep their stored dtype.
    """
    path = Path(path)
    device = torch.device(device)
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        description = metadata.get("snapref")
        if not description:
            raise ValueError(
                f"{path}: no SnapRef description in the safetensors metadata"
            )
        try:
            meta = json.loads(description)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path}: invalid SnapRef metadata JSON") from error
        if not isinstance(meta, dict) or meta.get("format") not in SNAPREF_FORMATS:
            raise ValueError(
                f"{path}: expected a SnapRef Moss adapter "
                f"({', '.join(SNAPREF_FORMATS)})"
            )
        if meta.get("wiring") != "TA":
            raise ValueError(
                f"{path}: SnapRef Moss wiring must be 'TA', got {meta.get('wiring')!r}"
            )
        missing_meta = [
            key
            for key in ("layers", "rank", "alpha", "dim", "heads")
            if key not in meta
        ]
        if missing_meta:
            raise ValueError(f"{path}: SnapRef metadata is missing {missing_meta}")
        try:
            layers, rank = int(meta["layers"]), int(meta["rank"])
            dim, heads = int(meta["dim"]), int(meta["heads"])
            alpha = float(meta["alpha"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: invalid numeric SnapRef metadata") from exc
        if min(layers, rank, dim, heads) <= 0 or not math.isfinite(alpha):
            raise ValueError(
                f"{path}: expected positive SnapRef dimensions and finite alpha"
            )
        keys = set(f.keys())

        def matrix(key):
            if key not in keys:
                raise ValueError(f"{path}: missing adapter tensor {key}")
            tensor = f.get_tensor(key)
            if key + "_scale" in keys or tensor.dtype not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                raise ValueError(
                    f"{path}: only unquantized floating-point adapter matrices are"
                    " supported"
                )
            if device.type == "tt":
                tensor = tensor.to(torch.bfloat16)
            return tensor.to(device=device)

        read, draw = [], []
        for side, targets, bank in (
            ("read", SNAPREF_READ_TARGETS, read),
            ("draw", SNAPREF_DRAW_TARGETS, draw),
        ):
            for index in range(layers):
                layer = {}
                for target in targets:
                    prefix = f"{side}.layers.{index}.{target}"
                    a, b = matrix(prefix + ".A"), matrix(prefix + ".B")
                    if (
                        a.ndim != 2
                        or b.ndim != 2
                        or a.shape[0] != rank
                        or b.shape[1] != rank
                    ):
                        raise ValueError(
                            f"{path}: invalid {prefix} LoRA shapes "
                            f"A={tuple(a.shape)}, B={tuple(b.shape)}"
                        )
                    layer[target] = (a, b)
                bank.append(layer)
        if "lam" not in keys:
            raise ValueError(f"{path}: missing adapter tensor lam")
        lam = f.get_tensor("lam").float().to(device)
        if tuple(lam.shape) != (layers, heads):
            raise ValueError(
                f"{path}: lam has shape {tuple(lam.shape)}, expected "
                f"({layers}, {meta['heads']})"
            )
        role = f.get_tensor("role").float().to(device) if "role" in keys else None
        if role is not None and role.numel() != dim:
            raise ValueError(
                f"{path}: role has {role.numel()} entries, expected {meta['dim']}"
            )
    return SnapRefAdapter(path, meta, read, draw, lam, role, device)


def _snapref_model_shape(dit_model, adapter):
    dim = dit_model.video_embedder.out_features
    heads = dit_model.layers[0].heads
    layers = len(dit_model.layers)
    ffn = dit_model.layers[0].proj["ffn_hidden"].out_features
    if (adapter.layers, adapter.heads, adapter.dim) != (layers, heads, dim):
        raise ValueError(
            "SnapRef adapter/model shape mismatch: adapter "
            f"(layers={adapter.layers}, heads={adapter.heads}, dim={adapter.dim}), "
            f"DiT (layers={layers}, heads={heads}, dim={dim})"
        )
    for side, bank in (("read", adapter.read), ("draw", adapter.draw)):
        for i, layer in enumerate(bank):
            for target, (a, b) in layer.items():
                expected_in = ffn if target == "ffn_down" else dim
                expected_out = 2 * ffn if target == "ffn_up_gate" else dim
                if tuple(a.shape[1:]) != (expected_in,) or tuple(b.shape[:1]) != (
                    expected_out,
                ):
                    raise ValueError(
                        f"SnapRef {side} layer {i} {target}: A/B shapes "
                        f"{tuple(a.shape)}/{tuple(b.shape)} "
                        f"do not fit ({expected_in} -> {expected_out})"
                    )
    return dim, heads, ffn


def _snapref_rope(dit_model, height, width, device, dtype):
    """Reference-frame rope: r=1, f=0, centered h/w, no text tokens."""
    h, w = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    positions = (
        torch.stack(
            (
                torch.ones_like(h),
                torch.zeros_like(h),
                h - (height - 1) / 2,
                w - (width - 1) / 2,
            ),
            dim=-1,
        )
        .flatten(0, 1)
        .float()
    )
    phase = (positions.unsqueeze(-1) * dit_model.rope.bands.cpu()).flatten(1)
    rope = tuple(
        torch.cat((part, part), dim=-1)[None, None]
        for part in (phase.cos(), phase.sin())
    )
    return tuple(t.to(device=device, dtype=dtype) for t in rope)


class _SnapRefGroup:
    """Per-layer contiguous K/V for one softmax and optional regional queries."""

    def __init__(self, keys, values, bias, mask, heads, bands, omega):
        self.keys, self.values = keys, values
        self.bias, self.mask = bias, mask
        self.heads, self.bands = int(heads), int(bands)
        self.hw = int(mask.numel()) if mask is not None else None
        self.total = int(keys[0].shape[1]) if keys else 0
        self.f_shift = 0.0
        self._f0 = None
        self._omega = torch.as_tensor(omega, dtype=torch.float64, device="cpu")

    def keys_values(self, layer):
        return self.keys[layer], self.values[layer]

    def rotate_to(self, shift):
        """Rotate f-axis pairs out of place from original keys (no bf16 drift)."""
        shift = float(shift)
        if shift == self.f_shift or not self.total:
            return
        dim = self.keys[0].shape[-1]
        tokens = self.total
        head_dim = dim // self.heads
        pairs = head_dim // 2
        start, stop = self.bands, 2 * self.bands
        if stop > pairs:
            raise ValueError(f"invalid MOSS RoPE f-axis for head dimension {head_dim}")
        if self._f0 is None:
            self._f0 = []
            for key in self.keys:
                heads = key.reshape(1, tokens, self.heads, head_dim)
                self._f0.append(
                    (
                        heads[..., start:stop].clone(),
                        heads[..., pairs + start : pairs + stop].clone(),
                    )
                )
        dtype = self.keys[0].dtype
        device = self.keys[0].device
        work = torch.float64 if dtype == torch.float64 else torch.float32
        angle = self._omega * shift
        cos = torch.cos(angle).to(device=device, dtype=work)
        sin = torch.sin(angle).to(device=device, dtype=work)
        for index, key in enumerate(self.keys):
            heads = key.reshape(1, tokens, self.heads, head_dim)
            low, high = heads[..., :pairs], heads[..., pairs:]
            a0 = self._f0[index][0].to(work)
            b0 = self._f0[index][1].to(work)
            a = (a0 * cos - b0 * sin).to(dtype)
            b = (a0 * sin + b0 * cos).to(dtype)
            low = torch.cat((low[..., :start], a, low[..., stop:]), dim=-1)
            high = torch.cat((high[..., :start], b, high[..., stop:]), dim=-1)
            self.keys[index] = (
                torch.cat((low, high), dim=-1).reshape(1, tokens, dim).clone()
            )
        self.f_shift = shift


class SnapRefContext:
    """Request-scoped SnapRef reads prepared for one DiT and output size."""

    def __init__(
        self,
        groups,
        draw,
        lam,
        lora_scale,
        strength,
        fidelity,
        size,
        canvas,
        grow,
        feather,
        attention,
    ):
        self.groups = groups
        self.draw, self.lam = draw, lam
        self.lora_scale = float(lora_scale)
        self.strength, self.fidelity = float(strength), float(fidelity)
        self.uncond_scale = 1.0 - self.fidelity
        self.size, self.canvas = tuple(size), tuple(canvas)
        self.grow, self.feather = float(grow), float(feather)
        self.attention = attention
        self.active = bool(groups) and self.strength != 0.0

    def rotate_to(self, text_length):
        for group in self.groups:
            group.rotate_to(text_length)


def _snapref_token_mask(box, canvas, height, width, grow, feather):
    canvas_w, canvas_h = canvas
    try:
        x, y, box_w, box_h = (float(box[k]) for k in ("x", "y", "width", "height"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "SnapRef region needs numeric x, y, width and height"
        ) from error
    if (
        not all(math.isfinite(v) for v in (x, y, box_w, box_h))
        or box_w <= 0
        or box_h <= 0
    ):
        raise ValueError(f"invalid SnapRef region box {box!r}")
    x0, x1 = x / canvas_w * width, (x + box_w) / canvas_w * width
    y0, y1 = y / canvas_h * height, (y + box_h) / canvas_h * height
    cy = torch.arange(height, dtype=torch.float32) + 0.5
    cx = torch.arange(width, dtype=torch.float32) + 0.5
    dy = torch.clamp(torch.maximum(y0 - cy, cy - y1) - grow, min=0.0)[:, None]
    dx = torch.clamp(torch.maximum(x0 - cx, cx - x1) - grow, min=0.0)[None, :]
    distance = torch.sqrt(dx * dx + dy * dy)
    mask = (
        torch.clamp(1.0 - distance / feather, min=0.0)
        if feather > 0
        else (distance <= 0).float()
    )
    return mask.reshape(-1)


def prepare_snapref(
    dit_model,
    adapter,
    refs,
    size,
    *,
    strength,
    fidelity,
    canvas=None,
    grow=0,
    feather=0,
    attention="model",
):
    """Encode request references and return a request-scoped SnapRef context.

    ``refs`` is a sequence of dicts with ``latent`` [1,128,H,W] on the selected
    device, optional CPU integer ``keep`` token indices, ``weight`` (default 1), and
    optional ``region`` {x,y,width,height} in canvas pixels. Global references share
    one weighted softmax; each regional reference gets an independent softmax.
    ``size`` and ``canvas`` are (width, height) in pixels. ``attention='model'`` uses
    the active DiT SDPA route; ``'pytorch'`` forces Kohaku-TT's math attention route
    for reference reads on TT (CPU uses PyTorch's normal SDPA implementation).
    """
    if not isinstance(adapter, SnapRefAdapter):
        raise TypeError("adapter must be returned by dit.load_snapref_adapter")
    size = tuple(map(int, size))
    if len(size) != 2 or min(size) <= 0 or any(side % 16 for side in size):
        raise ValueError(
            f"SnapRef size must be positive and divisible by 16, got {size}"
        )
    canvas = size if canvas is None else tuple(map(int, canvas))
    if len(canvas) != 2 or min(canvas) <= 0:
        raise ValueError(
            f"SnapRef canvas must be positive (width, height), got {canvas}"
        )
    strength, fidelity = float(strength), float(fidelity)
    grow, feather = float(grow), float(feather)
    if not math.isfinite(strength):
        raise ValueError("SnapRef strength must be finite")
    if not math.isfinite(fidelity):
        raise ValueError("SnapRef fidelity must be finite")
    if not math.isfinite(grow) or grow < 0 or not math.isfinite(feather) or feather < 0:
        raise ValueError("SnapRef grow and feather must be finite and nonnegative")
    if attention not in ("model", "pytorch"):
        raise ValueError("SnapRef attention must be 'model' or 'pytorch'")
    fidelity = min(1.0, max(0.0, fidelity))
    device = adapter.device
    model_device = dit_model.video_embedder.weight.device
    if model_device != device:
        raise ValueError(
            f"SnapRef adapter is on {device}, but the DiT is on {model_device}"
        )
    dim, heads, _ffn = _snapref_model_shape(dit_model, adapter)
    dtype = dit_model.video_embedder.weight.dtype
    height, width = size[1] // 16, size[0] // 16
    active_refs = []
    for index, ref in enumerate(refs):
        if not isinstance(ref, dict) or "latent" not in ref:
            raise ValueError(f"SnapRef reference {index} must be a dict with latent")
        latent = ref["latent"]
        if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[1] != 128:
            raise ValueError(
                f"SnapRef reference {index} latent must be [1,128,H,W], "
                f"got {tuple(latent.shape)}"
            )
        if latent.shape[-2] <= 0 or latent.shape[-1] <= 0:
            raise ValueError(f"SnapRef reference {index} has an empty latent grid")
        weight = float(ref.get("weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                f"SnapRef reference {index} weight must be finite and nonnegative"
            )
        if weight == 0:
            continue
        keep = ref.get("keep")
        if keep is not None:
            if isinstance(keep, torch.Tensor) and keep.device.type != "cpu":
                raise ValueError(
                    f"SnapRef reference {index} keep indices must stay on CPU"
                )
            keep = torch.as_tensor(keep)
            if keep.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise ValueError(
                    f"SnapRef reference {index} keep indices must be integers"
                )
            keep = keep.to(dtype=torch.long).reshape(-1).cpu()
            total = latent.shape[-2] * latent.shape[-1]
            if keep.numel() and (int(keep.min()) < 0 or int(keep.max()) >= total):
                raise ValueError(
                    f"SnapRef reference {index} keep index is outside 0..{total - 1}"
                )
        region = ref.get("region")
        if region is not None and not isinstance(region, dict):
            raise ValueError(f"SnapRef reference {index} region must be a box dict")
        if keep is not None and not keep.numel():
            continue
        active_refs.append((latent, keep, weight, region))

    if strength == 0.0 or not active_refs:
        return SnapRefContext(
            [],
            [],
            adapter.lam.to(dtype=torch.float32),
            adapter.lora_scale,
            strength,
            fidelity,
            size,
            canvas,
            grow,
            feather,
            attention,
        )

    read = [
        {
            name: (a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype))
            for name, (a, b) in layer.items()
        }
        for layer in adapter.read
    ]
    draw = [
        {
            name: (a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype))
            for name, (a, b) in layer.items()
        }
        for layer in adapter.draw
    ]
    lam = adapter.lam.to(device=device, dtype=torch.float32) * strength
    mod, _head = dit_model.conditioning(0.0, device, adapter.role)
    base = mod[0]
    ref_mod = (base[0], 1 + base[1], base[2], base[3], 1 + base[4], base[5])
    bands = int(dit_model.rope.bands.numel())
    encoded = []
    with torch.no_grad():
        for latent, keep, weight, region in active_refs:
            z = latent.to(device=device, dtype=dtype)
            x = dit_model.video_embedder(z.flatten(2).transpose(1, 2))
            rope = _snapref_rope(dit_model, z.shape[-2], z.shape[-1], device, dtype)
            layer_keys, layer_values = [], []
            indices = keep.to(device=device) if keep is not None else None
            for index, layer in enumerate(dit_model.layers):
                x, (key, value) = layer.encode_snapref(
                    x,
                    rope,
                    ref_mod,
                    read[index],
                    adapter.lora_scale,
                    attention,
                )
                if indices is not None:
                    key = key.index_select(1, indices)
                    value = value.index_select(1, indices)
                layer_keys.append(key)
                layer_values.append(value)
                del key, value
            encoded.append((layer_keys, layer_values, weight, region))

    def make_group(items, region_mask=None):
        token_counts = [item[0][0].shape[1] for item in items]
        keys, values = [], []
        for layer in range(len(dit_model.layers)):
            layer_keys = [item[0][layer] for item in items]
            layer_values = [item[1][layer] for item in items]
            if len(items) == 1:
                key, value = layer_keys[0], layer_values[0]
            else:
                key = torch.cat(layer_keys, dim=1)
                value = torch.cat(layer_values, dim=1)
                for item in items:
                    item[0][layer] = None
                    item[1][layer] = None
                del layer_keys, layer_values
            keys.append(key)
            values.append(value)

        bias = None
        weights = [item[2] for item in items]
        if weights and any(weight != weights[0] for weight in weights[1:]):
            bias = (
                torch.cat(
                    [
                        torch.full((count,), math.log(item[2]), dtype=torch.float32)
                        for item, count in zip(items, token_counts, strict=True)
                    ]
                )
                .to(device=device)
                .reshape(1, 1, 1, -1)
            )
        return _SnapRefGroup(
            keys,
            values,
            bias,
            region_mask,
            heads,
            bands,
            dit_model.rope.bands.cpu().double(),
        )

    global_items = [
        item for item in encoded if item[3] is None and item[0][0].shape[1] > 0
    ]
    region_items = [
        item for item in encoded if item[3] is not None and item[0][0].shape[1] > 0
    ]
    groups = [make_group(global_items)] if global_items else []
    if region_items:
        raw_masks = torch.stack(
            [
                _snapref_token_mask(item[3], canvas, height, width, grow, feather)
                for item in region_items
            ]
        )
        raw_masks = raw_masks / raw_masks.sum(0, keepdim=True).clamp(min=1.0)
        for item, mask in zip(region_items, raw_masks, strict=True):
            weighted = mask * item[2]
            if bool(torch.any(weighted > 0)):
                mask = weighted.to(device=device).reshape(1, height * width, 1)
                groups.append(make_group([item], mask))
    return SnapRefContext(
        groups,
        draw,
        lam,
        adapter.lora_scale,
        strength,
        fidelity,
        size,
        canvas,
        grow,
        feather,
        attention,
    )


def load_dit(
    root,
    device,
    dtype=torch.bfloat16,
    checkpoint=None,
    *,
    mode="standard",
    lora_stack=(),
):
    """MossDiT from the checkpoint's transformer/ dir, its weights on `device`.
    `checkpoint` overrides which weights are read: one .safetensors or a dir of them, in
    either key layout (see checkpoint_layout); `root`'s config.json always gives the
    shape, so a single-file export needs no directory of its own."""
    if mode != "standard":
        raise ValueError(f"unknown DiT mode: {mode}")
    if lora_stack and (mode != "standard" or dtype != torch.bfloat16):
        raise ValueError("ordinary LoRA merging requires the standard BF16 DiT")
    root = Path(root)
    with torch.device("meta"):
        model = MossDiT(
            **{
                k: v
                for k, v in json.loads((root / "config.json").read_text()).items()
                if not k.startswith("_")
            }
        )
    model.rope = RoPE(
        model.layers[0].proj["q"].weight.shape[0] // model.layers[0].heads, 10000.0
    )
    shards = weight_files(root if checkpoint is None else checkpoint)
    prefix, fused = checkpoint_layout(shards, set(model.state_dict()))
    single_file = checkpoint is not None and Path(checkpoint).is_file()
    lora_targets = (
        validate_lora_stack(
            lora_stack,
            shards,
            model.state_dict(),
            single_file=single_file,
            rope_bands=model.rope.bands,
        )
        if lora_stack
        else None
    )
    # A fused checkpoint names proj.qkv, a module only fuse_qkv() creates: build it
    # first (on meta, so nothing is materialized twice) and skip the fuse below.
    if fused:
        for layer in model.layers:
            layer.fuse_qkv()
    load_weights(
        model,
        shards,
        device,
        dtype,
        prefix=prefix,
        lora_targets=lora_targets,
        keep_fp32=(
            "time_embedding.",
            "shared_block_modulation.",
            "video_head_modulation.",
        ),
    )
    # One fused q / k / v projection.
    for layer in model.layers:
        if not fused:
            layer.fuse_qkv()
        layer.split_ffn()
    return model.eval()


def weight_files(source):
    """The safetensors shards of `source`: a list of files, one file, or a dir holding
    them."""
    if isinstance(source, (list, tuple)):
        shards = [Path(p) for p in source]
        named = ", ".join(map(str, shards[:3]))
    else:
        source = Path(source)
        shards = [source] if source.is_file() else sorted(source.glob("*.safetensors"))
        named = str(source)
    absent = [str(p) for p in shards if not p.is_file()]
    if absent:
        raise ValueError(f"missing checkpoint file(s): {absent[:3]}")
    if not shards:
        raise ValueError(f"no safetensors checkpoint at {named}")
    return shards


def _reject_quantized_checkpoint(f, path):
    keys = list(f.keys())
    unsupported = [
        key
        for key in keys
        if key.endswith((".comfy_quant", ".comfy_attention.config", ".weight_scale"))
        or (
            key.endswith(".weight")
            and f.get_slice(key).get_dtype() not in ("BF16", "F16", "F32")
        )
    ]
    if unsupported:
        raise ValueError(
            f"{path.name}: quantized checkpoint is not supported by the "
            f"ordinary MOSS loader (e.g. {unsupported[0]}); refusing to "
            "ignore quantization metadata or scales"
        )
    return keys


def checkpoint_layout(shards, names):
    """(prefix, qkv_fused) of `shards` against the module names `names`: `qkv_fused` is
    whether q / k / v are one `proj.qkv` weight (a ComfyUI-style export) rather than the
    three the official checkpoint has, and `prefix` is the wrapper prefix such an export
    puts on every key. Both come off the shard headers, and `prefix` is whichever
    candidate names the most tensors, so an official checkpoint resolves to ("", False)
    and loads exactly as before. A checkpoint naming none of this model is an error here
    rather than 400-odd meta tensors later."""
    keys = []
    for path in shards:
        with safe_open(path, "pt") as f:
            keys.extend(_reject_quantized_checkpoint(f, path))
    fused = any(key.endswith("proj.qkv.weight") for key in keys)
    # A wrapper prefix runs to the last "." all the keys share; "" is the official one.
    shared = os.path.commonprefix(keys)
    counts = {
        p: sum(k.startswith(p) and k[len(p) :] in names for k in keys)
        for p in ("", shared[: shared.rfind(".") + 1])
    }
    prefix = max(counts, key=lambda p: (counts[p], not p))
    if not counts[prefix]:
        raise ValueError(
            f"{shards[0].name}: none of its {len(keys)} keys names this model"
            f" (e.g. {keys[:2]})"
        )
    return prefix, fused


_MOSS_LORA_STEM = re.compile(
    r"diffusion_model\.(layers\.(?:0|[1-9][0-9]*)\.proj\."
    r"(?:q|k|v|o|ffn_up_gate|ffn_down))\Z"
)


def validate_lora_headers(adapter, path):
    """Shared ordinary-adapter contract; read only headers and scalar alpha.

    Matrix finiteness and compatibility with the selected base remain preflight work.
    The base marker is an architecture policy, not a checkpoint filename or alias.
    """
    meta = adapter.metadata() or {}
    if meta.get("base") != "OpenMOSS-Team/MOSS-Image-SFT":
        raise ValueError(f"{path.name}: adapter must identify the SFT base")
    keys = set(adapter.keys())
    stems = {k[:-6] for k in keys if k.endswith(".alpha")}
    if not stems or keys != {
        s + suffix
        for s in stems
        for suffix in (".alpha", ".lora_down.weight", ".lora_up.weight")
    }:
        raise ValueError(f"{path.name}: unexpected or incomplete LoRA keys")
    result = {}
    for stem in sorted(stems):
        match = _MOSS_LORA_STEM.fullmatch(stem)
        if match is None:
            raise ValueError(f"{path.name}: unsupported LoRA target {stem}")
        down = adapter.get_slice(stem + ".lora_down.weight")
        up = adapter.get_slice(stem + ".lora_up.weight")
        alpha_view = adapter.get_slice(stem + ".alpha")
        ds, us = tuple(down.get_shape()), tuple(up.get_shape())
        if (
            len(ds) != 2
            or len(us) != 2
            or not 1 <= ds[0] <= 1024
            or ds[0] != us[1]
            or ds[1] < 1
            or us[0] < 1
            or any(v.get_dtype() != "F32" for v in (down, up, alpha_view))
            or tuple(alpha_view.get_shape()) != ()
        ):
            raise ValueError(f"{path.name}: invalid LoRA shapes or dtypes for {stem}")
        if "rank" in meta and meta["rank"] != str(ds[0]):
            raise ValueError(f"{path.name}: inconsistent LoRA rank metadata")
        alpha = float(adapter.get_tensor(stem + ".alpha"))
        if not math.isfinite(alpha):
            raise ValueError(f"{path.name}: nonfinite LoRA alpha for {stem}")
        result[stem] = (match.group(1) + ".weight", (us[0], ds[1]), alpha / ds[0])
    return result


def validate_lora_stack(
    stack, shards, model_state, *, single_file=False, rope_bands=None
):
    """Validate native SFT adapter metadata/headers before loading any model tensors.

    `stack` is an ordered sequence of (server-trusted path, fixed strength). Returned
    entries contain no tensor data. This is not an authorization boundary: callers must
    independently enforce their base-model/adapter allowlists and request restrictions.
    """
    if not isinstance(stack, (list, tuple)) or not 1 <= len(stack) <= 4:
        raise ValueError("LoRA stack must contain 1 to 4 adapters")
    base = {}
    for path in weight_files(shards):
        with safe_open(path, "pt", device="cpu") as source:
            for key in _reject_quantized_checkpoint(source, path):
                if key in base:
                    raise ValueError(f"duplicate source tensor: {key}")
                view = source.get_slice(key)
                base[key] = (tuple(view.get_shape()), view.get_dtype())
    prefix, fused = checkpoint_layout(weight_files(shards), set(model_state))
    if not single_file and (prefix or fused):
        raise ValueError("LoRA directory requires native unfused SFT shards")
    if single_file:
        if len(weight_files(shards)) != 1:
            raise ValueError("LoRA single-file base requires exactly one file")
        expected = {}
        for name, tensor in model_state.items():
            if fused and re.search(r"\.proj\.[qkv]\.weight$", name):
                fused_name = re.sub(r"\.proj\.[qkv]\.weight$", ".proj.qkv.weight", name)
                shape = tuple(tensor.shape)
                if fused_name in expected:
                    old = expected[fused_name]
                    if old[1:] != shape[1:]:
                        raise ValueError("incompatible fused QKV shapes")
                    expected[fused_name] = (old[0] + shape[0], *old[1:])
                else:
                    expected[fused_name] = shape
            else:
                expected[name] = tuple(tensor.shape)
        actual = {k[len(prefix) :]: v for k, v in base.items() if k.startswith(prefix)}
        if len(actual) != len(base):
            raise ValueError("single-file LoRA base has missing or unexpected tensors")
        if "rope.bands" in actual:
            descriptor = actual.pop("rope.bands")
            if (
                rope_bands is None
                or rope_bands.device.type != "cpu"
                or rope_bands.dtype != torch.float32
                or descriptor != (tuple(rope_bands.shape), "F32")
            ):
                raise ValueError("invalid nonpersistent rope.bands descriptor")
            with safe_open(weight_files(shards)[0], "pt", device="cpu") as source:
                if not torch.equal(
                    source.get_tensor(prefix + "rope.bands"), rope_bands
                ):
                    raise ValueError(
                        "nonpersistent rope.bands does not match model RoPE"
                    )
        if set(actual) != set(expected):
            raise ValueError("single-file LoRA base has missing or unexpected tensors")
        for name, shape in expected.items():
            if actual[name][0] != shape or actual[name][1] not in (
                "BF16",
                "F16",
                "F32",
            ):
                raise ValueError(f"incompatible single-file source tensor {name}")
    targets = {}
    for entry in stack:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError("each LoRA entry must be (path, strength)")
        path, strength = entry
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(strength)
            or abs(strength) > 4
        ):
            raise ValueError("LoRA strength must be finite and in [-4, 4]")
        path = Path(path)
        with safe_open(path, "pt", device="cpu") as adapter:
            for stem, (name, adapter_shape, scale) in validate_lora_headers(
                adapter, path
            ).items():
                if name not in model_state:
                    raise ValueError(f"{path.name}: unknown source target {name}")
                shape = tuple(model_state[name].shape)
                source_name = name
                row_slice = None
                qkv = re.search(r"\.proj\.([qkv])\.weight$", name)
                if fused and qkv:
                    source_name = name[: qkv.start(1)] + "qkv.weight"
                    siblings = [
                        name[: qkv.start(1)] + part + ".weight" for part in "qkv"
                    ]
                    start = sum(
                        model_state[s].shape[0]
                        for s in siblings[: "qkv".index(qkv.group(1))]
                    )
                    row_slice = (start, start + shape[0])
                source_key = prefix + source_name
                if source_key not in base:
                    raise ValueError(f"{path.name}: unknown source target {source_key}")
                source_shape, source_dtype = base[source_key]
                supported_dtypes = ("BF16", "F16") if single_file else ("BF16",)
                if source_dtype not in supported_dtypes or (
                    row_slice is None and source_shape != shape
                ):
                    raise ValueError(f"{path.name}: incompatible source tensor {name}")
                if adapter_shape != shape:
                    raise ValueError(
                        f"{path.name}: invalid LoRA shapes or dtypes for {name}"
                    )
                if (
                    not torch.isfinite(
                        adapter.get_tensor(stem + ".lora_down.weight")
                    ).all()
                    or not torch.isfinite(
                        adapter.get_tensor(stem + ".lora_up.weight")
                    ).all()
                ):
                    raise ValueError(f"{path.name}: nonfinite LoRA matrix for {stem}")
                targets.setdefault(source_name, []).append(
                    (path, stem, scale * strength, row_slice)
                )
    return targets


def merge_lora_tensor(source, entries):
    """Accumulate an ordered adapter stack in FP32, then round once to BF16."""
    if source.dtype not in (torch.bfloat16, torch.float16) or source.ndim != 2:
        raise ValueError("LoRA source must be a BF16 or FP16 matrix")
    result = source.float()
    for entry in entries:
        path, stem, scale = entry[:3]
        row_slice = entry[3] if len(entry) > 3 else None
        with safe_open(path, "pt", device="cpu") as adapter:
            down = adapter.get_tensor(stem + ".lora_down.weight")
            up = adapter.get_tensor(stem + ".lora_up.weight")
            if not torch.isfinite(down).all() or not torch.isfinite(up).all():
                raise ValueError(f"{path.name}: nonfinite LoRA matrix for {stem}")
            target = (
                result if row_slice is None else result[row_slice[0] : row_slice[1]]
            )
            target.addmm_(up, down, beta=1, alpha=scale)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite merged LoRA weight")
    result = result.to(torch.bfloat16)
    if not torch.isfinite(result).all():
        raise ValueError("LoRA weight overflow after BF16 rounding")
    return result


def load_weights(
    model, shards, device, dtype, prefix="", skip=(), keep_fp32=(), lora_targets=None
):
    """Streams every safetensors shard of `shards` (weight_files()) into `model`
    (meta-initialized): keys under `prefix` (stripped), not starting with a `skip`
    prefix, go straight to `device`; floating tensors in `dtype`, or fp32 under a
    `keep_fp32` prefix."""
    for path in weight_files(shards):
        state = {}
        with safe_open(path, "pt") as f:
            for key in _reject_quantized_checkpoint(f, path):
                name = key[len(prefix) :]
                if not key.startswith(prefix) or name.startswith(tuple(skip)):
                    continue
                t = f.get_tensor(key)
                if lora_targets and name in lora_targets:
                    t = merge_lora_tensor(t, lora_targets[name])
                if t.is_floating_point():
                    t = t.to(
                        torch.float32 if name.startswith(tuple(keep_fp32)) else dtype
                    )
                state[name] = t.to(device)
        model.load_state_dict(state, strict=False, assign=True)
    missing = [
        n for n, p in [*model.named_parameters(), *model.named_buffers()] if p.is_meta
    ]
    if missing:
        raise ValueError(
            f"weights missing for {len(missing)} tensors, e.g. {missing[:3]}"
        )
