"""CPU regression coverage for the exact-CFG-one sampler shortcut."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("safetensors")
pytest.importorskip("PIL")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/06_moss_image"))
import generate


class FakeDit:
    def __init__(self):
        self.calls = []

    def rope_for(self, rows, cols, length, device):
        self.calls.append(("rope", length))
        return length

    def embed_text(self, text, rope, count):
        self.calls.append(("embed", rope))
        return text

    def conditioning(self, sigma, device):
        return None, None

    def trunk(self, x, text, rope, mod, head):
        self.calls.append(("trunk", rope))
        return x * 0.1 + text[:, :1, :1].reshape(-1, 1, 1, 1)

    def joint(self, x, text, rope, mod, head, *, snapref, read_scale):
        self.calls.append(("joint", rope, read_scale))
        return x * 0.1 + text[:, :1, :1].reshape(-1, 1, 1, 1) + read_scale


@pytest.mark.parametrize(
    "snap",
    [
        None,
        SimpleNamespace(active=True, uncond_scale=0.0),
        SimpleNamespace(active=True, uncond_scale=0.5),
    ],
)
@pytest.mark.parametrize("cfgs", [[1.0, 1.0], [1.0, 2.0], [0.0, 1.000001]])
def test_sampler_matches_reference_and_call_counts(monkeypatch, snap, cfgs):
    monkeypatch.setattr(generate, "stage", lambda *args: None)
    monkeypatch.setattr(generate, "sigmas", lambda steps: [1.0, 0.5, 0.0])
    dit = FakeDit()
    jobs = list(zip(cfgs, [10, 11]))
    pos, neg = torch.ones(1, 2, 1) * 2, torch.ones(1, 3, 1) * -1
    actual = generate.sample(dit, pos, neg, (16, 16), jobs, 2, dit.trunk, "cpu", snap)
    x = torch.cat(
        [
            torch.randn(1, 128, 1, 1, generator=torch.Generator().manual_seed(seed))
            for _, seed in jobs
        ]
    )
    scale = torch.tensor(cfgs).view(-1, 1, 1, 1)
    for _ in range(2):
        cond = x * 0.1 + 2 + (1 if snap else 0)
        uncond = x * 0.1 - 1 + (snap.uncond_scale if snap else 0)
        x = x - 0.5 * (uncond + scale * (cond - uncond))
    torch.testing.assert_close(actual, x)
    negative = [
        call for call in dit.calls if call[0] in ("trunk", "joint") and call[1] == 3
    ]
    assert len(negative) == (0 if cfgs == [1.0, 1.0] else 2)
    assert sum(call == ("embed", 3) for call in dit.calls) == (
        0 if cfgs == [1.0, 1.0] else 1
    )
